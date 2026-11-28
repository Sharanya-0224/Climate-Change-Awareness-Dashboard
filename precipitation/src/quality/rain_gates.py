
"""Reusable quality gates and performance evaluation for rainfall candidates.

Version 2:
- Runs technical gates.
- Checks positive in-sample MSE skill against climatology.
- Does not claim independent test performance.

Future versions:
- Run the same technical gates.
- Compare candidate and champion on identical unseen evaluation rows.
- Use year-block bootstrap confidence intervals.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config
from evaluation.metrics import mse_skill, paired_year_bootstrap
from features import build_features as bf
from training import train_lgbm as tl


RANDOM_STATE = config.RANDOM_STATE
CHUNK_SIZE = 250_000

THRESHOLDS = {
    "feature_order": 0,
    "finite_outputs": 0,
    "max_abs_z": 6.0,
    "negative_mm_share": 0.01,
    "max_total_mm_ratio": 1.0,
    "deterministic": 1e-9,
    "no_future_data": 1e-6,
    "normals_train_only": 1e-3,
}


def result(name, passed, value, threshold=None, category="technical", note=""):
    return {
        "gate": name,
        "category": category,
        "passed": bool(passed),
        "value": value,
        "threshold": threshold,
        "note": note,
    }


def load_candidate(candidate_dir):
    candidate_dir = Path(candidate_dir)

    model_path = candidate_dir / "model.txt"
    feature_path = candidate_dir / "feature_list.json"
    metadata_path = candidate_dir / "metadata.json"

    for path in [model_path, feature_path, metadata_path]:
        assert path.exists(), f"Missing candidate file: {path}"

    booster = tl.load_booster(model_path)

    with open(feature_path) as f:
        features = json.load(f)["features"]

    with open(metadata_path) as f:
        metadata = json.load(f)

    tl.check_feature_order(booster, features)

    return booster, features, metadata, model_path



def load_training_data(features, metadata):
    columns = [
        "key", "year", "month",
        "target_z", "target_mm",
        "target_mean", "target_sd",
    ] + list(features)

    historical_path = metadata.get("historical_dataset_path")
    additional_paths = metadata.get("additional_dataset_paths", [])

    assert historical_path, (
        "Candidate metadata is missing historical_dataset_path."
    )

    if isinstance(additional_paths, str):
        additional_paths = [additional_paths]

    source_paths = [historical_path] + list(additional_paths)

    frames = []

    for source in source_paths:
        path = Path(source)

        if not path.is_absolute():
            path = config.REPO_ROOT / path

        assert path.exists(), f"Training dataset not found: {path}"

        df_part = pd.read_parquet(path, columns=columns)

        assert len(df_part) > 0, f"Dataset is empty: {path}"
        assert df_part[columns].notna().all().all(), (
            f"Dataset contains missing required values: {path}"
        )

        frames.append(df_part)

    df = pd.concat(frames, ignore_index=True)

    assert not df.duplicated(
        ["key", "year", "month"]
    ).any(), "Combined training data contains duplicate key-year-month rows."

    assert np.isfinite(
        df[["target_z", "target_mm", "target_mean", "target_sd"]
           + list(features)].to_numpy(dtype="float64")
    ).all(), "Combined training data contains non-finite values."

    df = df.sort_values(
        ["year", "month", "key"]
    ).reset_index(drop=True)

    return df


def predict_in_chunks(booster, df, features):
    predictions = np.empty(len(df), dtype="float64")

    for start in range(0, len(df), CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, len(df))
        predictions[start:end] = tl.predict_z(
            booster, df.iloc[start:end], features
        )

    return predictions


def gate_feature_order(booster, features):
    actual = booster.feature_name()
    passed = actual == list(features)

    return result(
        "feature_order",
        passed,
        0 if passed else 1,
        THRESHOLDS["feature_order"],
        note="Model feature names and order must match feature_list.json.",
    )


def gate_finite_outputs(predictions):
    bad = int((~np.isfinite(predictions)).sum())

    return result(
        "finite_outputs",
        bad == 0,
        bad,
        THRESHOLDS["finite_outputs"],
        note="No NaN or infinite predictions are allowed.",
    )


def gate_max_abs_z(predictions, training_targets): # not used as blocking gate, failure flags investigation of obtained results
    """Report extreme predictions using the training target distribution."""

    abs_predictions = np.abs(
        predictions[np.isfinite(predictions)]
    )

    abs_targets = np.abs(
        training_targets[np.isfinite(training_targets)]
    )

    q999 = float(np.quantile(abs_targets, 0.999))
    q9999 = float(np.quantile(abs_targets, 0.9999))

    maximum = float(abs_predictions.max())

    count_q999 = int((abs_predictions > q999).sum())
    count_q9999 = int((abs_predictions > q9999).sum())

    pct_q999 = 100 * count_q999 / len(abs_predictions)
    pct_q9999 = 100 * count_q9999 / len(abs_predictions)

    note = (
        f"Informational only; does not block promotion. "
        f"Training |target_z| q99.9={q999:.4f}, "
        f"q99.99={q9999:.4f}. "
        f"Predictions above q99.9: {count_q999} "
        f"({pct_q999:.5f}%). "
        f"Above q99.99: {count_q9999} "
        f"({pct_q9999:.5f}%)."
    )

    return result(
        "max_abs_z",
        True,
        maximum,
        q9999,
        note=note,
    )


def gate_negative_mm_share(predicted_total_mm):
    share = float((predicted_total_mm < 0).mean())

    return result(
        "negative_mm_share",
        share <= THRESHOLDS["negative_mm_share"],
        share,
        THRESHOLDS["negative_mm_share"],
        note="At most 1% of raw predicted rainfall totals may be negative.",
    )


def gate_max_total_mm(predicted_total_mm, observed_max_mm):
    if observed_max_mm <= 0:
        return result(
            "max_total_mm_ratio",
            False,
            None,
            THRESHOLDS["max_total_mm_ratio"],
            note="Observed maximum rainfall must be positive.",
        )

    ratio = float(predicted_total_mm.max() / observed_max_mm)

    return result(
        "max_total_mm_ratio",
        ratio <= THRESHOLDS["max_total_mm_ratio"],
        ratio,
        THRESHOLDS["max_total_mm_ratio"],
        note="Maximum predicted total must not exceed the observed training maximum.",
    )


def gate_deterministic(booster, model_path, df, features):
    sample = df.sample(
        n=min(1000, len(df)),
        random_state=RANDOM_STATE,
    )

    first = tl.predict_z(booster, sample, features)
    second = tl.predict_z(booster, sample, features)

    reloaded = tl.load_booster(model_path)
    third = tl.predict_z(reloaded, sample, features)

    difference = float(max(
        np.max(np.abs(first - second)),
        np.max(np.abs(first - third)),
    ))

    return result(
        "deterministic",
        difference <= THRESHOLDS["deterministic"],
        difference,
        THRESHOLDS["deterministic"],
        note="Repeated and reloaded predictions must agree.",
    )


def gate_no_future_data(features):
    """Check that feature values at an origin do not depend on later months."""

    monthly = pd.read_parquet(config.MONTHLY_CLEAN_PATH)

    keys, X = bf.monthly_matrix(monthly, config.END_YEAR)

    indices = bf.load_indices(config.RAW)

    nino = bf.idx_series(indices, "nino34", config.END_YEAR)
    dmi = bf.idx_series(indices, "dmi", config.END_YEAR)

    mu_m, sd_m = bf.monthly_normals(
        X, config.TRAIN_END, config.SD_FLOOR
    )

    full_arrays = bf.feature_arrays(X, mu_m, sd_m, nino, dmi)

    # only features generated from time-dependent inputs are checked here
    derived_features = {
        "lat",
        "lon",
        "month_sin",
        "month_cos",
        "region_northwest",
        "region_central",
        "region_south_peninsula",
        "region_east_northeast",
    }

    temporal_features = [
        feature for feature in features
        if feature not in derived_features
    ]

    # ensure all temporal features exist in the generated arrays
    missing = set(temporal_features) - set(full_arrays.keys())

    if missing:
        return result(
            "no_future_data",
            False,
            None,
            THRESHOLDS["no_future_data"],
            note=f"Missing temporal features in feature arrays: {sorted(missing)}",
        )

    rng = np.random.default_rng(RANDOM_STATE)
    valid_positions = np.arange(3, X.shape[1] - 3)

    positions = rng.choice(
        valid_positions,
        size=min(12, len(valid_positions)),
        replace=False,
    )

    worst = 0.0

    for position in positions:
        X_cut = X.copy()
        nino_cut = nino.copy()
        dmi_cut = dmi.copy()

        X_cut[:, position + 1:] = np.nan
        nino_cut[position + 1:] = np.nan
        dmi_cut[position + 1:] = np.nan

        cut_arrays = bf.feature_arrays(
            X_cut, mu_m, sd_m, nino_cut, dmi_cut
        )

        for feature in temporal_features:
            difference = np.abs(
                full_arrays[feature][:, position]
                - cut_arrays[feature][:, position]
            )

            if np.isfinite(difference).any():
                worst = max(worst, float(np.nanmax(difference)))

    return result(
        "no_future_data",
        worst <= THRESHOLDS["no_future_data"],
        worst,
        THRESHOLDS["no_future_data"],
        note="Sampled temporal features must remain unchanged when later months are hidden.",
    )


def gate_normals_train_only():
    """Compare stored target normals with normals recomputed from 1901-2002."""
    monthly = pd.read_parquet(config.MONTHLY_CLEAN_PATH)
    keys, X = bf.monthly_matrix(monthly, config.END_YEAR)

    expected_mean, expected_sd = bf.target_normals(
        X, config.TRAIN_END, config.SD_FLOOR
    )

    stored = pd.read_parquet(config.NORMALS_PATH)
    stored = stored.sort_values(["key", "origin_month"])

    assert np.array_equal(
        np.sort(stored["key"].unique()), keys
    ), "Stored normals have a different set of grid points."

    point_count = len(keys)

    stored_mean = stored["target_mean_mm"].to_numpy().reshape(
        point_count, 12
    )
    stored_sd = stored["target_sd_mm"].to_numpy().reshape(
        point_count, 12
    )

    difference = float(max(
        np.abs(stored_mean - expected_mean).max(),
        np.abs(stored_sd - expected_sd).max(),
    ))

    return result(
        "normals_train_only",
        difference <= THRESHOLDS["normals_train_only"],
        difference,
        THRESHOLDS["normals_train_only"],
        note="Stored normals must match the original 1901-2002 training-only normals.",
    )


def gate_in_sample_climatology_skill(df, predictions):
    """Eligibility diagnostic only; not an independent performance evaluation."""
    skill = float(mse_skill(df["target_z"], predictions))

    return result(
        "in_sample_beats_climatology",
        skill > 0,
        skill,
        0.0,
        category="in_sample_eligibility",
        note="In-sample diagnostic only. Must not be described as test performance.",
    )


def technical_gates(candidate_dir, booster, features, model_path, df, predictions):
    predicted_total_mm = (
        df["target_mean"].to_numpy(dtype="float64")
        + predictions * df["target_sd"].to_numpy(dtype="float64")
    )

    observed_max_mm = float(df["target_mm"].max())

    rows = [
        gate_feature_order(booster, features),
        gate_finite_outputs(predictions),
        gate_max_abs_z(predictions,df["target_z"].to_numpy(dtype="float64"),),
        gate_negative_mm_share(predicted_total_mm),
        gate_max_total_mm(predicted_total_mm, observed_max_mm),
        gate_deterministic(booster, model_path, df, features),
        gate_no_future_data(features),
        gate_normals_train_only(),
    ]

    return rows


def regression_metrics(y, predictions):
    y = np.asarray(y, dtype="float64")
    predictions = np.asarray(predictions, dtype="float64")

    mse = float(np.mean((y - predictions) ** 2))
    mse_climatology = float(np.mean(y ** 2))

    return {
        "mse": mse,
        "mse_skill": float(
            1 - mse / mse_climatology
        ) if mse_climatology > 0 else np.nan,
        "rmse_z": float(np.sqrt(mse)),
        "mae_z": float(np.mean(np.abs(y - predictions))),
        "bias_z": float(np.mean(predictions - y)),
        "acc": float(np.corrcoef(y, predictions)[0, 1])
        if np.std(y) > 0 and np.std(predictions) > 0 else np.nan,
    }


def evaluate_candidate_vs_champion(
    candidate_booster,
    champion_model_path,
    features,
    evaluation_path,
):
    """Evaluate both models on exactly the same unseen rows."""
    evaluation = pd.read_parquet(evaluation_path)

    required = ["year", "target_z"] + list(features)
    missing = sorted(set(required) - set(evaluation.columns))

    assert not missing, f"Evaluation data missing columns: {missing}"
    assert evaluation["year"].nunique() >= 2, (
        "Evaluation data must contain at least two distinct years."
    )
    assert evaluation[required].notna().all().all(), (
        "Evaluation data contains missing values."
    )

    champion = tl.load_booster(champion_model_path)

    assert champion.feature_name() == list(features), (
        "Candidate and champion feature schemas differ."
    )

    candidate_predictions = predict_in_chunks(
        candidate_booster, evaluation, features
    )
    champion_predictions = predict_in_chunks(
        champion, evaluation, features
    )

    candidate_metrics = regression_metrics(
        evaluation["target_z"], candidate_predictions
    )
    champion_metrics = regression_metrics(
        evaluation["target_z"], champion_predictions
    )

    comparison, yearly = paired_year_bootstrap(
        evaluation["year"].to_numpy(),
        evaluation["target_z"].to_numpy(),
        candidate_predictions,
        champion_predictions,
        n_boot=1000,
        seed=RANDOM_STATE,
    )

    print("\nCandidate metrics:")
    print(pd.Series(candidate_metrics).to_string())

    print("\nChampion metrics:")
    print(pd.Series(champion_metrics).to_string())

    print("\nCandidate minus champion MSE skill:")
    print(pd.Series(comparison).to_string())

    print("\nInterpretation:")
    if comparison["diff_points"] > 0:
        print("Candidate has higher point-estimate MSE skill.")
    elif comparison["diff_points"] < 0:
        print("Champion has higher point-estimate MSE skill.")
    else:
        print("Candidate and champion have equal point-estimate MSE skill.")

    if comparison["lower_95"] > 0:
        print("The 95% interval supports a candidate improvement.")
    elif comparison["upper_95"] < 0:
        print("The 95% interval supports a champion improvement.")
    else:
        print("The 95% interval includes zero; the difference is uncertain.")

    return {
        "candidate": candidate_metrics,
        "champion": champion_metrics,
        "comparison": comparison,
        "yearly": yearly,
    }


def run_all(
    candidate_dir,
    evaluation_path=None,
    champion_model_path=None,
):
    candidate_dir = Path(candidate_dir)

    booster, features, metadata, model_path = load_candidate(
        candidate_dir
    )

    print("Candidate run:", metadata["run_id"])
    print("Training years:", metadata["training_years"])
    print("Features:", len(features))

    df = load_training_data(features, metadata)

    print("Training rows:", len(df))

    predictions = predict_in_chunks(booster, df, features)

    rows = technical_gates(
        candidate_dir,
        booster,
        features,
        model_path,
        df,
        predictions,
    )

    rows.append(
        gate_in_sample_climatology_skill(df, predictions)
    )

    comparison = None

    if evaluation_path is not None:
        assert champion_model_path is not None, (
            "Provide champion_model_path when evaluation_path is supplied."
        )

        comparison = evaluate_candidate_vs_champion(
            booster,
            champion_model_path,
            features,
            evaluation_path,
        )

        diff = float(comparison["comparison"]["diff_points"])

        rows.append(result(
            "candidate_beats_champion",
            np.isfinite(diff) and diff > 0,
            diff,
            0.0,
            category="performance_comparison",
            note=(
                "Candidate must have strictly higher MSE skill than the "
                "current champion on the same evaluation observations. "
                "Any positive improvement qualifies."
            ),
        ))

    elif champion_model_path is not None:
        raise ValueError(
            "champion_model_path requires evaluation_path."
        )

    else:
        rows.append(result(
            "candidate_vs_champion",
            False,
            "not_evaluated",
            None,
            category="performance_comparison",
            note="No independent evaluation dataset was supplied.",
        ))

    table = pd.DataFrame(rows)

    print("\nQuality gate results:")
    print(table.to_string(index=False))

    technical = table[table["category"] == "technical"]
    technical_passed = bool(technical["passed"].all())

    in_sample = table[
        table["gate"] == "in_sample_beats_climatology"
    ]
    in_sample_passed = bool(in_sample["passed"].all())

    print("\nTechnical gates passed:", technical_passed)
    print("In-sample climatology eligibility passed:", in_sample_passed)

    if comparison is None:
        print("Independent candidate comparison: not evaluated")

    output_dir = config.GATES_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    run_id = metadata["run_id"]
    output_path = output_dir / f"rain_candidate_{run_id}_gates.csv"
    table.to_csv(output_path, index=False)

    print("Gate report saved:", output_path)

    return table, comparison


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--candidate-dir",
        required=True,
        help="Path to the candidate package directory.",
    )
    parser.add_argument(
        "--evaluation-data",
        default=None,
        help="Unseen evaluation parquet containing year, target_z and model features.",
    )
    parser.add_argument(
        "--champion-model",
        default=None,
        help="Path to the current champion model.txt.",
    )

    args = parser.parse_args()

    table, comparison = run_all(
        candidate_dir=args.candidate_dir,
        evaluation_path=args.evaluation_data,
        champion_model_path=args.champion_model,
    )

    technical = table[table["category"] == "technical"]
    in_sample = table[
        table["gate"] == "in_sample_beats_climatology"
    ]

    performance = table[
        table["gate"] == "candidate_beats_champion"
    ]

    failed = (
        not technical["passed"].all()
        or not in_sample.empty and not in_sample["passed"].all()
        or not performance.empty and not performance["passed"].all()
    )

    if failed:
        sys.exit(1)
        
if __name__ == "__main__":
    main()