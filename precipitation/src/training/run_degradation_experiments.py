
"""Run two isolated rainfall model degradation experiments.

Experiments:
1. short_period: train on 1901-1950 using all 23 features.
2. no_enso: train on 1901-2002 without the six nino34 features.

Both candidates are evaluated using the existing rain_gates.py.
Neither candidate is registered or promoted to champion.
"""

import json
import numbers
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lightgbm as lgb
import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd

import config
from training import train_lgbm as tl
from quality import rain_gates


EXPERIMENT_NAME = "rain_v2_3month_degradation"

SHORT_PERIOD_START = 1901
SHORT_PERIOD_END = 1950

FULL_TRAIN_START = 1901
FULL_TRAIN_END = config.TRAIN_END

DEGRADATION_REPORT_DIR = (
    config.REPO_ROOT / "reports" / "degradation"
)


def load_features():
    """Load the official feature list."""
    with open(config.FEATURE_PATH) as f:
        features = json.load(f)["inputs"]

    assert len(features) == 23, (
        f"Expected 23 original features, found {len(features)}"
    )

    return features


def load_dataset(features):
    """Load the configured dataset and validate required columns."""
    columns = ["year", "target_z"] + list(features)

    df = pd.read_parquet(
        config.DATA_PATH,
        columns=columns,
    )

    assert len(df) > 0, "Training dataset is empty"

    assert df[["target_z"] + list(features)].notna().all().all(), (
        "Dataset contains missing targets or feature values"
    )

    assert np.isfinite(
        df[["target_z"] + list(features)].to_numpy(dtype="float64")
    ).all(), "Dataset contains non-finite targets or feature values"

    print("Dataset rows:", len(df))
    print("Dataset years:", int(df["year"].min()), "-", int(df["year"].max()))

    return df


def log_gate_results(table):
    """Log individual gate outcomes and aggregate results to MLflow."""
    for _, row in table.iterrows():
        gate_name = row["gate"]
        metric_name = f"gate_{gate_name}_passed"

        mlflow.log_metric(
            metric_name,
            1.0 if bool(row["passed"]) else 0.0,
        )

        value = row["value"]

        if isinstance(value, numbers.Real) and np.isfinite(float(value)):
            mlflow.log_metric(
                f"gate_{gate_name}_value",
                float(value),
            )

    technical = table[
        table["category"] == "technical"
    ]

    eligibility = table[
        table["gate"] == "in_sample_beats_climatology"
    ]

    technical_passed = bool(technical["passed"].all())
    eligibility_passed = bool(eligibility["passed"].all())

    mlflow.log_metrics({
        "technical_gates_passed": (
            1.0 if technical_passed else 0.0
        ),
        "in_sample_eligibility_passed": (
            1.0 if eligibility_passed else 0.0
        ),
        "all_blocking_gates_passed": (
            1.0
            if technical_passed and eligibility_passed
            else 0.0
        ),
        "candidate_registered": 0.0,
    })

    return technical_passed, eligibility_passed


def train_and_evaluate(
    experiment_name,
    degradation_type,
    training_df,
    features,
    training_start,
    training_end,
):
    """Train, save, evaluate and log one isolated candidate."""

    assert len(training_df) > 0, (
        f"No training rows for {experiment_name}"
    )

    assert training_df["year"].between(
        training_start,
        training_end,
    ).all(), "Training data contains rows outside the intended period"

    run_name = f"rain_degradation_{experiment_name}"

    with mlflow.start_run(run_name=run_name) as run:
        run_id = run.info.run_id

        candidate_dir = (
            config.PRECIP_DIR
            / "inference"
            / "candidates"
            / run_id
        )

        candidate_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        model_path = candidate_dir / "model.txt"
        feature_path = candidate_dir / "feature_list.json"
        metadata_path = candidate_dir / "metadata.json"

        actual_start = int(training_df["year"].min())
        actual_end = int(training_df["year"].max())

        print("\n" + "=" * 65)
        print("Experiment:", experiment_name)
        print("Degradation:", degradation_type)
        print("Training rows:", len(training_df))
        print("Training years:", actual_start, "-", actual_end)
        print("Number of features:", len(features))
        print("MLflow run ID:", run_id)
        print("=" * 65)

        mlflow.set_tags({
            "model": "rain",
            "registered_model": config.REGISTERED_MODEL,
            "kind": "degradation_experiment",
            "degradation_type": degradation_type,
            "registration_status": "not_registered",
            "champion_update": "false",
            "training_years": f"{actual_start}-{actual_end}",
            "lightgbm_version": lgb.__version__,
        })

        mlflow.log_params(tl.DEFAULT_PARAMS)

        mlflow.log_params({
            "degradation_type": degradation_type,
            "training_start_year": actual_start,
            "training_end_year": actual_end,
            "training_rows": len(training_df),
            "n_features": len(features),
            "removed_features": (
                "none"
                if degradation_type == "short_period"
                else "nino34_t,nino34_lag1,nino34_lag2,"
                     "nino34_lag3,nino34_mean3,nino34_chg3"
            ),
            "lightgbm_version": lgb.__version__,
            "registered": False,
        })

        start_time = time.time()

        model = tl.fit_lgbm(
            training_df[features],
            training_df["target_z"],
        )

        fit_seconds = time.time() - start_time

        mlflow.log_metric("fit_seconds", fit_seconds)

        # save and reload the candidate model
        tl.save_booster(model, model_path)

        booster = tl.load_booster(model_path)

        tl.check_feature_order(
            booster,
            features,
        )

        predictions_memory = model.predict(
            training_df[features]
        )

        predictions_reloaded = tl.predict_z(
            booster,
            training_df,
            features,
        )

        reload_diff = float(
            np.max(
                np.abs(
                    predictions_memory - predictions_reloaded
                )
            )
        )

        mlflow.log_metric(
            "reload_max_abs_diff",
            reload_diff,
        )

        assert reload_diff < 1e-9, (
            f"Model reload mismatch: {reload_diff}"
        )

        # save the candidate feature list
        with open(feature_path, "w") as f:
            json.dump(
                {"features": features},
                f,
                indent=2,
            )

        # metadata explicitly records that this candidate is not registered
        metadata = {
            "run_id": run_id,
            "experiment_name": experiment_name,
            "registered_name": config.REGISTERED_MODEL,
            "registered_version": None,
            "registered_alias": None,
            "registration_status": "not_registered",
            "degradation_type": degradation_type,
            "training_years": f"{actual_start}-{actual_end}",
            "training_rows": len(training_df),
            "n_features": len(features),
            "features": features,
            "dataset_path": str(config.DATA_PATH),
            "lightgbm_version": lgb.__version__,
            "candidate_only": True,
        }

        with open(metadata_path, "w") as f:
            json.dump(
                metadata,
                f,
                indent=2,
            )

        # evaluate with the existing quality gates
        print("\nRunning rainfall quality gates...")

        gate_table, comparison = rain_gates.run_all(
            candidate_dir=candidate_dir,
        )

        technical_passed, eligibility_passed = (
            log_gate_results(gate_table)
        )

        gate_report_path = (
            config.GATES_DIR
            / f"rain_candidate_{run_id}_gates.csv"
        )

        assert gate_report_path.exists(), (
            f"Gate report was not created: {gate_report_path}"
        )

        # save a compact experiment summary
        summary = {
            "run_id": run_id,
            "experiment_name": experiment_name,
            "degradation_type": degradation_type,
            "training_years": f"{actual_start}-{actual_end}",
            "training_rows": len(training_df),
            "n_features": len(features),
            "technical_gates_passed": technical_passed,
            "in_sample_eligibility_passed": eligibility_passed,
            "candidate_registered": False,
            "registered_version": None,
            "champion_updated": False,
            "gate_report": str(gate_report_path),
        }

        DEGRADATION_REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        summary_path = (
            DEGRADATION_REPORT_DIR
            / f"{experiment_name}_{run_id}.json"
        )

        with open(summary_path, "w") as f:
            json.dump(
                summary,
                f,
                indent=2,
            )

        # log candidate package, gate report and summary to MLflow
        mlflow.log_artifacts(
            str(candidate_dir),
            artifact_path="candidate_package",
        )

        mlflow.log_artifact(
            str(gate_report_path),
            artifact_path="quality_gates",
        )

        mlflow.log_artifact(
            str(summary_path),
            artifact_path="experiment_summary",
        )

        # log the LightGBM model as an MLflow model artifact.
        # This does not register it in the model registry.
        mlflow.lightgbm.log_model(
            model.booster_,
            name="model",
        )

        print("\nExperiment completed:", experiment_name)
        print("Candidate directory:", candidate_dir)
        print("Gate report:", gate_report_path)
        print("Summary:", summary_path)
        print("Technical gates passed:", technical_passed)
        print("In-sample eligibility passed:", eligibility_passed)
        print("Registered: NO")
        print("Champion updated: NO")
        print("MLflow run ID:", run_id)

        return summary


def main():
    assert lgb.__version__ == tl.LIGHTGBM_VERSION, (
        f"LightGBM {lgb.__version__}, "
        f"expected {tl.LIGHTGBM_VERSION}"
    )

    features = load_features()
    df = load_dataset(features)

    # the six El Niño / Niño 3.4 features are removed in experiment 2
    nino_features = [
        feature
        for feature in features
        if feature.startswith("nino34_")
    ]

    assert len(nino_features) == 6, (
        f"Expected six nino34 features, found {nino_features}"
    )

    no_enso_features = [
        feature
        for feature in features
        if feature not in nino_features
    ]

    assert len(no_enso_features) == 17, (
        f"Expected 17 remaining features, found {len(no_enso_features)}"
    )

    # both experiments use only the original model training period
    full_training_df = df[
        df["year"].between(
            FULL_TRAIN_START,
            FULL_TRAIN_END,
        )
    ].copy()

    assert len(full_training_df) > 0, (
        "No rows found in the configured training period"
    )

    short_training_df = full_training_df[
        full_training_df["year"].between(
            SHORT_PERIOD_START,
            SHORT_PERIOD_END,
        )
    ].copy()

    assert len(short_training_df) > 0, (
        "No rows found in the short training period"
    )

    # connect to the existing DagsHub MLflow tracking server
    mlflow_client = config.setup_mlflow()

    mlflow_client.set_experiment(
        EXPERIMENT_NAME
    )

    print("\nMLflow experiment:", EXPERIMENT_NAME)
    print("Full training period:", FULL_TRAIN_START, "-", FULL_TRAIN_END)
    print(
        "Short training period:",
        SHORT_PERIOD_START,
        "-",
        SHORT_PERIOD_END,
    )
    print("Original features:", len(features))
    print("Removed Niño features:", nino_features)
    print("Remaining features:", len(no_enso_features))

    # experiment 1: short historical training period
    short_summary = train_and_evaluate(
        experiment_name="short_period",
        degradation_type="short_historical_training_period",
        training_df=short_training_df,
        features=features,
        training_start=SHORT_PERIOD_START,
        training_end=SHORT_PERIOD_END,
    )

    # experiment 2: remove all Niño 3.4 features
    no_enso_summary = train_and_evaluate(
        experiment_name="no_enso",
        degradation_type="removed_nino34_features",
        training_df=full_training_df,
        features=no_enso_features,
        training_start=FULL_TRAIN_START,
        training_end=FULL_TRAIN_END,
    )

    print("\n" + "=" * 65)
    print("DEGRADATION EXPERIMENTS COMPLETED")
    print("=" * 65)

    print("\nShort-period experiment:")
    print(json.dumps(short_summary, indent=2))

    print("\nNo-ENSO experiment:")
    print(json.dumps(no_enso_summary, indent=2))

    print("\nBoth candidates remain unregistered.")
    print("The champion model was not modified.")


if __name__ == "__main__":
    main()
