
"""Refit the selected LightGBM model on historical and incoming data.

Creates an isolated candidate package and MLflow run.
Does not register a model or change the current champion.

Run from the repository root:
    python3 precipitation/src/training/refit_all.py

To use a specific retraining metadata file:
    python3 precipitation/src/training/refit_all.py \
        --retraining-metadata precipitation/data/processed/retraining/rain_retraining_metadata_YYYY-MM.json

To include additional labelled datasets:
    python3 precipitation/src/training/refit_all.py \
        --additional-data precipitation/data/processed/another_dataset.parquet
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lightgbm as lgb
import numpy as np
import pandas as pd

import config
from evaluation.metrics import mse_skill
from training import train_lgbm as tl


RUN_NAME = "rain_v2_lgbm_refit"

TARGET_COLUMNS = [
    "target_z",
    "target_mm",
    "target_mean",
    "target_sd",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train an isolated rainfall model candidate."
    )

    parser.add_argument(
        "--retraining-metadata",
        default=None,
        help=(
            "Retraining metadata JSON produced by build_retraining_data.py. "
            "Defaults to the latest metadata file in the retraining directory."
        ),
    )

    parser.add_argument(
        "--additional-data",
        action="append",
        default=None,
        help=(
            "Additional labelled Parquet dataset to include in training. "
            "Can be supplied multiple times. If omitted, the labelled file "
            "recorded in the retraining metadata is used."
        ),
    )

    return parser.parse_args()


def resolve_path(path):
    """Resolve a path relative to the repository root when necessary."""

    path = Path(path)

    if not path.is_absolute():
        path = config.REPO_ROOT / path

    return path.resolve()


def load_feature_list():
    with open(config.FEATURE_PATH, encoding="utf-8") as f:
        data = json.load(f)

    inputs = (
        data.get("inputs")
        or data.get("features")
        or data.get("feature_names")
    )

    if not inputs:
        raise ValueError("Configured feature list is empty or missing.")

    if len(inputs) != len(set(inputs)):
        raise ValueError("Configured feature list contains duplicates.")

    return inputs


def load_retraining_metadata(metadata_path=None):
    """Load the specified metadata or discover the latest available one."""

    if metadata_path is not None:
        path = resolve_path(metadata_path)

        if not path.is_file():
            raise FileNotFoundError(
                f"Retraining metadata not found: {path}"
            )

        with open(path, encoding="utf-8") as f:
            metadata = json.load(f)

        return metadata, path

    metadata_files = list(
        config.RETRAINING_DIR.glob(
            config.RETRAINING_METADATA_PATTERN
        )
    )

    if not metadata_files:
        raise FileNotFoundError(
            "No retraining metadata files were found in "
            f"{config.RETRAINING_DIR}. Run build_retraining_data.py first."
        )

    candidates = []

    for path in metadata_files:
        with open(path, encoding="utf-8") as f:
            metadata = json.load(f)

        period = metadata.get("latest_common_feature_period")

        if not period:
            raise ValueError(
                f"Metadata is missing latest_common_feature_period: {path}"
            )

        candidates.append((str(period), path, metadata))

    candidates.sort(key=lambda item: item[0])

    _, selected_path, selected_metadata = candidates[-1]

    print("Discovered retraining metadata:", selected_path)
    print(
        "Latest common feature period:",
        selected_metadata["latest_common_feature_period"],
    )

    return selected_metadata, selected_path


def validate_retraining_metadata(metadata, metadata_path, inputs):
    """Validate the metadata produced by build_retraining_data.py."""

    required = [
        "latest_common_feature_period",
        "prediction_file",
        "labelled_file",
        "features",
        "feature_count",
    ]

    missing = [
        field for field in required
        if field not in metadata
    ]

    if missing:
        raise ValueError(
            f"Retraining metadata is missing fields: {missing}"
        )

    if metadata["features"] != inputs:
        raise ValueError(
            "Retraining metadata feature list does not match "
            "the configured historical feature list."
        )

    if int(metadata["feature_count"]) != len(inputs):
        raise ValueError(
            "Retraining metadata feature_count does not match "
            "the configured feature list."
        )

    prediction_path = resolve_path(metadata["prediction_file"])
    labelled_path = resolve_path(metadata["labelled_file"])

    if not prediction_path.is_file():
        raise FileNotFoundError(
            f"Prediction-feature dataset not found: {prediction_path}"
        )

    if not labelled_path.is_file():
        raise FileNotFoundError(
            f"Labelled retraining dataset not found: {labelled_path}"
        )

    print("\nRetraining metadata:", metadata_path)
    print("Latest common feature period:", metadata["latest_common_feature_period"])
    print("Prediction features:", prediction_path)
    print("Labelled retraining data:", labelled_path)

    return prediction_path, labelled_path


def load_dataset(path, inputs, dataset_name):
    path = resolve_path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"{dataset_name} dataset not found: {path}"
        )

    required_columns = (
        ["key", "year", "month"]
        + TARGET_COLUMNS
        + list(inputs)
    )

    available_columns = set(
        pd.read_parquet(path).columns
    )

    missing = sorted(
        set(required_columns) - available_columns
    )

    if missing:
        raise ValueError(
            f"{dataset_name} dataset is missing columns: {missing}"
        )

    df = pd.read_parquet(
        path,
        columns=required_columns,
    )

    if df.empty:
        raise ValueError(
            f"{dataset_name} dataset is empty."
        )

    if df[required_columns].isna().any().any():
        raise ValueError(
            f"{dataset_name} dataset contains missing values."
        )

    numeric_columns = TARGET_COLUMNS + list(inputs)

    if not np.isfinite(
        df[numeric_columns].to_numpy(dtype="float64")
    ).all():
        raise ValueError(
            f"{dataset_name} dataset contains non-finite values."
        )

    if not pd.api.types.is_integer_dtype(df["key"]):
        raise ValueError(
            f"{dataset_name} key column must contain integers."
        )

    if not pd.api.types.is_integer_dtype(df["year"]):
        raise ValueError(
            f"{dataset_name} year column must contain integers."
        )

    if not pd.api.types.is_integer_dtype(df["month"]):
        raise ValueError(
            f"{dataset_name} month column must contain integers."
        )

    if not df["month"].between(1, 12).all():
        raise ValueError(
            f"{dataset_name} contains invalid origin months."
        )

    if df.duplicated(["key", "year", "month"]).any():
        raise ValueError(
            f"{dataset_name} contains duplicate key-year-month rows."
        )

    if (df["target_sd"] < config.SD_FLOOR).any():
        raise ValueError(
            f"{dataset_name} contains target standard deviations "
            "below the configured floor."
        )

    return df, path


def load_training_data(inputs, additional_paths):
    """Load historical data and append incoming labelled datasets."""

    historical, historical_path = load_dataset(
        config.DATA_PATH,
        inputs,
        "Historical",
    )

    if int(historical["year"].min()) != config.START_YEAR:
        raise ValueError(
            "Historical dataset does not start at the configured "
            f"year {config.START_YEAR}."
        )

    datasets = [historical]
    source_paths = [historical_path]

    print("Historical rows:", len(historical))
    print(
        "Historical years:",
        int(historical["year"].min()),
        "-",
        int(historical["year"].max()),
    )

    for index, additional_path in enumerate(additional_paths, start=1):
        additional, resolved_path = load_dataset(
            additional_path,
            inputs,
            f"Additional dataset {index}",
        )

        datasets.append(additional)
        source_paths.append(resolved_path)

        print(f"\nAdditional dataset {index}:")
        print("Path:", resolved_path)
        print("Rows:", len(additional))
        print(
            "Years:",
            int(additional["year"].min()),
            "-",
            int(additional["year"].max()),
        )

    combined = pd.concat(
        datasets,
        ignore_index=True,
    )

    duplicate_mask = combined.duplicated(
        subset=["key", "year", "month"],
        keep=False,
    )

    duplicate_count = int(duplicate_mask.sum())

    if duplicate_count > 0:
        duplicate_examples = combined.loc[
            duplicate_mask,
            ["key", "year", "month"],
        ].head(10)

        raise ValueError(
            "Combined training data contains duplicate "
            "key-year-month observations.\n"
            f"Duplicate rows: {duplicate_count}\n"
            f"Examples:\n{duplicate_examples.to_string(index=False)}"
        )

    combined = combined.sort_values(
        ["year", "month", "key"]
    ).reset_index(drop=True)

    min_year = int(combined["year"].min())
    max_year = int(combined["year"].max())

    if min_year != config.START_YEAR:
        raise ValueError(
            f"Unexpected combined start year: {min_year}"
        )

    print("\nCombined training data:")
    print("Rows:", len(combined))
    print("Years:", min_year, "-", max_year)
    print("Features:", len(inputs))
    print("Additional datasets:", len(additional_paths))
    print("Duplicate key-year-month rows:", duplicate_count)

    return combined, source_paths, len(historical)


def combined_dataset_md5(source_paths):
    """Create a reproducible fingerprint from all source dataset hashes."""

    source_hashes = {
        str(path): config.file_md5(path)
        for path in source_paths
    }

    serialized = json.dumps(
        source_hashes,
        sort_keys=True,
    ).encode("utf-8")

    combined_hash = hashlib.md5(serialized).hexdigest()

    return combined_hash, source_hashes


def main():
    args = parse_args()

    if lgb.__version__ != tl.LIGHTGBM_VERSION:
        raise RuntimeError(
            f"lightgbm {lgb.__version__}, need {tl.LIGHTGBM_VERSION}"
        )

    inputs = load_feature_list()

    retraining_metadata, retraining_metadata_path = (
        load_retraining_metadata(args.retraining_metadata)
    )

    prediction_path, default_labelled_path = (
        validate_retraining_metadata(
            retraining_metadata,
            retraining_metadata_path,
            inputs,
        )
    )

    if args.additional_data:
        additional_paths = [
            resolve_path(path)
            for path in args.additional_data
        ]
    else:
        additional_paths = [default_labelled_path]

    if prediction_path in additional_paths:
        raise ValueError(
            "The prediction-feature dataset cannot be used as labelled "
            "training data."
        )

    df, source_paths, historical_rows = load_training_data(
        inputs,
        additional_paths,
    )

    min_year = int(df["year"].min())
    max_year = int(df["year"].max())

    print("\nLightGBM version:", lgb.__version__)

    # connect to mlflow
    mlflow = config.setup_mlflow()
    import mlflow.lightgbm

    mlflow.set_experiment(
        config.EXPERIMENTS["lightgbm"]
    )

    with mlflow.start_run(
        run_name=RUN_NAME,
        log_system_metrics=True,
    ) as run:

        run_id = run.info.run_id

        # save candidate files separately from the current champion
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

        dataset_md5, source_hashes = combined_dataset_md5(
            source_paths
        )

        git_commit = config.get_git_commit()

        additional_rows = len(df) - historical_rows

        # record training configuration
        mlflow.log_params(tl.DEFAULT_PARAMS)

        mlflow.log_params({
            "clip_target_z": tl.CLIP_TARGET_Z,
            "n_features": len(inputs),
            "training_start_year": min_year,
            "training_end_year": max_year,
            "training_rows": len(df),
            "historical_rows": historical_rows,
            "additional_rows": additional_rows,
            "additional_dataset_count": len(additional_paths),
            "sd_floor": config.SD_FLOOR,
            "latest_common_feature_period": (
                retraining_metadata["latest_common_feature_period"]
            ),
        })

        mlflow.set_tags({
            "kind": "full_refit_candidate",
            "git_commit": git_commit,
            "dataset_md5": dataset_md5,
            "dataset_path": json.dumps(
                [str(path) for path in source_paths]
            ),
            "historical_dataset_path": str(config.DATA_PATH.resolve()),
            "additional_dataset_paths": json.dumps(
                [str(path) for path in additional_paths]
            ),
            "prediction_features_path": str(prediction_path),
            "retraining_metadata_path": str(
                retraining_metadata_path
            ),
            "source_dataset_hashes": json.dumps(source_hashes),
            "lightgbm_version": lgb.__version__,
            "training_years": f"{min_year}-{max_year}",
            "historical_rows": str(historical_rows),
            "additional_rows": str(additional_rows),
            "latest_common_feature_period": (
                retraining_metadata["latest_common_feature_period"]
            ),
            "normals": "train years 1901-2002 (unchanged)",
            "season_definition": "origin month t; target = months t+1..t+3",
            "evaluation_status": "in_sample_only_no_independent_test",
        })

        # train on all combined rows
        start = time.time()

        model = tl.fit_lgbm(
            df[inputs],
            df["target_z"],
        )

        fit_seconds = time.time() - start

        mlflow.log_metric(
            "fit_seconds",
            fit_seconds,
        )

        # save and reload the candidate model
        tl.save_booster(
            model,
            model_path,
        )

        booster = tl.load_booster(model_path)

        tl.check_feature_order(
            booster,
            inputs,
        )

        predictions_memory = model.predict(
            df[inputs]
        )

        predictions_reloaded = tl.predict_z(
            booster,
            df,
            inputs,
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

        if reload_diff >= 1e-9:
            raise RuntimeError(
                f"Model reload mismatch: {reload_diff}"
            )

        # this is an in-sample diagnostic, not an independent test score
        insample_skill = float(
            mse_skill(
                df["target_z"],
                predictions_reloaded,
            )
        )

        mlflow.log_metric(
            "insample_skill_all_years",
            insample_skill,
        )

        # save candidate feature list and metadata
        with open(feature_path, "w", encoding="utf-8") as f:
            json.dump(
                {"features": inputs},
                f,
                indent=2,
            )

        metadata = {
            "run_id": run_id,
            "registered_name": config.REGISTERED_MODEL,
            "registered_version": None,
            "registered_alias": None,
            "training_years": f"{min_year}-{max_year}",
            "training_rows": len(df),
            "historical_rows": historical_rows,
            "additional_rows": additional_rows,
            "additional_dataset_count": len(additional_paths),
            "n_features": len(inputs),
            "features": inputs,
            "dataset_path": [
                str(path) for path in source_paths
            ],
            "historical_dataset_path": str(config.DATA_PATH.resolve()),
            "additional_dataset_paths": [
                str(path) for path in additional_paths
            ],
            "prediction_features_path": str(prediction_path),
            "retraining_metadata_path": str(
                retraining_metadata_path
            ),
            "latest_common_feature_period": (
                retraining_metadata["latest_common_feature_period"]
            ),
            "latest_rainfall_period": (
                retraining_metadata.get("latest_rainfall_period")
            ),
            "dataset_md5": dataset_md5,
            "source_dataset_hashes": source_hashes,
            "git_commit": git_commit,
            "lightgbm_version": lgb.__version__,
            "normals": "per point and origin month, based on 1901-2002",
            "evaluation_status": (
                "in-sample diagnostic only; no independent test score"
            ),
        }

        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        # log candidate artifacts and model to mlflow
        mlflow.log_artifacts(
            str(candidate_dir),
            artifact_path="candidate_package",
        )

        mlflow.lightgbm.log_model(
            model.booster_,
            name="model",
        )

        print("\nRefit completed.")
        print("Candidate directory:", candidate_dir)
        print("Training years:", min_year, "-", max_year)
        print("Historical rows:", historical_rows)
        print("Additional rows:", additional_rows)
        print("Combined rows:", len(df))
        print("Prediction features:", prediction_path)
        print(
            "Latest common feature period:",
            retraining_metadata["latest_common_feature_period"],
        )
        print("Reload max abs diff:", reload_diff)
        print(
            "In-sample skill (not a test score):",
            round(insample_skill, 4),
        )
        print(
            "Model size MB:",
            round(model_path.stat().st_size / 1e6, 2),
        )
        print("MLflow run ID:", run_id)


if __name__ == "__main__":
    main()