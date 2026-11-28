
"""Refit the selected LightGBM model on the full available dataset.

Creates an isolated candidate package and MLflow run.
Does not overwrite the current champion package or register a model.
Run from the repo root:
    python3 precipitation/src/training/refit_all.py
"""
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


def main():
    assert lgb.__version__ == tl.LIGHTGBM_VERSION, (
        f"lightgbm {lgb.__version__}, need {tl.LIGHTGBM_VERSION}"
    )

    # load the configured feature list and full dataset
    with open(config.FEATURE_PATH) as f:
        inputs = json.load(f)["inputs"]

    df = pd.read_parquet(
        config.DATA_PATH,
        columns=["year", "target_z"] + inputs
    )

    min_year = int(df["year"].min())
    max_year = int(df["year"].max())

    assert min_year == config.START_YEAR, (
        f"unexpected start year: {min_year}"
    )
    assert max_year == config.END_YEAR, (
        f"unexpected end year: {max_year}"
    )
    assert len(df) > 0, "dataset is empty"
    assert not df[["target_z"] + inputs].isna().any().any(), (
        "training data contains missing values"
    )

    print("rows:", len(df))
    print("years:", min_year, "-", max_year)
    print("features:", len(inputs))

    # connect to mlflow
    mlflow = config.setup_mlflow()
    import mlflow.lightgbm

    mlflow.set_experiment(config.EXPERIMENTS["lightgbm"])

    with mlflow.start_run(
        run_name=RUN_NAME,
        log_system_metrics=True
    ) as run:

        run_id = run.info.run_id

        # save candidate files separately from the current champion
        candidate_dir = (
            config.PRECIP_DIR / "inference" / "candidates" / run_id
        )
        candidate_dir.mkdir(parents=True, exist_ok=False)

        model_path = candidate_dir / "model.txt"
        feature_path = candidate_dir / "feature_list.json"
        metadata_path = candidate_dir / "metadata.json"

        # record training configuration
        mlflow.log_params(tl.DEFAULT_PARAMS)
        mlflow.log_params({
            "clip_target_z": tl.CLIP_TARGET_Z,
            "n_features": len(inputs),
            "training_start_year": min_year,
            "training_end_year": max_year,
            "training_rows": len(df),
            "sd_floor": config.SD_FLOOR,
        })

        dataset_md5 = config.file_md5(config.DATA_PATH)
        git_commit = config.get_git_commit()

        mlflow.set_tags({
            "kind": "full_refit_candidate",
            "git_commit": git_commit,
            "dataset_md5": dataset_md5,
            "dataset_path": str(config.DATA_PATH),
            "lightgbm_version": lgb.__version__,
            "training_years": f"{min_year}-{max_year}",
            "normals": "train years 1901-2002 (unchanged)",
            "season_definition": "origin month t; target = months t+1..t+3",
            "evaluation_status": "in_sample_only_no_independent_test",
        })

        # train on all available rows
        start = time.time()
        model = tl.fit_lgbm(df[inputs], df["target_z"])
        fit_seconds = time.time() - start

        mlflow.log_metric("fit_seconds", fit_seconds)

        # save and reload the candidate model
        tl.save_booster(model, model_path)
        booster = tl.load_booster(model_path)
        tl.check_feature_order(booster, inputs)

        predictions_memory = model.predict(df[inputs])
        predictions_reloaded = tl.predict_z(booster, df, inputs)

        reload_diff = float(
            np.max(np.abs(predictions_memory - predictions_reloaded))
        )

        mlflow.log_metric("reload_max_abs_diff", reload_diff)
        assert reload_diff < 1e-9, (
            f"model reload mismatch: {reload_diff}"
        )

        # this is an in-sample diagnostic, not an independent test score
        insample_skill = float(
            mse_skill(df["target_z"], predictions_reloaded)
        )
        mlflow.log_metric(
            "insample_skill_all_years",
            insample_skill
        )

        # save the candidate's feature list and metadata
        with open(feature_path, "w") as f:
            json.dump({"features": inputs}, f, indent=2)

        metadata = {
            "run_id": run_id,
            "registered_name": config.REGISTERED_MODEL,
            "registered_version": None,
            "registered_alias": None,
            "training_years": f"{min_year}-{max_year}",
            "training_rows": len(df),
            "n_features": len(inputs),
            "features": inputs,
            "dataset_path": str(config.DATA_PATH),
            "dataset_md5": dataset_md5,
            "git_commit": git_commit,
            "lightgbm_version": lgb.__version__,
            "normals": "per point and origin month, based on 1901-2002",
            "evaluation_status": (
                "in-sample diagnostic only; no independent test score"
            ),
        }

        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        # log candidate artifacts and model to mlflow
        mlflow.log_artifacts(
            str(candidate_dir),
            artifact_path="candidate_package"
        )

        mlflow.lightgbm.log_model(
            model.booster_,
            name="model"
        )

        print("\nrefit completed")
        print("candidate directory:", candidate_dir)
        print("training years:", f"{min_year}-{max_year}")
        print("reload max abs diff:", reload_diff)
        print("in-sample skill (not a test score):", round(insample_skill, 4))
        print("model size MB:", round(model_path.stat().st_size / 1e6, 2))
        print("MLflow run ID:", run_id)


if __name__ == "__main__":
    main()