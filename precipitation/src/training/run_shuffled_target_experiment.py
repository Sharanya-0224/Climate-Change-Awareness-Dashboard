
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from training import train_lgbm as tl
from quality import rain_gates


EXPERIMENT_NAME = "rain_v2_3month_degradation"
RUN_NAME = "shuffled_targets"
SHUFFLE_SEED = 42


def main():
    mlflow = config.setup_mlflow()
    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name=RUN_NAME) as run:
        run_id = run.info.run_id

        print("MLflow experiment:", EXPERIMENT_NAME)
        print("Run name:", RUN_NAME)
        print("Run ID:", run_id)

        # load the original feature list
        with open(config.FEATURE_PATH) as f:
            features = json.load(f)["inputs"]

        # load the original dataset
        columns = [
            "key",
            "year",
            "month",
            "target_z",
            "target_mm",
            "target_mean",
            "target_sd",
        ] + features

        data = pd.read_parquet(
            config.DATA_PATH,
            columns=columns,
        )

        # use the same training period and temporal buffer
        train, _ = tl.make_split(
            data,
            train_start=1901,
            train_end=2002,
            val_start=2003,
            val_end=2013,
            buffer=True,
        )

        X_train = train[features]
        y_train = train["target_z"].to_numpy(dtype="float64")

        print("Training rows:", len(train))
        print("Training years:", train["year"].min(), "-", train["year"].max())
        print("Number of features:", len(features))

        # shuffle the targets while keeping features and rows unchanged
        rng = np.random.default_rng(SHUFFLE_SEED)
        shuffled_y = rng.permutation(y_train)

        print("\nOriginal target mean:", float(y_train.mean()))
        print("Shuffled target mean:", float(shuffled_y.mean()))
        print("Original target std:", float(y_train.std()))
        print("Shuffled target std:", float(shuffled_y.std()))

        # train the deliberately degraded model
        model = tl.fit_lgbm(X_train, shuffled_y)

        # save the candidate in its own directory
        candidate_dir = (
            config.PRECIP_DIR
            / "inference"
            / "candidates"
            / run_id
        )
        candidate_dir.mkdir(parents=True, exist_ok=True)

        model_path = candidate_dir / "model.txt"
        tl.save_booster(model, model_path)

        with open(candidate_dir / "feature_list.json", "w") as f:
            json.dump({"features": features}, f, indent=2)

        metadata = {
            "run_id": run_id,
            "model_name": "rain_v2_3month_lgbm_shuffled_targets",
            "training_years": "1901-2002",
            "training_rows": len(train),
            "feature_count": len(features),
            "shuffle_seed": SHUFFLE_SEED,
            "target": "shuffled_target_z",
            "registration_status": "not_registered",
            "experiment": EXPERIMENT_NAME,
        }

        with open(candidate_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        # run the existing quality gates
        gate_table, _ = rain_gates.run_all(
            candidate_dir=candidate_dir,
        )

        # identify the actual blocking gates
        technical = gate_table[
            gate_table["category"] == "technical"
        ]

        eligibility = gate_table[
            gate_table["gate"] == "in_sample_beats_climatology"
        ]

        technical_passed = bool(technical["passed"].all())
        eligibility_passed = bool(eligibility["passed"].all())

        rejected = not (technical_passed and eligibility_passed)

        failed_gates = gate_table[
            (gate_table["passed"] == False)
            & (gate_table["category"] != "performance_comparison")
        ]["gate"].tolist()

        # log parameters and gate results
        mlflow.log_params({
            "training_start": 1901,
            "training_end": 2002,
            "feature_count": len(features),
            "training_rows": len(train),
            "shuffle_seed": SHUFFLE_SEED,
            "target_shuffled": True,
            "candidate_type": "deliberately_degraded",
        })

        mlflow.log_metrics({
            "technical_gates_passed": int(technical_passed),
            "in_sample_eligibility_passed": int(eligibility_passed),
            "candidate_rejected": int(rejected),
        })

        for _, row in gate_table.iterrows():
            mlflow.log_metric(
                f"gate_{row['gate']}_passed",
                int(row["passed"]),
            )

            if isinstance(row["value"], (int, float, np.integer, np.floating)):
                if np.isfinite(row["value"]):
                    mlflow.log_metric(
                        f"gate_{row['gate']}_value",
                        float(row["value"]),
                    )

        mlflow.set_tags({
            "registration_status": "not_registered",
            "candidate_status": "rejected" if rejected else "not_rejected",
            "target_shuffling": "true",
            "champion_modified": "false",
        })

        # save the summary
        summary = {
            **metadata,
            "technical_gates_passed": technical_passed,
            "in_sample_eligibility_passed": eligibility_passed,
            "candidate_rejected": rejected,
            "failed_gates": failed_gates,
            "gate_results": gate_table.to_dict(orient="records"),
        }

        summary_dir = config.REPO_ROOT / "reports" / "degradation"
        summary_dir.mkdir(parents=True, exist_ok=True)

        summary_path = summary_dir / f"shuffled_targets_{run_id}.json"

        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=str)

        # log the candidate package and evidence to mlflow
        mlflow.log_artifacts(
            str(candidate_dir),
            artifact_path="candidate_package",
        )

        mlflow.log_artifact(
            str(summary_path),
            artifact_path="degradation_evidence",
        )

        gate_report = (
            config.GATES_DIR
            / f"rain_candidate_{run_id}_gates.csv"
        )

        if gate_report.exists():
            mlflow.log_artifact(
                str(gate_report),
                artifact_path="quality_gates",
            )

        print("\nFinal result")
        print("Technical gates passed:", technical_passed)
        print("In-sample eligibility passed:", eligibility_passed)
        print("Candidate rejected:", rejected)
        print("Failed gates:", failed_gates)
        print("Registration status: not_registered")
        print("Champion modified: false")
        print("Candidate directory:", candidate_dir)
        print("Summary saved:", summary_path)
        print("MLflow run ID:", run_id)


if __name__ == "__main__":
    main()
