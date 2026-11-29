
"""Register and promote rainfall model candidates through MLflow.

Initial registration:
    Technical gates + positive in-sample climatology eligibility.

Future registrations:
    Technical gates + independent candidate-versus-champion comparison.

Pending registration:
    Technical gates only. Register the candidate without promoting it,
    until independent evaluation becomes available.

The candidate run ID and registered model name are read from candidate metadata.
MLflow assigns the registry version automatically.
"""

import argparse
import json
import math
import sys
import tempfile
import pandas as pd
from datetime import datetime
from pathlib import Path

PRECIPITATION_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(PRECIPITATION_DIR))

import config
from training import package_model
from quality import rain_gates

ALIAS = config.CHAMPION_ALIAS
CHALLENGER_ALIAS = "challenger"

PACKAGE_FILES = {
    "model.txt",
    "feature_list.json",
    "metadata.json",
    "normals.csv",
    "points.csv",
    "lookup_latest.csv",
    "skill_table.csv",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Register and promote a rainfall model candidate."
    )

    parser.add_argument(
        "--candidate-dir",
        required=True,
        help="Path to the run-specific candidate directory.",
    )

    parser.add_argument(
        "--mode",
        choices=["initial", "compare", "pending"],
        required=True,
        help=(
            "Choose initial registration, candidate comparison, "
            "or pending registration awaiting independent evaluation."
        ),
    )

    parser.add_argument(
        "--evaluation-path",
        default=None,
        help="Independent evaluation parquet required in compare mode.",
    )

    args = parser.parse_args()

    if args.mode == "compare" and args.evaluation_path is None:
        parser.error("--evaluation-path is required in compare mode.")

    if args.mode == "initial" and args.evaluation_path is not None:
        parser.error("--evaluation-path is only used in compare mode.")

    if args.mode == "pending" and args.evaluation_path is not None:
        parser.error(
            "--evaluation-path is not used in pending mode. "
            "The candidate will await independent evaluation."
        )    

    return args


def load_metadata(candidate_dir):
    metadata_path = candidate_dir / "metadata.json"

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Candidate metadata not found: {metadata_path}"
        )

    with open(metadata_path) as f:
        metadata = json.load(f)

    required = [
        "run_id",
        "registered_name",
        "registered_version",
        "features",
        "n_features",
        "dataset_md5",
        "training_years",
        "lightgbm_version",
        "evaluation_status",
        "git_commit",
    ]

    missing = [key for key in required if key not in metadata]

    if missing:
        raise ValueError(
            f"Candidate metadata is missing fields: {missing}"
        )

    if metadata["registered_version"] is not None:
        raise ValueError(
            "This candidate already has a registered version."
        )

    if not metadata["features"]:
        raise ValueError("Candidate feature list is empty.")

    if metadata["n_features"] != len(metadata["features"]):
        raise ValueError(
            "Candidate n_features does not match its feature list."
        )

    return metadata, metadata_path


def check_existing_registration(client, registered_name, run_id):
    """Prevent duplicate registration without hiding registry errors."""

    versions = client.search_model_versions(
        f"name='{registered_name}'"
    )

    for version in versions:
        if run_id in str(version.source):
            raise ValueError(
                f"Candidate run already has registry version {version.version}."
            )

def get_candidate_model_uri(client, run_id):
    """Find the logged LightGBM model belonging to the candidate run."""

    run = client.get_run(run_id)

    logged_models = client.search_logged_models(
        experiment_ids=[run.info.experiment_id],
        filter_string=f"source_run_id = '{run_id}'",
        max_results=100,
    )

    matching_models = [
        model for model in logged_models
        if model.name == "model"
    ]

    if len(matching_models) != 1:
        raise RuntimeError(
            f"Expected exactly one logged model named 'model' "
            f"for run {run_id}, found {len(matching_models)}."
        )

    model_id = matching_models[0].model_id

    print("Found candidate logged model:", model_id)

    return f"models:/{model_id}"

def prepare_serving_package(candidate_dir, run_id):
    """Build the candidate package if absent, otherwise validate and reuse it.

    This only operates inside the run-specific candidate directory.
    The repository-root rain_package used by Version 1 is not touched.
    """

    package_dir = candidate_dir / "rain_package"

    if not package_dir.exists():
        print("\nBuilding candidate serving package...")
        package_model.build_package(candidate_dir)
    else:
        print("\nExisting candidate serving package found. Validating it...")

    if not package_dir.is_dir():
        raise FileNotFoundError(
            f"Serving package directory not found: {package_dir}"
        )

    actual_files = {
        path.name
        for path in package_dir.iterdir()
        if path.is_file()
    }

    missing = PACKAGE_FILES - actual_files

    if missing:
        raise ValueError(
            f"Serving package is missing required files: {sorted(missing)}"
        )

    with open(package_dir / "metadata.json") as f:
        package_metadata = json.load(f)

    if package_metadata.get("run_id") != run_id:
        raise ValueError(
            "Serving package run_id does not match the candidate run."
        )

    if package_metadata.get("registered_version") is not None:
        raise ValueError(
            "Serving package metadata must have registered_version=None."
        )

    with open(package_dir / "feature_list.json") as f:
        package_features = json.load(f).get("features")

    with open(candidate_dir / "feature_list.json") as f:
        candidate_features = json.load(f).get("features")

    if package_features != candidate_features:
        raise ValueError(
            "Serving package feature list does not match the candidate."
        )

    return package_dir


def upload_serving_package(client, run_id, package_dir):
    """Upload the package to the original candidate training run."""

    print("\nUploading serving package to candidate MLflow run...")

    client.log_artifacts(
        run_id,
        str(package_dir),
        artifact_path="rain_package",
    )

    print("Serving package uploaded under artifact path: rain_package")


def get_champion_booster(mlflow, client, registered_name, temp_dir):
    """Download the current champion model from MLflow."""

    champion_version = client.get_model_version_by_alias(
        registered_name,
        ALIAS,
    )

    print(
        "Current champion:",
        registered_name,
        "version",
        champion_version.version,
    )

    import mlflow.lightgbm

    champion = mlflow.lightgbm.load_model(
        champion_version.source
    )

    champion_path = Path(temp_dir) / "champion_model.txt"
    champion.save_model(str(champion_path))

    return champion_path, champion_version


def run_quality_checks(
    candidate_dir,
    mode,
    evaluation_path=None,
    champion_model_path=None,
):
    """Run quality gates and enforce the promotion policy."""

    table, comparison = rain_gates.run_all(
        candidate_dir,
        evaluation_path=evaluation_path,
        champion_model_path=champion_model_path,
    )

    technical = table[
        table["category"] == "technical"
    ]

    technical_passed = bool(
        len(technical) > 0 and technical["passed"].all()
    )

    if not technical_passed:
        raise RuntimeError(
            "Technical quality gates failed. Candidate will not be registered."
        )

    if mode == "initial":
        eligibility = table[
            table["gate"] == "in_sample_beats_climatology"
        ]

        if eligibility.empty or not bool(eligibility.iloc[0]["passed"]):
            raise RuntimeError(
                "Initial registration eligibility failed. "
                "Candidate will not be registered."
            )

    elif mode == "compare":
        if comparison is None:
            raise RuntimeError(
                "Independent candidate-versus-champion comparison "
                "was not performed."
            )

        performance_gate = table[
            table["gate"] == "candidate_beats_champion"
        ]

        if performance_gate.empty or not bool(
            performance_gate.iloc[0]["passed"]
        ):
            raise RuntimeError(
                "Candidate-versus-champion performance gate failed. "
                "Existing champion will be retained."
            )

        diff = float(
            comparison["comparison"]["diff_points"]
        )

        print("\nCandidate minus champion MSE skill:", diff)

        if not math.isfinite(diff) or diff <= 0:
            raise RuntimeError(
                "Candidate did not achieve a higher MSE skill point estimate. "
                "Existing champion will be retained."
            )

    elif mode == "pending":
        print(
            "\nTechnical gates passed. "
            "Candidate will be registered without promotion."
        )

    return table, comparison


def get_blocking_gate_counts(table, mode):
    """Count the gates required for the selected registration mode."""

    technical = table[
        table["category"] == "technical"
    ]

    blocking = technical.copy()

    if mode == "initial":
        eligibility = table[
            table["gate"] == "in_sample_beats_climatology"
        ]
        blocking = pd.concat(
            [blocking, eligibility],
            ignore_index=True,
        )

    elif mode == "compare":
        comparison_gate = table[
            table["category"] == "performance_comparison"
        ]
        blocking = pd.concat(
            [blocking, comparison_gate],
            ignore_index=True,
        )

    elif mode == "pending":
        # only technical gates are required before independent evaluation
        blocking = technical.copy()

    if blocking.empty:
        raise RuntimeError("No blocking quality gates were found.")

    passed = int(blocking["passed"].astype(bool).sum())
    total = len(blocking)

    if passed != total:
        raise RuntimeError(
            "One or more blocking quality gates failed."
        )

    return passed, total


def finite_metrics(values, prefix):
    """Return numeric, finite MLflow metrics."""

    metrics = {}

    for key, value in values.items():
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            metrics[f"{prefix}_{key}"] = float(value)

    return metrics


def register_candidate(
    mlflow,
    client,
    metadata,
    table,
    comparison,
    gates_csv,
    candidate_dir,
    metadata_path,
    package_dir,
    mode,
    champion_version=None,
):
    """Register a candidate and promote it after all checks succeed."""

    run_id = metadata["run_id"]
    registered_name = metadata["registered_name"]

    check_existing_registration(
        client,
        registered_name,
        run_id,
    )

    if not gates_csv.exists():
        raise FileNotFoundError(
            f"Quality gates report not found: {gates_csv}"
        )

    blocking_passed, blocking_total = get_blocking_gate_counts(
        table,
        mode,
    )

    # Upload the serving package to the original candidate training run.
    upload_serving_package(
        client,
        run_id,
        package_dir,
    )

    model_uri = get_candidate_model_uri(client, run_id)

    mlflow.set_experiment(
        config.EXPERIMENTS["lightgbm"]
    )

    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")

    with mlflow.start_run(
        run_name=f"register_rain_candidate_{stamp}"
    ) as registration_run:

        registration_run_id = registration_run.info.run_id

        mlflow.set_tags({
            "kind": "model_registration",
            "trained_run_id": run_id,
            "registered_model": registered_name,
            "promotion_mode": mode,
            "dataset_md5": metadata["dataset_md5"],
            "git_commit": config.get_git_commit(),
        })

        mlflow.log_params({
            "trained_run_id": run_id,
            "training_years": str(metadata["training_years"]),
            "n_features": metadata["n_features"],
            "promotion_mode": mode,
        })

        gate_metrics = {
            f"gate_{row['gate']}": float(bool(row["passed"]))
            for _, row in table.iterrows()
        }

        mlflow.log_metrics(gate_metrics)

        mlflow.log_artifact(
            str(gates_csv),
            artifact_path="gates",
        )

        if comparison is not None:
            mlflow.log_metrics(
                finite_metrics(comparison["candidate"], "candidate")
            )

            mlflow.log_metrics(
                finite_metrics(comparison["champion"], "champion")
            )

            mlflow.log_metrics(
                finite_metrics(comparison["comparison"], "comparison")
            )

            yearly_path = candidate_dir / "yearly_comparison.csv"

            comparison["yearly"].to_csv(
                yearly_path,
                index=False,
            )

            mlflow.log_artifact(
                str(yearly_path),
                artifact_path="comparison",
            )

        # Register the original candidate model artifact.
        model_version = mlflow.register_model(
            model_uri=model_uri,
            name=registered_name,
        )

        version = int(model_version.version)

        registered_version = client.get_model_version(
            registered_name,
            version,
        )

        if registered_version.status != "READY":
            raise RuntimeError(
                f"Registered model version is not READY: "
                f"{registered_version.status}"
            )

        version_tags = {
            "trained_run_id": run_id,
            "registration_run_id": registration_run_id,
            "training_years": metadata["training_years"],
            "dataset_md5": metadata["dataset_md5"],
            "lightgbm_version": metadata["lightgbm_version"],
            "promotion_mode": mode,
            "evaluation_status": metadata["evaluation_status"],
            "git_commit": metadata["git_commit"],
            "champion_model": "lightgbm",
        }

        if mode == "pending":
            version_tags.update({
                "technical_gates_passed": f"{blocking_passed}/{blocking_total}",
                "promotion_status": "pending_evaluation",
                "evaluation_status": "awaiting_independent_evaluation",
            })
        else:
            version_tags.update({
                "gates_passed": f"{blocking_passed}/{blocking_total}",
                "promotion_status": "pending_approval",
            })

        if comparison is not None:
            comparison_metrics = comparison["comparison"]
            cand_metrics = comparison.get("candidate") or {}
            cand_skill = cand_metrics.get("mse_skill", cand_metrics.get("skill"))

            version_tags.update({
                "candidate_champion_skill_difference": str(
                    comparison_metrics["diff_points"]
                ),
                "comparison_ci_lower_95": str(
                    comparison_metrics["lower_95"]
                ),
                "comparison_ci_upper_95": str(
                    comparison_metrics["upper_95"]
                ),
                "comparison_note": (
                    f"diff={comparison_metrics['diff_points']:.4f}, "
                    f"95% CI=[{comparison_metrics['lower_95']:.4f}, "
                    f"{comparison_metrics['upper_95']:.4f}]"
                ),
            })

            if champion_version is not None:
                version_tags["compared_with_version"] = str(
                    champion_version.version
                )

            if cand_skill is not None and math.isfinite(float(cand_skill)):
                version_tags["final_exam_skill_pct"] = f"{float(cand_skill) * 100:.2f}"

        for key, value in version_tags.items():
            client.set_model_version_tag(
                registered_name,
                version,
                key,
                str(value),
            )

        client.update_model_version(
            registered_name,
            version,
            description=(
                "India 0.25-degree grid, three-month rainfall anomaly "
                f"LightGBM model. Training years: {metadata['training_years']}. "
                f"Promotion mode: {mode}."
            ),
        )

        # set challenger alias only; champion is moved by the shared approval workflow
        if mode != "pending":
            client.set_registered_model_alias(
                registered_name,
                CHALLENGER_ALIAS,
                version,
            )
        else:
            print(
                "\nPending candidate registered. "
                "Champion and challenger aliases have not been changed."
            )

        # update local candidate metadata after registration
        metadata["registered_version"] = version
        metadata["registration_run_id"] = registration_run_id
        metadata["promotion_mode"] = mode

        if mode == "pending":
            metadata["promotion_status"] = "pending_evaluation"
            metadata["evaluation_status"] = "awaiting_independent_evaluation"
        else:
            metadata["registered_alias"] = CHALLENGER_ALIAS
            metadata["promotion_status"] = "pending_approval"

        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        print("\nRegistration successful.")
        print("Registered model:", registered_name)
        print("Registry version:", version)
        print("Training run:", run_id)
        print("Registration run:", registration_run_id)
        print("Blocking gates passed:", f"{blocking_passed}/{blocking_total}")

        if mode == "pending":
            print("Promotion status: pending independent evaluation")
            print("Champion alias unchanged:", ALIAS)
        else:
            print("Challenger alias set:", CHALLENGER_ALIAS)
            print("Promotion status: pending_approval (champion unchanged)")

        print("Candidate metadata updated:", metadata_path)
        print("Serving package uploaded:", "rain_package/")


def main():
    args = parse_args()

    candidate_dir = Path(args.candidate_dir).resolve()

    if not candidate_dir.is_dir():
        raise FileNotFoundError(
            f"Candidate directory does not exist: {candidate_dir}"
        )

    metadata, metadata_path = load_metadata(candidate_dir)

    if metadata["registered_name"] != config.REGISTERED_MODEL:
        raise ValueError(
            "Candidate registered_name does not match config.REGISTERED_MODEL."
        )

    if candidate_dir.name != metadata["run_id"]:
        raise ValueError(
            "The candidate directory name must match the run ID in metadata."
        )

    print("Candidate directory:", candidate_dir)
    print("Candidate run:", metadata["run_id"])
    print("Registered model:", metadata["registered_name"])
    print("Training years:", metadata["training_years"])
    print("Promotion mode:", args.mode)

    mlflow = config.setup_mlflow()
    client = mlflow.MlflowClient()

    # Build or validate the serving package before running registration.
    package_dir = prepare_serving_package(
        candidate_dir,
        metadata["run_id"],
    )

    if args.mode == "compare":
        with tempfile.TemporaryDirectory() as temp_dir:
            champion_model_path, champion_version = get_champion_booster(
                mlflow,
                client,
                metadata["registered_name"],
                temp_dir,
            )

            print(
                "Comparing against champion registry version:",
                champion_version.version,
            )

            table, comparison = run_quality_checks(
                candidate_dir,
                args.mode,
                evaluation_path=args.evaluation_path,
                champion_model_path=champion_model_path,
            )

            gates_csv = (
                config.GATES_DIR
                / f"rain_candidate_{metadata['run_id']}_gates.csv"
            )

            register_candidate(
                mlflow,
                client,
                metadata,
                table,
                comparison,
                gates_csv,
                candidate_dir,
                metadata_path,
                package_dir,
                args.mode,
                champion_version=champion_version,
            )

    else:
        table, comparison = run_quality_checks(
            candidate_dir,
            args.mode,
        )

        gates_csv = (
            config.GATES_DIR
            / f"rain_candidate_{metadata['run_id']}_gates.csv"
        )

        register_candidate(
            mlflow,
            client,
            metadata,
            table,
            comparison,
            gates_csv,
            candidate_dir,
            metadata_path,
            package_dir,
            args.mode,
        )


if __name__ == "__main__":
    main()
