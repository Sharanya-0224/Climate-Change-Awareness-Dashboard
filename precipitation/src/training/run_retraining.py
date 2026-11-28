
"""Orchestrate the rainfall model retraining workflow.

Runs:
1. build retraining data
2. refit the LightGBM candidate
3. run candidate quality gates
4. build and validate the serving package

Does not register a model or change the champion alias.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
PRECIP_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = PRECIP_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

if str(PRECIP_DIR) not in sys.path:
    sys.path.insert(0, str(PRECIP_DIR))

import config
from quality import rain_gates
from training import package_model


BUILDER_PATH = SRC_DIR / "features" / "build_retraining_data.py"
REFIT_PATH = SRC_DIR / "training" / "refit_all.py"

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
        description="Run the rainfall model retraining workflow."
    )

    parser.add_argument(
        "--incoming-monthly",
        type=Path,
        required=True,
        help="Incoming monthly rainfall CSV or Parquet.",
    )

    parser.add_argument(
        "--historical-monthly",
        type=Path,
        default=config.MONTHLY_CLEAN_PATH,
    )

    parser.add_argument(
        "--indices-dir",
        type=Path,
        default=config.RAW,
    )

    parser.add_argument(
        "--point-region",
        type=Path,
        default=config.POINT_REGION_PATH,
    )

    parser.add_argument(
        "--feature-list",
        type=Path,
        default=config.FEATURE_PATH,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.RETRAINING_DIR,
    )

    parser.add_argument(
        "--extension-path",
        type=Path,
        default=None,
    )

    return parser.parse_args()


def resolve_path(path):
    path = Path(path)

    if not path.is_absolute():
        path = REPO_ROOT / path

    return path.resolve()


def run_command(command, stage):
    print(f"\n{'=' * 60}")
    print(stage)
    print(f"{'=' * 60}")

    result = subprocess.run(
        command,
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
    )

    if result.stdout:
        print(result.stdout)

    if result.returncode != 0:
        if result.stderr:
            print(result.stderr)

        raise RuntimeError(
            f"{stage} failed with exit code {result.returncode}."
        )

    return result.stdout


def build_retraining_data(args):
    command = [
        sys.executable,
        str(BUILDER_PATH),
        "--incoming-monthly",
        str(resolve_path(args.incoming_monthly)),
        "--historical-monthly",
        str(resolve_path(args.historical_monthly)),
        "--indices-dir",
        str(resolve_path(args.indices_dir)),
        "--point-region",
        str(resolve_path(args.point_region)),
        "--feature-list",
        str(resolve_path(args.feature_list)),
        "--output-dir",
        str(resolve_path(args.output_dir)),
    ]

    if args.extension_path is not None:
        command.extend([
            "--extension-path",
            str(resolve_path(args.extension_path)),
        ])

    output = run_command(
        command,
        "STEP 1: BUILD RETRAINING DATA",
    )

    metadata_lines = [
        line.split("Metadata:", 1)[1].strip()
        for line in output.splitlines()
        if line.strip().startswith("Metadata:")
    ]

    if len(metadata_lines) != 1:
        raise RuntimeError(
            "Could not identify the retraining metadata path "
            "from the data-builder output."
        )

    metadata_path = resolve_path(metadata_lines[0])

    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Retraining metadata not found: {metadata_path}"
        )

    with open(metadata_path, encoding="utf-8") as f:
        metadata = json.load(f)

    required = [
        "latest_common_feature_period",
        "prediction_file",
        "labelled_file",
        "features",
        "feature_count",
    ]

    missing = [
        key for key in required
        if key not in metadata
    ]

    if missing:
        raise ValueError(
            f"Retraining metadata is missing fields: {missing}"
        )

    print("Selected retraining metadata:", metadata_path)

    return metadata_path


def run_refit(metadata_path):
    candidate_root = (
        config.PRECIP_DIR
        / "inference"
        / "candidates"
    )

    candidate_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    previous_candidates = {
        path.name
        for path in candidate_root.iterdir()
        if path.is_dir()
    }

    command = [
        sys.executable,
        str(REFIT_PATH),
        "--retraining-metadata",
        str(metadata_path),
    ]

    run_command(
        command,
        "STEP 2: REFIT LIGHTGBM CANDIDATE",
    )

    current_candidates = {
        path.name
        for path in candidate_root.iterdir()
        if path.is_dir()
    }

    new_candidates = current_candidates - previous_candidates

    if len(new_candidates) != 1:
        raise RuntimeError(
            "Expected exactly one new candidate directory after refitting, "
            f"found {len(new_candidates)}."
        )

    candidate_dir = candidate_root / new_candidates.pop()

    metadata_file = candidate_dir / "metadata.json"

    if not metadata_file.is_file():
        raise FileNotFoundError(
            f"Candidate metadata not found: {metadata_file}"
        )

    with open(metadata_file, encoding="utf-8") as f:
        candidate_metadata = json.load(f)

    if candidate_metadata.get("registered_version") is not None:
        raise ValueError(
            "New candidate unexpectedly has a registered version."
        )

    with open(metadata_path, encoding="utf-8") as f:
        retraining_metadata = json.load(f)

    if candidate_metadata.get("latest_common_feature_period") != (
        retraining_metadata["latest_common_feature_period"]
    ):
        raise ValueError(
            "Candidate metadata does not match the selected "
            "retraining metadata."
        )

    print("Candidate directory:", candidate_dir)
    print("Candidate run ID:", candidate_metadata["run_id"])

    return candidate_dir



def run_quality_gates(candidate_dir):
    print("\n" + "=" * 60)
    print("STAGE 3: QUALITY GATES")
    print("=" * 60)

    table, comparison = rain_gates.run_all(candidate_dir)

    technical = table[table["category"] == "technical"]
    eligibility = table[
        table["category"] == "in_sample_eligibility"
    ]

    if "in_sample_beats_climatology" not in set(eligibility["gate"]):
        raise RuntimeError(
            "Required in-sample climatology eligibility gate is missing."
        )

    failed_technical = technical[~technical["passed"]]
    failed_eligibility = eligibility[~eligibility["passed"]]

    if not failed_technical.empty:
        print("\nFailed technical gates:")
        print(
            failed_technical[
                ["gate", "value", "threshold", "note"]
            ].to_string(index=False)
        )

    if not failed_eligibility.empty:
        print("\nFailed in-sample eligibility gates:")
        print(
            failed_eligibility[
                ["gate", "value", "threshold", "note"]
            ].to_string(index=False)
        )

    if not failed_technical.empty or not failed_eligibility.empty:
        raise RuntimeError(
            "Candidate failed quality gates. "
            "Package creation has been stopped."
        )

    print("\nAll required quality gates passed.")

    return table



def build_and_validate_package(candidate_dir):
    print(f"\n{'=' * 60}")
    print("STEP 4: BUILD SERVING PACKAGE")
    print(f"{'=' * 60}")

    package_dir = package_model.build_package(
        candidate_dir
    )

    actual_files = {
        path.name
        for path in package_dir.iterdir()
        if path.is_file()
    }

    missing = PACKAGE_FILES - actual_files

    if missing:
        raise ValueError(
            f"Serving package is missing files: {sorted(missing)}"
        )

    with open(package_dir / "metadata.json", encoding="utf-8") as f:
        package_metadata = json.load(f)

    with open(candidate_dir / "metadata.json", encoding="utf-8") as f:
        candidate_metadata = json.load(f)

    if package_metadata.get("run_id") != candidate_metadata["run_id"]:
        raise ValueError(
            "Serving package run ID does not match the candidate."
        )

    if package_metadata.get("registered_version") is not None:
        raise ValueError(
            "Serving package must not have a registered version."
        )

    with open(package_dir / "feature_list.json", encoding="utf-8") as f:
        package_features = json.load(f).get("features")

    if package_features != candidate_metadata["features"]:
        raise ValueError(
            "Serving package feature list does not match the candidate."
        )

    print("Serving package validated:", package_dir)

    return package_dir


def main():
    args = parse_args()

    print("Rainfall retraining workflow")
    print("Repository:", REPO_ROOT)
    print("Incoming rainfall:", resolve_path(args.incoming_monthly))

    metadata_path = build_retraining_data(args)

    candidate_dir = run_refit(metadata_path)

    run_quality_gates(candidate_dir)

    package_dir = build_and_validate_package(candidate_dir)

    print(f"\n{'=' * 60}")
    print("RETRAINING WORKFLOW COMPLETED")
    print(f"{'=' * 60}")

    print("Candidate:", candidate_dir)
    print("Serving package:", package_dir)
    print("Registration: NOT PERFORMED")
    print("Champion alias: UNCHANGED")


if __name__ == "__main__":
    main()