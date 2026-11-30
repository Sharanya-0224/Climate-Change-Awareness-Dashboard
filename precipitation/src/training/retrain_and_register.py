"""One-command rain retrain + challenger registration for retrain_trigger.py.

Runs:
  1. run_retraining.py  (build data, refit candidate, run quality gates, build package)
  2. Export reports/registry/rain_v2_3month_lgbm_gates.csv for run_report.py
  3. register_rain.py   (upload package, register new version with `challenger` alias)

Never moves `champion`. Exits non-zero if any step or gate fails.
"""
import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
RUN_RETRAINING = REPO_ROOT / "precipitation/src/training/run_retraining.py"
REGISTER_RAIN = REPO_ROOT / "precipitation/src/training/register_rain.py"
SHARED_GATES_CSV = REPO_ROOT / "reports/registry/rain_v2_3month_lgbm_gates.csv"


def export_shared_gates_csv(run_id: str) -> None:
    """Write rain's latest candidate gates in the 4-column format run_report.py expects."""
    src = REPO_ROOT / "reports/registry" / f"rain_candidate_{run_id}_gates.csv"
    if not src.exists():
        return
    SHARED_GATES_CSV.parent.mkdir(parents=True, exist_ok=True)
    with src.open(newline="", encoding="utf-8") as fin, SHARED_GATES_CSV.open(
        "w", newline="", encoding="utf-8"
    ) as fout:
        reader = csv.DictReader(fin)
        writer = csv.DictWriter(fout, fieldnames=["gate", "passed", "threshold", "detail"])
        writer.writeheader()
        for row in reader:
            writer.writerow({
                "gate": row.get("gate", ""),
                "passed": row.get("passed", ""),
                "threshold": row.get("threshold", ""),
                "detail": f"value={row.get('value', '')}; {row.get('note', '')}".strip("; "),
            })

def sync_challenger_fingerprint() -> None:
    """Align the challenger's dataset_md5 tag with rain.current_data_fingerprint()."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from src.monitoring.models.rain import current_data_fingerprint

    fp = current_data_fingerprint()
    if not fp:
        return

    import mlflow
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    mv = client.get_model_version_by_alias("rain_v2_3month_lgbm", "challenger")
    client.set_model_version_tag("rain_v2_3month_lgbm", mv.version, "dataset_md5", fp)
    print(f"Synced challenger v{mv.version} dataset_md5 -> {fp}")

def main() -> int:
    parser = argparse.ArgumentParser(description="Retrain rain model and register challenger.")
    parser.add_argument("--evaluation-path", default=None, help="Optional parquet for --mode compare.")
    args, extra = parser.parse_known_args()

    # 1. Run retraining + gates + package validation
    proc = subprocess.run(
        [sys.executable, str(RUN_RETRAINING), *extra],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
    )
    sys.stdout.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    if proc.returncode != 0:
        return proc.returncode

    match = re.search(r"^Candidate:\s*(.+)$", proc.stdout, flags=re.MULTILINE)
    if not match:
        sys.stderr.write("Could not find Candidate directory in run_retraining.py output.\n")
        return 1
    candidate_dir = Path(match.group(1).strip())
    run_id = candidate_dir.name

    # 2. Export shared gate CSV for run_report.py
    export_shared_gates_csv(run_id)

    # 3. Register as challenger (never moves champion)
    reg_cmd = [sys.executable, str(REGISTER_RAIN), "--candidate-dir", str(candidate_dir)]
    if args.evaluation_path:
        reg_cmd += ["--mode", "compare", "--evaluation-path", args.evaluation_path]
    else:
        reg_cmd += ["--mode", "initial"]

    reg = subprocess.run(reg_cmd, cwd=REPO_ROOT)

    if reg.returncode != 0:
        return reg.returncode

    sync_challenger_fingerprint()
    return 0


if __name__ == "__main__":
    sys.exit(main())