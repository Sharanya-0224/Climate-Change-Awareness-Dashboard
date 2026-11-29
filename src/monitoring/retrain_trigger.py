"""
monitoring/retrain_trigger.py

The retraining trigger: closes the loop  drift detected -> retrain -> gates -> registry.

    python src/monitoring/retrain_trigger.py --model m3 --dry-run   # say what it would do
    python src/monitoring/retrain_trigger.py --model m3             # really retrain if drift
    python src/monitoring/retrain_trigger.py --model m3 --force     # retrain anyway (e.g. new data)

What it does
  1. Reads reports/monitoring/<model>/drift_latest.json (written by drift_check.py).
  2. If drift was detected (or --force): runs the model's RETRAIN_COMMAND, which is
     the training script (exams + champion rule) and then register_champions.py
     (refit on all years + quality gates). register_champions.py registers a new
     version and moves the "champion" alias ONLY if every gate passes. If a gate
     fails, it stops with an error and the old champion keeps serving.
  3. Writes one line to reports/monitoring/retraining_log.csv either way, so there
     is a record of every decision (governance: who/what retrained, why, result).
     With --publish the same line goes to Loki, for the shared dashboard.

  A DRIFT verdict from fewer than 500 predictions is not acted on: we measured that
  small batches give false alarms (reports/monitoring/n200), so the trigger says so
  and does nothing unless --force is given.

Why the gates still decide: retraining is not automatically an improvement. If the
drift is "CO2 above anything ever measured", no amount of retraining on the past can
teach the model about the future; the honest response is to keep flagging those
answers as what-ifs. Retraining helps when NEW real data exists (for example 2025
temperatures). So the trigger proposes, the gates decide.

Redeploy: the new champion reaches the live API through CI. The next push to
india-climate makes the docker job download models:/<name>@champion, rebuild,
test and deploy.

Exit code: 0 nothing to do or retrain succeeded, 1 a retrain command failed (gates
or error), 2 no drift result to read.
"""
import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from monitoring import models as model_specs     # noqa: E402

OUT_DIR = Path("reports/monitoring")
LOG_FIELDS = ["ts", "model", "trigger", "drift_checked_at", "drift_share", "drift_detected",
              "retraining_needed", "action", "commands", "return_code", "note"]
ACTION_NUM = {"no_action": 0, "dry_run": 1, "retrained": 2, "failed": 3}


def commands_for(spec):
    """RETRAIN_COMMAND may be one command (list of words) or several (list of lists).
    'python'/'python3' is replaced by the Python running this script (the venv's)."""
    cmd = spec.RETRAIN_COMMAND
    cmds = [cmd] if cmd and isinstance(cmd[0], str) else list(cmd)
    return [[sys.executable if w in ("python", "python3") else w for w in c] for c in cmds]


def append_log(row, out_dir=OUT_DIR):
    path = Path(out_dir) / "retraining_log.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LOG_FIELDS})
    return path


def trigger(key, dry_run=False, force=False, out_dir=OUT_DIR, runner=subprocess.run):
    spec = model_specs.get(key)
    latest = Path(out_dir) / key / "drift_latest.json"
    drift = json.loads(latest.read_text()) if latest.exists() else None
    if drift is None and not force:
        return None, f"no drift result at {latest}: run drift_check.py --model {key} first"

    cmds = commands_for(spec)
    row = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
           "model": key, "trigger": "forced" if force else "drift",
           "drift_checked_at": (drift or {}).get("checked_at", ""),
           "drift_share": (drift or {}).get("drift_share", ""),
           "drift_detected": (drift or {}).get("drift_detected", ""),
           "commands": " && ".join(" ".join(Path(w).name if w == sys.executable else w for w in c)
                                   for c in cmds)}

    row["retraining_needed"] = 1 if (force or drift["drift_detected"]) else 0
    if not force and not drift["drift_detected"]:
        row.update(action="no_action", note="latest drift check found no drift")
    elif not force and drift.get("window_reliable") is False:
        # a DRIFT verdict from too few predictions can be sampling noise: do not retrain on it
        row.update(action="no_action", retraining_needed=0,
                   note="drift check used too few predictions to trust: " + drift.get("window_note", ""))
    elif dry_run:
        row.update(action="dry_run", note="would retrain; nothing was run")
    else:
        missing = [c[1] for c in cmds if len(c) > 1 and c[1].endswith(".py") and not Path(c[1]).exists()]
        if missing:
            row.update(action="failed", return_code="", note=f"script(s) not found: {missing}")
        else:
            code = 0
            for c in cmds:
                print("running:", " ".join(c))
                code = runner(c).returncode
                if code != 0:
                    break
            row.update(action="retrained" if code == 0 else "failed", return_code=code,
                       note=("gates passed: new champion registered; push to redeploy"
                             if code == 0 else
                             "a step failed (often a quality gate): old champion keeps serving"))
    append_log(row, out_dir)
    return row, None


def publish(row, env):
    """Send the decision to Loki (kind="retrain"), where Grafana Cloud reads it."""
    from monitoring import loki
    if not loki.sending_enabled():
        return "NOT PUBLISHED: set LOKI_URL, LOKI_USER and LOKI_TOKEN (write token) first"
    record = dict(row, action_num=ACTION_NUM.get(row.get("action"), -1),
                  retrained_num=1 if row.get("action") == "retrained" else 0)
    loki.send_event("retrain", env, row["model"], record)
    if loki.flush(15) and loki.stats["failed_batches"] == 0:
        return f"published to Grafana Cloud (Loki, env={env}, kind=retrain)"
    return "NOT PUBLISHED: Loki did not accept the decision (see the warning above)"


def main(argv=None):
    p = argparse.ArgumentParser(description="Retrain a model when drift was detected")
    p.add_argument("--model", required=True, choices=model_specs.KEYS)
    p.add_argument("--dry-run", action="store_true", help="only say what would happen")
    p.add_argument("--force", action="store_true", help="retrain even without drift")
    p.add_argument("--out-dir", default=str(OUT_DIR))
    p.add_argument("--publish", action="store_true",
                   help="also send the decision to Loki for the shared dashboard (needs LOKI_TOKEN)")
    p.add_argument("--env", default="render", help="with --publish: which API the decision is about")
    a = p.parse_args(argv)

    row, problem = trigger(a.model, a.dry_run, a.force, a.out_dir)
    if problem:
        print("RETRAIN TRIGGER NOT RUN:", problem)
        return 2
    if a.publish:
        print(publish(row, a.env))
    print(f"{a.model}: drift share {row['drift_share']} detected={row['drift_detected']} "
          f"-> action: {row['action'].upper()}")
    print(f"  {row['note']}")
    if row["action"] in ("dry_run", "retrained", "failed"):
        print(f"  commands: {row['commands']}")
    print(f"logged in {Path(a.out_dir) / 'retraining_log.csv'}")
    return 1 if row["action"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
