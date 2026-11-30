"""
monitoring/retrain_trigger.py

The retraining trigger: closes the loop  drift detected -> retrain -> gates -> registry.

    python src/monitoring/retrain_trigger.py --model m3 --dry-run   # say what it would do
    python src/monitoring/retrain_trigger.py --model m3             # really retrain if drift
    python src/monitoring/retrain_trigger.py --model m3 --force     # retrain anyway (e.g. new data)

What it does
  1. Reads reports/monitoring/<model>/drift_latest.json (written by drift_check.py):
     did the inputs drift?
  2. Asks data_check.py: has new data arrived since the champion was trained?
  3. Decides with a fixed table (decide() below):

        drift?   new data?   decision          what happens
        no       no          nothing           -
        no       yes         retrain_routine   retrain: there is something new to learn
        yes      yes         retrain_urgent    retrain: needed and possible
        yes      no          alert_only        cannot retrain: live traffic has no true
                                               answers, so there is nothing to learn from.
                                               The alert has e-mailed the team; answers
                                               outside the training range stay flagged.

     Drift alone never retrains. Retraining on unchanged data rebuilds the same model.

     One more rule: one build per data version. If a version was already built from the
     current data, the loop does not build another:
        awaiting_approval   that version is a challenger waiting for a person
        already_tried       that version was rejected or rolled back by a person
     Trying again is then a person's decision (--force).
  4. On a retrain decision (or --force): runs the model's RETRAIN_COMMAND, which is
     the training script (exams + champion rule) and then register_champions.py
     (refit on all years + quality gates). If a gate fails, it stops with an error
     and the old champion keeps serving.
  5. Writes one line to reports/monitoring/retraining_log.csv either way, so there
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

--model all decides for every model, one after the other.

Exit code: 0 nothing to do or retrain succeeded, 1 a retrain command failed (gates
or error).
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
              "new_data", "champion_version", "decision",
              "retraining_needed", "action", "commands", "return_code", "note"]
ACTION_NUM = {"no_action": 0, "dry_run": 1, "retrained": 2, "failed": 3}
DECISION_NUM = {"nothing": 0, "alert_only": 1, "retrain_routine": 2, "retrain_urgent": 3, "forced": 4,
                "awaiting_approval": 5, "already_tried": 6}
RETRAIN_DECISIONS = ("forced", "retrain_routine", "retrain_urgent")


def decide(drift, new_data):
    """The decision table. drift and new_data are True, False or None (= not known,
    which is treated as "no": the loop never acts on something it could not confirm)."""
    if new_data:
        return ("retrain_urgent", "inputs drifted and data newer than the champion's exists") if drift else \
               ("retrain_routine", "data newer than the champion's exists")
    if drift:
        return "alert_only", ("inputs drifted, but there is no data newer than the champion's: retraining "
                              "would rebuild the same model. Team alerted; out-of-range answers stay flagged")
    return "nothing", "no drift and no new data"


def commands_for(spec):
    """RETRAIN_COMMAND may be one command (list of words) or several (list of lists).
    'python'/'python3' is replaced by the Python running this script (the venv's)."""
    cmd = spec.RETRAIN_COMMAND
    cmds = [cmd] if cmd and isinstance(cmd[0], str) else list(cmd)
    return [[sys.executable if w in ("python", "python3") else w for w in c] for c in cmds]


def append_log(row, out_dir=OUT_DIR):
    path = Path(out_dir) / "retraining_log.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():                             # a log from before the decision table: add the new columns
        with open(path, newline="", encoding="utf-8") as f:
            old = list(csv.DictReader(f))
            header = list(old[0].keys()) if old else LOG_FIELDS
        if header != LOG_FIELDS:
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
                w.writeheader()
                w.writerows({k: r.get(k, "") for k in LOG_FIELDS} for r in old)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LOG_FIELDS})
    return path


def trigger(key, dry_run=False, force=False, out_dir=OUT_DIR, runner=subprocess.run, data_checker=None):
    spec = model_specs.get(key)
    latest = Path(out_dir) / key / "drift_latest.json"
    drift = json.loads(latest.read_text()) if latest.exists() else None
    if data_checker is None:
        from monitoring import data_check
        data_checker = data_check.new_data
    data = data_checker(key)

    cmds = commands_for(spec)
    row = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
           "model": key, "trigger": "forced" if force else "scheduled",
           "drift_checked_at": (drift or {}).get("checked_at", ""),
           "drift_share": (drift or {}).get("drift_share", ""),
           "drift_detected": (drift or {}).get("drift_detected", ""),
           "new_data": {True: "yes", False: "no"}.get(data.get("new_data"), "unknown"),
           "champion_version": data.get("champion_version") or "",
           "commands": " && ".join(" ".join(Path(w).name if w == sys.executable else w for w in c)
                                   for c in cmds)}

    # what we know about drift: None when there is no check, or it used too few predictions
    notes = []
    if drift is None:
        drifted = None
        notes.append(f"no drift check to read at {latest}")
    elif drift["drift_detected"] and drift.get("window_reliable") is False:
        # a DRIFT verdict from too few predictions can be sampling noise: not acted on
        drifted = None
        notes.append("drift check used too few predictions to trust: " + drift.get("window_note", ""))
    else:
        drifted = bool(drift["drift_detected"])
    if data.get("new_data") is None:
        notes.append("could not tell whether new data exists: " + str(data.get("note", "")))

    decision, reason = ("forced", "retraining was forced by hand") if force else decide(drifted, data.get("new_data"))
    tried = data.get("already_tried")
    if tried and decision in ("retrain_routine", "retrain_urgent"):     # one build per data version
        waiting = tried.get("status") == "pending_approval"
        decision = "awaiting_approval" if waiting else "already_tried"
        reason = (f"data newer than the champion's exists, and version {tried['version']} was already built "
                  f"from it ({tried.get('status')}): "
                  + ("waiting for a person to approve or reject it" if waiting else
                     "not built again automatically; a person can retry with --force"))
    retrain = decision in RETRAIN_DECISIONS
    row.update(decision=decision, retraining_needed=1 if retrain else 0)
    note = "; ".join([reason] + notes)

    if not retrain:
        row.update(action="no_action", note=note)
    elif dry_run:
        row.update(action="dry_run", note=note + "; would retrain, nothing was run")
    else:
        missing = [c[1] for c in cmds if len(c) > 1 and c[1].endswith(".py") and not Path(c[1]).exists()]
        if missing:
            row.update(action="failed", return_code="", note=f"{note}; script(s) not found: {missing}")
        else:
            code = 0
            for c in cmds:
                print("running:", " ".join(c))
                code = runner(c).returncode
                if code != 0:
                    break
            row.update(action="retrained" if code == 0 else "failed", return_code=code,
                       note=note + ("; gates passed: new version registered"
                                    if code == 0 else
                                    "; a step failed (often a quality gate): old champion keeps serving"))
    append_log(row, out_dir)
    return row, None


def publish(row, env):
    """Send the decision to Loki (kind="retrain"), where Grafana Cloud reads it."""
    from monitoring import loki
    if not loki.sending_enabled():
        return "NOT PUBLISHED: set LOKI_URL, LOKI_USER and LOKI_TOKEN (write token) first"
    record = dict(row, action_num=ACTION_NUM.get(row.get("action"), -1),
                  retrained_num=1 if row.get("action") == "retrained" else 0,
                  decision_num=DECISION_NUM.get(row.get("decision"), -1),
                  new_data_num={"yes": 1, "no": 0}.get(row.get("new_data"), -1))
    loki.send_event("retrain", env, row["model"], record)
    if loki.flush(15) and loki.stats["failed_batches"] == 0:
        return f"published to Grafana Cloud (Loki, env={env}, kind=retrain)"
    return "NOT PUBLISHED: Loki did not accept the decision (see the warning above)"


def as_markdown(rows):
    words = {True: "yes", False: "no"}
    lines = ["### Retraining decisions", "",
             "| Model | Drift | New data | Decision | Action | Why |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {words.get(r['drift_detected'], 'not checked')} | {r['new_data']} | "
                     f"**{r['decision'].replace('_', ' ')}** | {r['action'].replace('_', ' ')} | {r['note']} |")
    lines += ["", "Table: drift + new data = retrain urgent; new data only = retrain routine; drift only = "
                  "alert only (nothing new to learn from); neither = nothing. A retrained model is registered "
                  "as a challenger and waits for a person to approve it."]
    return "\n".join(lines) + "\n"


def write_for_github(rows, ci_retrain):
    """On GitHub Actions: show the decisions on the run's page and tell the next step which
    models to retrain (only those the table selected AND the job is allowed to retrain)."""
    import os
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(as_markdown(rows))
    selected = [r["model"] for r in rows
                if r["decision"] in RETRAIN_DECISIONS and r["action"] == "dry_run" and r["model"] in ci_retrain]
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"retrain={','.join(selected)}\n")
    return selected


def main(argv=None):
    p = argparse.ArgumentParser(description="Decide whether to retrain a model, and do it")
    p.add_argument("--model", required=True, choices=model_specs.KEYS + ["all"])
    p.add_argument("--dry-run", action="store_true", help="only say what would happen")
    p.add_argument("--force", action="store_true", help="retrain whatever the table says")
    p.add_argument("--out-dir", default=str(OUT_DIR))
    p.add_argument("--publish", action="store_true",
                   help="also send the decision to Loki for the shared dashboard (needs LOKI_TOKEN)")
    p.add_argument("--env", default="render", help="with --publish: which API the decision is about")
    p.add_argument("--ci-retrain", default="",
                   help="with --dry-run on GitHub: the models the job itself may retrain (e.g. m1,m2,m3). "
                        "Those the table selected are passed to the next step; others are only recorded")
    a = p.parse_args(argv)

    failed, rows = False, []
    for key in (model_specs.KEYS if a.model == "all" else [a.model]):
        try:
            row, _ = trigger(key, a.dry_run, a.force, a.out_dir)
        except ModuleNotFoundError:
            print(f"{key}: skipped (its monitoring file is not written yet)")
            continue
        if a.publish:
            print(publish(row, a.env))
        drift_word = {True: "yes", False: "no"}.get(row["drift_detected"], "not checked")
        print(f"{key}: drift={drift_word}  new data={row['new_data']}  "
              f"-> decision: {row['decision'].upper()}  action: {row['action'].upper()}")
        print(f"  {row['note']}")
        if row["action"] in ("dry_run", "retrained", "failed"):
            print(f"  commands: {row['commands']}")
        failed = failed or row["action"] == "failed"
        rows.append(row)
    print(f"logged in {Path(a.out_dir) / 'retraining_log.csv'}")
    write_for_github(rows, [k.strip() for k in a.ci_retrain.split(",") if k.strip()])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
