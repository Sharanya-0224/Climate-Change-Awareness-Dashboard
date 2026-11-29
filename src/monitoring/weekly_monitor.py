"""
monitoring/weekly_monitor.py

The scheduled drift check: runs the drift check for every model against the
DEPLOYED API's recent predictions, without anybody starting it.

    python src/monitoring/weekly_monitor.py --publish            # what the weekly job runs
    python src/monitoring/weekly_monitor.py --models m3 --hours 24

GitHub Actions runs this once a week (.github/workflows/monitor.yml) and it can be
started by hand from the Actions tab. It is step 1 of the retraining loop:

    1. drift check (this file)  ->  2. is there new data?  ->  3. decide  ->  4. retrain ...

For each model it does exactly what drift_check.py --source loki does: read the last
1,000 predictions the API on Render sent to Loki, compare them with the training
data (Evidently), apply our 30% rule. With --publish the result goes to Loki, so the
Grafana dashboard shows it and the "Model drift" alert e-mails the team.

Each model ends in one of four results:
    no_drift      checked, fewer than 30% of the watched inputs drifted
    drift         checked, 30% or more drifted (the alert fires)
    not_checked   too few predictions in the period to judge (normal in a quiet week)
    error         something is broken: data file missing, Loki refused the token, ...

Only "error" makes the job fail (red). Drift is a finding, not a failure of the job:
the job did its work, and people hear about drift through the dashboard and e-mail.

Writes <out-dir>/weekly_summary.json (the next steps of the loop read it) and, on
GitHub, a table on the run's summary page.
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from monitoring import drift_check                    # noqa: E402
from monitoring import models as model_specs          # noqa: E402
from monitoring.logging_setup import setup_logging    # noqa: E402

DEFAULT_HOURS = 168          # one week: the job runs weekly (Loki keeps records 14 days)
OUT_DIR = Path("reports/monitoring")


def check_one(key, hours, env, out_dir, publish):
    """One model -> one row of the summary. Never raises."""
    row = {"model": key, "result": "error", "drift_share": None, "drifted_columns": None,
           "monitored_columns": None, "rows_checked": None, "published": False, "note": ""}
    try:                                          # is everything the check needs in place?
        model_specs.get(key).load_reference()
    except (SystemExit, Exception) as e:          # SystemExit: "file not found, run dvc pull"
        row["note"] = f"training data for the comparison is not available: {e}"
        return row
    try:
        r = drift_check.check(key, source="loki", env=env, hours=hours, out_dir=out_dir)
    except SystemExit as e:                       # the check's own "cannot judge": too few predictions
        row.update(result="not_checked", note=str(e))
        return row
    except Exception as e:
        row["note"] = f"{e.__class__.__name__}: {e}"
        return row
    row.update(result="drift" if r["drift_detected"] else "no_drift",
               drift_share=r["drift_share"], drifted_columns=r["drifted_columns"],
               monitored_columns=len(r["monitored_columns"]), rows_checked=r["rows_current"],
               checked_at=r["checked_at"], report_html=r["report_html"],
               note=", ".join(c for c, v in r["columns"].items() if v.get("drifted")))
    if publish:
        message = drift_check.publish(r, env)
        row["published"] = message.startswith("published")
        if not row["published"]:
            row.update(result="error", note=message)
    return row


def loki_problem(env):
    """None if Loki answers with our read token, else what went wrong (checked once,
    so a wrong token is reported once and not as four separate failures)."""
    from monitoring import loki
    try:
        loki.fetch(kind="prediction", env=env, hours=1, limit=1)
    except SystemExit as e:
        return str(e)
    except Exception as e:
        return f"{e.__class__.__name__}: {e}"
    return None


def run(keys, hours=DEFAULT_HOURS, env="render", out_dir=OUT_DIR, publish=False):
    problem = loki_problem(env)
    if problem:
        rows = [{"model": k, "result": "error", "drift_share": None, "drifted_columns": None,
                 "monitored_columns": None, "rows_checked": None, "published": False,
                 "note": problem} for k in keys]
    else:
        rows = [check_one(k, hours, env, out_dir, publish) for k in keys]
    summary = {"ran_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
               "env": env, "hours": hours, "published": publish, "results": rows}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "weekly_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


WORDS = {"no_drift": "no drift", "drift": "DRIFT", "not_checked": "not checked", "error": "ERROR"}


def as_markdown(summary):
    lines = [f"### Drift check of the deployed API ({summary['env']}), last {summary['hours']:g} hours", "",
             "| Model | Result | Inputs drifted | Predictions checked | Note |", "|---|---|---|---|---|"]
    for r in summary["results"]:
        drifted = "" if r["drift_share"] is None else \
            f"{r['drifted_columns']} of {r['monitored_columns']} ({r['drift_share']:.0%})"
        lines.append(f"| {r['model']} | {WORDS[r['result']]} | {drifted} | "
                     f"{'' if r['rows_checked'] is None else r['rows_checked']} | {r['note']} |")
    lines += ["", "Rule: DRIFT when at least 30% of a model's watched inputs drifted. "
                  "'not checked' means too few predictions arrived to judge, which is not an error."]
    if summary["published"]:
        lines.append("Results were sent to Grafana Cloud: the dashboard shows them and DRIFT e-mails the team.")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description="Scheduled drift check of the deployed API, all models")
    p.add_argument("--models", default="all", help="all, or a comma list such as m1,m3")
    p.add_argument("--hours", type=float, default=DEFAULT_HOURS, help="how far back to look (default one week)")
    p.add_argument("--env", default="render")
    p.add_argument("--out-dir", default=str(OUT_DIR))
    p.add_argument("--publish", action="store_true", help="send the results to Loki (dashboard + alert)")
    a = p.parse_args(argv)
    setup_logging()

    keys = model_specs.KEYS if a.models.strip() == "all" else [k.strip() for k in a.models.split(",") if k.strip()]
    unknown = [k for k in keys if k not in model_specs.KEYS]
    if unknown:
        print(f"unknown model(s) {unknown}; use all or any of {model_specs.KEYS}")
        return 2
    summary = run(keys, a.hours, a.env, a.out_dir, a.publish)
    text = as_markdown(summary)
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):          # GitHub shows this file on the run's page
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text)
    return 1 if any(r["result"] == "error" for r in summary["results"]) else 0


if __name__ == "__main__":
    sys.exit(main())
