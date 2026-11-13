"""
log_exam_curves.py  (put it at src/models/log_exam_curves.py)

Adds "curve" metrics to the child runs of the latest training session of Models
1, 2 and 3, so MLflow can draw interactive line charts that compare the models
across the three exams.

Why: each exam's score was logged under its own name (exam1990_..., exam2000_...),
which MLflow can only show as separate bars. Here the SAME metric is logged once
per exam with step = the last training year, so MLflow draws one line per model.

Nothing is retrained. The numbers are read from the result files that the latest
session wrote (reports/models/*/), and added to that session's existing runs.

Run from the repo root:   python3 src/models/log_exam_curves.py
Safe to run again: it writes the same values at the same steps.
"""
import sys
from pathlib import Path

import mlflow
import pandas as pd
from dotenv import load_dotenv

# experiment name, session run-name prefix, results file, and how its columns map to curves
MODELS = {
    "m1": dict(experiment="m1_drivers_to_emissions", prefix="m1_session_",
               file="reports/models/m1/comparison.csv", step="exam",
               curves={"exam_skill_pct": ("skill_vs_stays_same_pct", 1.0),
                       "exam_rmse": ("rmse", 1.0)}),
    "m2": dict(experiment="m2_emissions_to_co2", prefix="m2_session_",
               file="reports/models/m2/comparison_long.csv", step="train_end",
               curves={"exam_skill_pct": ("skill", 100.0),      # stored as a fraction
                       "exam_rmse": ("rmse", 1.0),
                       "exam_mae": ("mae", 1.0)}),
    "m3": dict(experiment="m3_india_temperature", prefix="m3_session_",
               file="reports/models/m3/comparison.csv", step="exam",
               curves={"exam_skill_pct": ("skill_vs_zero_pct", 1.0),
                       "exam_rmse": ("rmse", 1.0),
                       "exam_mae": ("mae", 1.0),
                       "exam_india_yearly_mae": ("india_yearly_mae", 1.0)}),
}


def latest_session(client, experiment_id, prefix):
    runs = client.search_runs([experiment_id],
                              filter_string=f"tags.mlflow.runName LIKE '{prefix}%'",
                              order_by=["attributes.start_time DESC"], max_results=1)
    return runs[0] if runs else None


def child_runs(client, experiment_id, parent_id):
    runs = client.search_runs([experiment_id],
                              filter_string=f"tags.mlflow.parentRunId = '{parent_id}'",
                              max_results=200)
    return {r.data.tags.get("mlflow.runName"): r.info.run_id for r in runs}


def main():
    load_dotenv(dotenv_path=Path(".env"))
    client = mlflow.MlflowClient()
    which = sys.argv[1:] or list(MODELS)
    for key in which:
        cfg = MODELS[key]
        path = Path(cfg["file"])
        if not path.exists():
            print(f"{key}: {path} not found, skipped")
            continue
        exp = client.get_experiment_by_name(cfg["experiment"])
        if exp is None:
            print(f"{key}: experiment {cfg['experiment']} not found, skipped")
            continue
        session = latest_session(client, exp.experiment_id, cfg["prefix"])
        if session is None:
            print(f"{key}: no session run found, skipped")
            continue
        children = child_runs(client, exp.experiment_id, session.info.run_id)
        results = pd.read_csv(path)
        name = session.data.tags.get("mlflow.runName")
        print(f"\n{key}: session {name}, {len(children)} child runs")

        logged = 0
        for model, rows in results.groupby("model"):
            run_id = children.get(model)
            if run_id is None:
                print(f"  {model}: no child run in this session, skipped")
                continue
            for _, row in rows.iterrows():
                step = int(row[cfg["step"]])
                for curve, (column, scale) in cfg["curves"].items():
                    if column in row and pd.notna(row[column]):
                        client.log_metric(run_id, curve, float(row[column]) * scale, step=step)
                        logged += 1
            print(f"  {model}: curves logged at steps {sorted(int(s) for s in rows[cfg['step']].unique())}")
        client.set_tag(session.info.run_id, "exam_curves", "logged")
        print(f"  {logged} metric points added")
    print("\nDone. In MLflow: open the experiment, expand the session, tick the child runs, "
          "click Compare, and chart 'exam_skill_pct' with Step on the x-axis.")


if __name__ == "__main__":
    main()
