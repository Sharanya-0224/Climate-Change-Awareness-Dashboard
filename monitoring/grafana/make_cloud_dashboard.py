"""
monitoring/grafana/make_cloud_dashboard.py

Builds the Grafana Cloud version of the dashboard from the laptop version, so the
two never drift apart:

    python3 monitoring/grafana/make_cloud_dashboard.py

  laptop : monitoring/grafana/dashboards/climate_mlops.json      (loaded by docker compose)
  cloud  : monitoring/grafana/cloud/climate_mlops_cloud.json     (import it in Grafana Cloud)

Everything is the same except the drift panels. On the laptop the drift numbers come
from the API's /metrics, which reads the drift result files. The API on Render has no
such files, so in Grafana Cloud the drift panels read the results that
`drift_check.py --publish` sent to Loki (kind="drift", env="render").
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "dashboards" / "climate_mlops.json"
TARGET = HERE / "cloud" / "climate_mlops_cloud.json"

LOKI = {"type": "loki", "uid": "${logs}"}
STREAM = '{app="climate-api", kind="drift", env="render"}'
LOOKBACK = "7d"       # stat panels show the latest check from the last 7 days


def latest(field):
    """The value of `field` in each model's most recent drift result."""
    return (f'last_over_time({STREAM} | json {field}="{field}" | unwrap {field} [{LOOKBACK}]) '
            f'by (model)')


def loki_target(expr, instant):
    return {"refId": "A", "datasource": LOKI, "expr": expr, "legendFormat": "{{model}}",
            "queryType": "instant" if instant else "range"}


def main():
    d = json.loads(SOURCE.read_text())
    d["uid"], d["title"] = "climate-mlops-prod", "Climate MLOps (production)"
    d["tags"] = ["climate", "mlops", "production"]

    for v in d["templating"]["list"]:
        if v["name"] == "datasource":
            v["regex"] = "/-prom$/"                  # the stack's own Prometheus, not usage/billing ones
    d["templating"]["list"].insert(1, {
        "name": "logs", "label": "Logs source", "type": "datasource", "query": "loki",
        "regex": "/-logs$/", "current": {}, "hide": 0, "includeAll": False, "multi": False,
        "refresh": 1, "options": []})

    for p in d["panels"]:
        title = p.get("title", "")
        if p["type"] == "text":
            p["options"]["content"] = (
                "**Pipeline:** data (DVC) → training + walk-forward exams (MLflow) → quality gates → "
                "Model Registry (alias `champion`) → CI tests → Docker image → deploy on Render → "
                "**monitoring (this page)** → drift check (Evidently) → retraining trigger → gates again.\n\n"
                "**This is production.** Traffic numbers come from the deployed API's `/metrics`, read by "
                "Grafana Cloud once a minute. Prediction records are sent by the API to Loki; "
                "`drift_check.py --source loki --publish` compares them with the training data and sends "
                "the result back here. Drift is declared when at least **30%** of a model's watched input "
                "columns drift (our threshold).")
        elif title.startswith("Drift share (share of watched"):
            p["datasource"], p["targets"] = LOKI, [loki_target(latest("drift_share"), True)]
            p["description"] = "Latest published drift check per model (last 7 days). Red at 30% or more."
        elif title == "Drift detected?":
            p["datasource"], p["targets"] = LOKI, [loki_target(latest("drift_detected_num"), True)]
        elif title == "Drift share over time":
            expr = (f'last_over_time({STREAM} | json drift_share="drift_share" | unwrap drift_share '
                    f'[$__interval]) by (model)')
            p["datasource"], p["targets"] = LOKI, [loki_target(expr, False)]
            p["fieldConfig"]["defaults"]["custom"].update(showPoints="always", spanNulls=True, pointSize=8)
            p["description"] = "One point per published drift check. The red area starts at the 30% threshold."
        elif title == "Time since last drift check":
            p["title"] = "Last drift check"
            p["datasource"] = LOKI
            p["targets"] = [loki_target(latest("checked_at_unix") + " * 1000", True)]
            p["fieldConfig"]["defaults"]["unit"] = "dateTimeFromNow"
            p["fieldConfig"]["defaults"]["thresholds"] = {"mode": "absolute",
                                                          "steps": [{"color": "blue", "value": None}]}

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(json.dumps(d, indent=2))
    print(f"wrote {TARGET}")


if __name__ == "__main__":
    main()
