"""
monitoring/grafana/make_dashboards.py

Builds both Grafana dashboards from one description, so they always match:

    python3 monitoring/grafana/make_dashboards.py

  laptop : monitoring/grafana/dashboards/climate_mlops.json      (loaded by docker compose)
  cloud  : monitoring/grafana/cloud/climate_mlops_cloud.json     (import it in Grafana Cloud)

Layout: five sections, each under a heading that says what it answers.
  1. At a glance: six single-number tiles (loaded, traffic, errors, speed, memory, drift)
  2. Which models are live and how busy: the models table, traffic, results, answer time
  3. What the models are predicting: one graph per model (average of its last 100 answers)
  4. Has the input data drifted: share, verdict, last check, history, score per input
  5. Unusual requests; on the cloud also traffic by scenario and the live record feed
Titles are kept short enough to be read in full (checked when the files are built).

Where the numbers come from:
  both   Prometheus: the API's /metrics (requests, timing, versions, averages, memory)
  laptop drift numbers also from /metrics (the API reads the drift result files)
  cloud  drift numbers and prediction records from Loki (sent by the API and by
         `drift_check.py --publish`), because Render keeps no files
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROM = {"type": "prometheus", "uid": "${datasource}"}
LOKI = {"type": "loki", "uid": "${logs}"}
MODEL_COLORS = {"m1": "green", "m2": "yellow", "m3": "blue", "rain": "orange"}
DRIFT_LIMIT = 0.30
RENDER_MEMORY = 512 * 1024 * 1024
LOOKBACK = "7d"                     # cloud: "latest drift check" means within the last 7 days
GREEN_RED = lambda at: [{"color": "green", "value": None}, {"color": "red", "value": at}]   # noqa: E731


class Board:
    def __init__(self):
        self.panels, self._id = [], 0

    def add(self, kind, title, x, y, w, h, targets=(), description="", **extra):
        self._id += 1
        p = {"id": self._id, "type": kind, "title": title, "description": description,
             "gridPos": {"x": x, "y": y, "w": w, "h": h}, "targets": list(targets),
             "fieldConfig": {"defaults": {}, "overrides": []}, "options": {}}
        if targets:
            p["datasource"] = targets[0]["datasource"]
        p.update(extra)
        self.panels.append(p)
        return p


def prom(expr, legend="", instant=False, table=False, ref="A"):
    t = {"refId": ref, "datasource": PROM, "expr": expr, "legendFormat": legend}
    if instant:
        t["instant"], t["range"] = True, False
    if table:
        t["format"] = "table"
    return t


def loki(expr, legend="", ref="A"):
    """Always a range query: an instant Loki query comes back as one table whose value
    column is called "Value #A", so the model names are lost. A range query gives one
    named series per model; the panel then shows its last value."""
    return {"refId": ref, "datasource": LOKI, "expr": expr, "legendFormat": legend,
            "queryType": "range", "step": "1m"}


def model_colors():
    return [{"matcher": {"id": "byName", "options": m},
             "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": c}}]}
            for m, c in MODEL_COLORS.items()]


def tile(b, title, x, target, unit="short", steps=None, description="", decimals=None, mappings=None,
         name=None, w=3, y=0, h=3, color_mode="background", text_mode="value"):
    p = b.add("stat", title, x, y, w, h, [target], description)
    d = p["fieldConfig"]["defaults"]
    d.update(unit=unit, thresholds={"mode": "absolute",
                                    "steps": steps or [{"color": "blue", "value": None}]},
             mappings=mappings or [])
    if decimals is not None:
        d["decimals"] = decimals
    if name:
        d["displayName"] = name
    p["options"] = {"colorMode": color_mode, "graphMode": "none", "textMode": text_mode,
                    "justifyMode": "center",
                    "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False}}
    return p


def graph(b, title, x, y, w, h, targets, unit="short", description="", limit=None, by_model=True,
          points=False, stacked=False, bars=False, decimals=None):
    p = b.add("timeseries", title, x, y, w, h, targets, description)
    custom = {"lineWidth": 2, "fillOpacity": 12, "showPoints": "always" if points else "never",
              "spanNulls": True, "pointSize": 7}
    if bars:
        custom.update(drawStyle="bars", fillOpacity=70, lineWidth=0)
    if stacked:
        custom["stacking"] = {"mode": "normal", "group": "A"}
    d = p["fieldConfig"]["defaults"]
    d.update(unit=unit, custom=custom)
    if unit in ("reqpm", "percentunit", "bytes"):
        d["min"] = 0
    if decimals is not None:
        d["decimals"] = decimals
    if limit is not None:
        d["thresholds"] = {"mode": "absolute", "steps": GREEN_RED(limit)}
        custom["thresholdsStyle"] = {"mode": "line+area"}
    if by_model:
        p["fieldConfig"]["overrides"] = model_colors()
    p["options"] = {"legend": {"displayMode": "list", "placement": "bottom", "showLegend": True},
                    "tooltip": {"mode": "multi", "sort": "desc"}}
    return p


def bars(b, title, x, y, w, h, target, unit="short", steps=None, description="", vmin=0, vmax=None,
         name=None, by_model=False, decimals=None):
    p = b.add("bargauge", title, x, y, w, h, [target], description)
    d = p["fieldConfig"]["defaults"]
    d.update(unit=unit, min=vmin, thresholds={"mode": "absolute",
                                              "steps": steps or [{"color": "blue", "value": None}]})
    if vmax is not None:
        d["max"] = vmax
    if decimals is not None:
        d["decimals"] = decimals
    if name:
        d["displayName"] = name
    if by_model:
        p["fieldConfig"]["overrides"] = model_colors()
    p["options"] = {"orientation": "horizontal", "displayMode": "gradient", "showUnfilled": True,
                    "valueMode": "color", "minVizHeight": 14, "maxVizHeight": 40,
                    "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False}}
    return p


def row(b, title, y):
    """A section heading across the page."""
    p = b.add("row", title, 0, y, 24, 1)
    p["collapsed"], p["panels"] = False, []
    del p["fieldConfig"], p["options"], p["targets"]
    return p


def build(cloud):
    b = Board()
    window = "[$window]"
    drift_stream = '{app="climate-api", kind="drift", env="render"}'
    column_stream = '{app="climate-api", kind="drift_column", env="render"}'

    def latest(field):          # cloud: a field of each model's newest drift result
        return (f'last_over_time({drift_stream} | json {field}="{field}" | unwrap {field} '
                f'[{LOOKBACK}]) by (model)')

    def drift(field, prom_expr, legend="{{model}}"):
        """The same drift number from Loki (cloud) or from /metrics (laptop)."""
        return loki(latest(field), legend) if cloud else prom(prom_expr, legend)

    # ============================================================ 1. at a glance
    row(b, "1 · At a glance: is the service healthy?", 0)
    tile(b, "Models loaded", 0, prom("count(model_info)"), w=4, y=1, h=4,
         description="How many models the API has loaded. 4 means all of them.",
         steps=[{"color": "red", "value": None}, {"color": "green", "value": 4}])
    tile(b, "Requests (1h)", 4,
         prom('sum(increase(api_requests_total{model!="none"}[1h])) or vector(0)'), w=4, y=1, h=4,
         decimals=0, description="Prediction requests to all models in the last hour.")
    tile(b, "Errors (1h)", 8,
         prom('(sum(increase(api_requests_total{status=~"4..|5.."}[1h])) or vector(0)) '
              '/ clamp_min(sum(increase(api_requests_total[1h])), 1)'), w=4, y=1, h=4,
         unit="percentunit", decimals=1,
         steps=[{"color": "green", "value": None}, {"color": "orange", "value": 0.02},
                {"color": "red", "value": 0.10}],
         description="Share of requests in the last hour answered with an error (4xx or 5xx).")
    tile(b, "Answer time", 12,
         prom(f"histogram_quantile(0.95, sum by (le) (rate(api_request_latency_seconds_bucket{window})))"),
         w=4, y=1, h=4, unit="s", decimals=0,
         steps=[{"color": "green", "value": None}, {"color": "orange", "value": 0.25},
                {"color": "red", "value": 1}],
         description="95% of answers were faster than this (estimated from time buckets).")
    tile(b, "Memory used", 16, prom("max(process_resident_memory_bytes)"), w=4, y=1, h=4, unit="bytes",
         decimals=0, steps=[{"color": "green", "value": None}, {"color": "orange", "value": 0.8 * RENDER_MEMORY},
                            {"color": "red", "value": 0.93 * RENDER_MEMORY}],
         description="Memory the API uses. Render's free plan allows 512 MB; orange from 80% of that.")
    drifting = (loki(f"sum({latest('drift_detected_num')})", "models") if cloud
                else prom("sum(drift_detected) or vector(0)"))
    tile(b, "Drifted models", 20, drifting, w=4, y=1, h=4, decimals=0, steps=GREEN_RED(1),
         description="How many models' latest drift check said DRIFT. 0 is good.")

    # ============================================================ 2. models and traffic
    row(b, "2 · Which models are live, and how busy are they?", 5)
    p = b.add("table", "Models being served", 0, 6, 10, 8, [
        prom("max by (model, version) (model_info)", instant=True, table=True, ref="A"),
        prom('sum by (model) (increase(api_requests_total{model!="none"}[1h]))', instant=True, table=True, ref="B"),
        prom("max by (model) (model_prediction_mean)", instant=True, table=True, ref="C"),
        prom("sum by (model) (increase(model_out_of_range_total[1h]))", instant=True, table=True, ref="D")],
        "One row per model. Version = the registered version the API is answering with (it changes "
        "when a new champion is deployed or rolled back). Flagged = answers outside the trained or "
        "tested range.")
    p["transformations"] = [
        {"id": "merge", "options": {}},
        {"id": "organize", "options": {
            "excludeByName": {"Time": True, "Value #A": True},
            "indexByName": {"model": 0, "version": 1, "Value #B": 2, "Value #C": 3, "Value #D": 4},
            "renameByName": {"model": "Model", "version": "Version", "Value #B": "Requests (1h)",
                             "Value #C": "Average prediction", "Value #D": "Flagged (1h)"}}}]
    p["fieldConfig"]["defaults"] = {"custom": {"align": "left"}, "decimals": 0, "noValue": "0"}
    p["fieldConfig"]["overrides"] = [
        {"matcher": {"id": "byName", "options": "Average prediction"},
         "properties": [{"id": "decimals", "value": 2}, {"id": "noValue", "value": "no requests yet"}]},
        {"matcher": {"id": "byName", "options": "Flagged (1h)"},
         "properties": [{"id": "custom.cellOptions", "value": {"type": "color-text"}},
                        {"id": "thresholds", "value": {"mode": "absolute", "steps": [
                            {"color": "text", "value": None}, {"color": "orange", "value": 1}]}}]},
        {"matcher": {"id": "byName", "options": "Version"},
         "properties": [{"id": "custom.cellOptions", "value": {"type": "color-text"}},
                        {"id": "color", "value": {"mode": "fixed", "fixedColor": "blue"}}]}]
    p["options"] = {"showHeader": True, "cellHeight": "md"}
    graph(b, "Requests per minute, by model", 10, 6, 14, 8,
          [prom(f'sum by (model) (rate(api_requests_total{{model!="none"}}{window})) * 60', "{{model}}")],
          unit="reqpm", description="How many prediction requests each model receives.")

    p = graph(b, "Answers per minute, by result", 0, 14, 12, 8,
              [prom(f"sum by (status) (rate(api_requests_total{window})) * 60", "{{status}}")],
              unit="reqpm", by_model=False, stacked=True,
              description="Green (200) = answered. Orange (4xx) = the request was refused, for example "
                          "422 for invalid inputs. Red (5xx) = the API failed.")
    p["fieldConfig"]["overrides"] = [
        {"matcher": {"id": "byRegexp", "options": pattern},
         "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": color}}]}
        for pattern, color in [("/^2/", "green"), ("/^3/", "blue"), ("/^4/", "orange"), ("/^5/", "red")]]
    graph(b, "Answer time (95% of answers are faster)", 12, 14, 12, 8,
          [prom(f'histogram_quantile(0.95, sum by (le, model) '
                f'(rate(api_request_latency_seconds_bucket{{model!="none"}}{window})))', "{{model}}")],
          unit="s", description="Estimated from time buckets, per model.")

    # ============================================================ 3. predictions
    row(b, "3 · What are the models predicting? (average of each model's last 100 answers)", 22)
    for i, (key, label) in enumerate([("m1", "Model 1 · country emissions (Mt CO2)"),
                                      ("m2", "Model 2 · yearly CO2 growth (ppm per year)"),
                                      ("m3", "Model 3 · India temperature anomaly (°C)"),
                                      ("rain", "Rain model · predicted value (as logged)")]):
        graph(b, label, 12 * (i % 2), 23 + 6 * (i // 2), 12, 6,
              [prom(f'model_prediction_mean{{model="{key}"}}', key)], decimals=2,
              description="A sudden jump means the model is being asked something different "
                          "(prediction drift). The true answers arrive much later, so this is the "
                          "live stand-in. Empty until the model gets its first request.")

    # ============================================================ 4. drift
    row(b, "4 · Has the input data drifted away from the training data?", 35)
    tile(b, "Share of inputs that drifted", 0, drift("drift_share", "drift_share"),
         unit="percentunit", steps=GREEN_RED(DRIFT_LIMIT), w=8, y=36, h=5, text_mode="value_and_name",
         description="Per model, from its latest drift check: the share of watched input columns that "
                     "drifted. Red at 30% or more (our threshold).")
    tile(b, "Verdict of the latest check", 8, drift("drift_detected_num", "drift_detected"),
         unit="none", steps=GREEN_RED(1), w=8, y=36, h=5, text_mode="value_and_name",
         mappings=[{"type": "value", "options": {"0": {"text": "no drift", "color": "green"},
                                                 "1": {"text": "DRIFT", "color": "red"}}}],
         description="DRIFT = at least 30% of the model's watched inputs drifted.")
    when = (loki(latest("checked_at_unix") + " * 1000", "{{model}}") if cloud
            else prom("last_drift_check_timestamp * 1000", "{{model}}"))
    tile(b, "When was it last checked?", 16, when, unit="dateTimeFromNow", w=8, y=36, h=5,
         text_mode="value_and_name", color_mode="value",
         description="Drift checks are run with drift_check.py; this is the newest one per model.")

    p = graph(b, "Drift share over time (red zone = drift)", 0, 41, 12, 9,
              [drift("drift_share", "drift_share")], unit="percentunit", limit=DRIFT_LIMIT,
              description="The result of each drift check, held until the next one. Above the red "
                          "line (30%) the model counts as drifted.")
    p["fieldConfig"]["defaults"]["custom"]["lineInterpolation"] = "stepAfter"
    p["fieldConfig"]["defaults"]["max"] = 1
    columns = (loki(f'last_over_time({column_stream} | json column="column", score="score" '
                    f'| unwrap score [{LOOKBACK}]) by (model, column)', "{{model}} · {{column}}") if cloud
               else prom("drift_column_score", "{{model}} · {{column}}"))
    p = bars(b, "Which inputs drifted? (score per input)", 12, 41, 12, 9, columns, decimals=2,
             steps=[{"color": "green", "value": None}, {"color": "red", "value": 0.1}],
             description="How far each input has moved from the training data in the latest check "
                         "(Evidently's score; bigger = more different). Red from 0.1, Evidently's limit "
                         "for the Wasserstein distance used on these columns.")
    p["options"].update(displayMode="basic", valueMode="text")

    # ============================================================ 5. records
    y = 50
    row(b, "5 · Unusual requests" + (" and the prediction records" if cloud else ""), y)
    graph(b, "Flagged what-if answers per minute", 0, y + 1, 12 if cloud else 24, 7,
          [prom(f"sum by (model, flag) (rate(model_out_of_range_total{window})) * 60", "{{model}} · {{flag}}")],
          unit="reqpm", by_model=False,
          description="For example Model 3 asked about CO2 above the highest training year (2024). "
                      "The API still answers, but marks the answer as a what-if.")
    y += 8
    if cloud:
        graph(b, "Predictions per minute, by scenario", 12, y - 7, 12, 7,
              [loki('sum by (scenario) (count_over_time({app="climate-api", kind="prediction", '
                    'env="render"} | json scenario="scenario" [1m]))', "{{scenario}}")],
              by_model=False, bars=True, stacked=True,
              description="Counted from the prediction records. 'normal' and 'drift' are the labels "
                          "simulate.py sends; traffic without a label has no scenario.")
        p = b.add("logs", "Latest prediction records sent by the deployed API", 0, y, 24, 9,
                  [loki('{app="climate-api", kind="prediction", env="render"}')],
                  "Each line is one prediction: inputs, answer, model version. No personal data.")
        p["options"] = {"showTime": True, "wrapLogMessage": False, "prettifyLogMessage": False,
                        "enableLogDetails": True, "sortOrder": "Descending", "dedupStrategy": "none"}
        y += 9

    p = b.add("text", "How this page fits the MLOps pipeline", 0, y, 24, 5)
    where = ("**This is production.** Traffic numbers come from the deployed API's `/metrics`, read by "
             "Grafana Cloud once a minute. The API sends every prediction record to Loki; "
             "`drift_check.py --source loki --publish` compares them with the training data and sends "
             "the result back here."
             if cloud else
             "**This is the laptop stack.** Traffic numbers come from the local API's `/metrics`, read "
             "by Prometheus every 15 s. Drift numbers come from `drift_check.py`, whose result files "
             "the API reads.")
    p["options"] = {"mode": "markdown", "content":
                    "**Pipeline:** data (DVC) → training + walk-forward exams (MLflow) → quality gates → "
                    "Model Registry (alias `champion`) → CI tests → Docker image → deploy → "
                    "**monitoring (this page)** → drift check (Evidently) → retraining trigger → gates "
                    f"again.\n\n{where} Drift is declared when at least **30%** of a model's watched "
                    "input columns drift (our threshold)."}

    # a title must fit its panel: about 3.5 characters per grid column on a laptop screen
    for q in b.panels:
        room = int(q["gridPos"]["w"] * 3.5)
        assert q["type"] == "row" or len(q["title"]) <= room, (q["title"], len(q["title"]), room)

    variables = [{"name": "datasource", "label": "Data source", "type": "datasource", "query": "prometheus",
                  "regex": "/-prom$/" if cloud else "", "current": {}, "hide": 0, "includeAll": False,
                  "multi": False, "refresh": 1, "options": []}]
    if cloud:
        variables.append({"name": "logs", "label": "Logs source", "type": "datasource", "query": "loki",
                          "regex": "/-logs$/", "current": {}, "hide": 0, "includeAll": False,
                          "multi": False, "refresh": 1, "options": []})
    default = "5m" if cloud else "1m"
    variables.append({
        "name": "window", "label": "Rate window", "type": "custom", "query": "5m,2m,1m",
        "current": {"selected": True, "text": default, "value": default},
        "options": [{"selected": w == default, "text": w, "value": w} for w in ("5m", "2m", "1m")],
        "hide": 0, "includeAll": False, "multi": False,
        "description": "How far back each rate looks. It must cover at least two readings: Grafana "
                       "Cloud reads once a minute (use 5m); the laptop stack every 15 s (1m works)."})
    return {"uid": "climate-mlops-prod" if cloud else "climate-mlops",
            "title": "Climate MLOps (production)" if cloud else "Climate MLOps",
            "tags": ["climate", "mlops"] + (["production"] if cloud else []),
            "timezone": "browser", "schemaVersion": 39, "version": 7, "editable": False,
            "graphTooltip": 1, "refresh": "30s" if cloud else "10s",
            "time": {"from": "now-1h" if cloud else "now-30m", "to": "now"},
            "panels": b.panels, "templating": {"list": variables}, "annotations": {"list": []}}


def main():
    for cloud, path in [(False, HERE / "dashboards" / "climate_mlops.json"),
                        (True, HERE / "cloud" / "climate_mlops_cloud.json")]:
        path.parent.mkdir(parents=True, exist_ok=True)
        dash = build(cloud)
        path.write_text(json.dumps(dash, indent=2))
        print(f"wrote {path.relative_to(HERE.parents[1])} ({len(dash['panels'])} panels)")


if __name__ == "__main__":
    main()
