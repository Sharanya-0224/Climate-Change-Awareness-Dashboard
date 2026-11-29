"""
monitoring/grafana/make_dashboards.py

Builds both Grafana dashboards from one description, so they always match:

    python3 monitoring/grafana/make_dashboards.py

  laptop : monitoring/grafana/dashboards/climate_mlops.json      (loaded by docker compose)
  cloud  : monitoring/grafana/cloud/climate_mlops_cloud.json     (import it in Grafana Cloud)

Layout: six sections, each under a heading that says what it answers.
  1. At a glance: eight single-number tiles (up, loaded, traffic, errors, speed, memory,
     drifted models, models to retrain)
  2. The models in production: one table with version, model type, training years, quality
     gates and exam skill from the registry, plus live traffic; then traffic graphs
  3. What the models are predicting: one graph per model (average of its last 100 answers)
  4. Has the input data drifted: share, verdict, predictions checked, last check, history,
     score per input
  5. Retraining: is it needed, what the trigger did last, new versions it produced
  6. Cloud only: predictions by scenario and the live record feed
  7. Cloud only: the alert rules and whether each is firing
A model filter and links to the registry, CI and the API sit at the top; vertical marks on
the graphs show API restarts (deploys) and drift checks.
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


def tile(b, title, x, target, unit="none", steps=None, description="", decimals=None, mappings=None,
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
          points=False, stacked=False, bars=False, decimals=None, join_gaps=False):
    p = b.add("timeseries", title, x, y, w, h, targets, description)
    custom = {"lineWidth": 2, "fillOpacity": 12, "showPoints": "always" if points else "never",
              "spanNulls": join_gaps, "pointSize": 7}     # a gap (API restart) stays a gap
    if bars:
        custom.update(drawStyle="bars", fillOpacity=70, lineWidth=0)
    if stacked:
        custom["stacking"] = {"mode": "normal", "group": "A"}
    d = p["fieldConfig"]["defaults"]
    d.update(unit=unit, custom=custom)
    if unit in ("reqpm", "percentunit", "bytes") or bars:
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


REPO = "https://github.com/Sharanya-0224/Climate-Change-Awareness-Dashboard"
LINKS = [("API docs (live)", "https://climate-awareness-api.onrender.com/docs"),
         ("CI/CD runs", REPO + "/actions"),
         ("MLflow registry", "https://dagshub.com/Sharanya-0224/Climate-Change-Awareness-Dashboard.mlflow/#/models"),
         ("Docker images", "https://hub.docker.com/r/sara23chhabra/climate-api/tags"),
         ("Code", REPO + "/tree/india-climate")]
M = 'model=~"$model"'           # the model filter at the top of the page


def build(cloud):
    b = Board()
    window = "[$window]"
    drift_stream = '{app="climate-api", kind="drift", env="render", ' + M + "}"
    column_stream = '{app="climate-api", kind="drift_column", env="render", ' + M + "}"
    retrain_stream = '{app="climate-api", kind="retrain", env="render", ' + M + "}"

    def latest(field, stream=drift_stream):     # cloud: a field of each model's newest record
        return (f'last_over_time({stream} | json {field}="{field}" | unwrap {field} '
                f'[{LOOKBACK}]) by (model)')

    def drift(field, metric, legend="{{model}}"):
        """The same drift number from Loki (cloud) or from /metrics (laptop)."""
        return loki(latest(field), legend) if cloud else prom(f"{metric}{{{M}}}", legend)

    def retrain(field, metric):
        return (loki(latest(field, retrain_stream), "{{model}}") if cloud
                else prom(f"{metric}{{{M}}}", "{{model}}"))

    yes_no = [{"type": "value", "options": {"0": {"text": "no", "color": "green"},
                                            "1": {"text": "YES", "color": "red"}}}]

    # ============================================================ 1. at a glance
    row(b, "1 · At a glance: is everything healthy?", 0)
    tile(b, "API status", 0, prom("clamp_max(count(model_info) or vector(0), 1)"), w=6, y=1, h=4,
         steps=[{"color": "red", "value": None}, {"color": "green", "value": 1}],
         mappings=[{"type": "value", "options": {"0": {"text": "DOWN", "color": "red"},
                                                 "1": {"text": "UP", "color": "green"}}}],
         description="UP when the monitoring system is receiving numbers from the API.")
    tile(b, "Models loaded", 6, prom("count(model_info)"), w=6, y=1, h=4,
         description="How many models the API has loaded. 4 means all of them.",
         steps=[{"color": "red", "value": None}, {"color": "green", "value": 4}])
    tile(b, "Requests (last hour)", 12,
         prom('sum(increase(api_requests_total{model!="none"}[1h])) or vector(0)'), w=6, y=1, h=4,
         decimals=0, description="Prediction requests to all models in the last hour (an estimate "
                                 "between readings; the prediction records are exact).")
    tile(b, "Errors (last hour)", 18,
         prom('(sum(increase(api_requests_total{status=~"4..|5.."}[1h])) or vector(0)) '
              '/ clamp_min(sum(increase(api_requests_total[1h])), 1)'), w=6, y=1, h=4,
         unit="percentunit", decimals=1,
         steps=[{"color": "green", "value": None}, {"color": "orange", "value": 0.02},
                {"color": "red", "value": 0.10}],
         description="Share of requests in the last hour answered with an error (4xx or 5xx).")
    tile(b, "Answer time", 0,
         prom(f"histogram_quantile(0.95, sum by (le) (rate(api_request_latency_seconds_bucket{window})))"),
         w=6, y=5, h=4, unit="s", decimals=0,
         steps=[{"color": "green", "value": None}, {"color": "orange", "value": 0.25},
                {"color": "red", "value": 1}],
         description="95% of answers were faster than this (estimated from time buckets).")
    tile(b, "Memory used", 6, prom("max(process_resident_memory_bytes)"), w=6, y=5, h=4, unit="bytes",
         decimals=0, steps=[{"color": "green", "value": None}, {"color": "orange", "value": 0.8 * RENDER_MEMORY},
                            {"color": "red", "value": 0.93 * RENDER_MEMORY}],
         description="Memory the API uses. Render's free plan allows 512 MB; orange from 80% of that.")
    drifting = (loki(f"sum({latest('drift_detected_num')})", "models") if cloud
                else prom("sum(drift_detected) or vector(0)"))
    tile(b, "Drifted models", 12, drifting, w=6, y=5, h=4, decimals=0, steps=GREEN_RED(1),
         description="How many models' latest drift check said DRIFT. 0 is good.")
    needing = (loki(f"sum({latest('retraining_needed', retrain_stream)})", "models") if cloud
               else prom("sum(retraining_needed) or vector(0)"))
    tile(b, "Models to retrain", 18, needing, w=6, y=5, h=4, decimals=0, steps=GREEN_RED(1),
         description="How many models the retraining trigger last said should be retrained.")

    # ============================================================ 2. the models
    row(b, "2 · The models in production: version, offline quality and traffic", 9)
    p = b.add("table", "Models being served", 0, 10, 24, 7, [
        prom(f"max by (model, version) (model_info{{{M}}})", instant=True, table=True, ref="A"),
        prom(f"max by (model, champion, years) (model_training_info{{{M}}})", instant=True, table=True, ref="B"),
        prom(f"max by (model) (model_gates_passed{{{M}}})", instant=True, table=True, ref="C"),
        prom(f"max by (model) (model_gates_total{{{M}}})", instant=True, table=True, ref="D"),
        prom(f"max by (model) (model_exam_skill_pct{{{M}}})", instant=True, table=True, ref="E"),
        prom(f'sum by (model) (increase(api_requests_total{{model!="none", {M}}}[1h]))', instant=True, table=True, ref="F"),
        prom(f"max by (model) (model_prediction_mean{{{M}}})", instant=True, table=True, ref="G"),
        prom(f"sum by (model) (increase(model_out_of_range_total{{{M}}}[1h]))", instant=True, table=True, ref="H")],
        "One row per model. Version, model type, training years, gates and exam skill come from the "
        "MLflow registry (the version carrying the 'champion' alias): a model is served only if every "
        "quality gate passed. Exam skill = how much better than the simple baseline on the final, "
        "unseen exam. For m1-m3 that is % smaller RMSE; for rain it is % smaller MSE than "
        "climatology, so do not compare rain's number with the others one-to-one. "
        "The last three columns are live traffic.")
    p["transformations"] = [
        {"id": "merge", "options": {}},
        {"id": "organize", "options": {
            "excludeByName": {"Time": True, "Value #A": True, "Value #B": True},
            "indexByName": {"model": 0, "version": 1, "champion": 2, "years": 3, "Value #C": 4,
                            "Value #D": 5, "Value #E": 6, "Value #F": 7, "Value #G": 8, "Value #H": 9},
            "renameByName": {"model": "Model", "version": "Version", "champion": "Model type",
                             "years": "Trained on", "Value #C": "Gates passed", "Value #D": "of",
                             "Value #E": "Exam skill %", "Value #F": "Requests (1h)",
                             "Value #G": "Avg prediction", "Value #H": "Flagged (1h)"}}}]
    p["fieldConfig"]["defaults"] = {"custom": {"align": "left"}, "decimals": 0, "noValue": "–"}
    p["fieldConfig"]["overrides"] = [
        {"matcher": {"id": "byName", "options": name}, "properties": props} for name, props in [
            ("Avg prediction", [{"id": "decimals", "value": 2}]),
            ("Exam skill %", [{"id": "decimals", "value": 1},
                              {"id": "custom.cellOptions", "value": {"type": "color-text"}},
                              {"id": "thresholds", "value": {"mode": "absolute", "steps": [
                                  {"color": "red", "value": None}, {"color": "green", "value": 0.0001}]}}]),
            ("Requests (1h)", [{"id": "noValue", "value": "0"}]),
            ("Flagged (1h)", [{"id": "noValue", "value": "0"},
                              {"id": "custom.cellOptions", "value": {"type": "color-text"}},
                              {"id": "thresholds", "value": {"mode": "absolute", "steps": [
                                  {"color": "text", "value": None}, {"color": "orange", "value": 1}]}}]),
            ("Version", [{"id": "custom.cellOptions", "value": {"type": "color-text"}},
                         {"id": "color", "value": {"mode": "fixed", "fixedColor": "blue"}}])]]
    p["options"] = {"showHeader": True, "cellHeight": "md"}

    graph(b, "Requests per minute, by model", 0, 17, 12, 8,
          [prom(f'sum by (model) (rate(api_requests_total{{model!="none", {M}}}{window})) * 60', "{{model}}")],
          unit="reqpm", description="How many prediction requests each model receives.")
    p = graph(b, "Answers per minute, by result", 12, 17, 12, 8,
              [prom(f'sum(rate(api_requests_total{{status=~"2.."}}{window})) * 60', "answered (2xx)", ref="A"),
               prom(f'sum(rate(api_requests_total{{status=~"4.."}}{window})) * 60', "refused (4xx)", ref="B"),
               prom(f'sum(rate(api_requests_total{{status=~"5.."}}{window})) * 60', "failed (5xx)", ref="C")],
              unit="reqpm", by_model=False,
              description="Answered = the API gave a prediction. Refused = the request was not valid, "
                          "for example 422 for inputs outside the limits. Failed = the API itself broke.")
    p["fieldConfig"]["overrides"] = [
        {"matcher": {"id": "byName", "options": name},
         "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": color}}]}
        for name, color in [("answered (2xx)", "green"), ("refused (4xx)", "orange"), ("failed (5xx)", "red")]]
    graph(b, "Answer time (95% of answers are faster)", 0, 25, 12, 8,
          [prom(f'histogram_quantile(0.95, sum by (le, model) '
                f'(rate(api_request_latency_seconds_bucket{{model!="none", {M}}}{window})))', "{{model}}")],
          unit="s", description="Estimated from time buckets, per model.")
    graph(b, "Flagged what-if answers per minute", 12, 25, 12, 8,
          [prom(f"sum by (model, flag) (rate(model_out_of_range_total{{{M}}}{window})) * 60", "{{model}} · {{flag}}")],
          unit="reqpm", by_model=False,
          description="Answers outside the trained or tested range, for example Model 3 asked about CO2 "
                      "above the highest training year (2024). The API still answers, but marks the "
                      "answer as a what-if.")

    # ============================================================ 3. predictions
    row(b, "3 · What are the models predicting? (average of each model's last 100 answers)", 33)
    for i, (key, label) in enumerate([("m1", "Model 1 · country emissions (Mt CO2)"),
                                      ("m2", "Model 2 · yearly CO2 growth (ppm per year)"),
                                      ("m3", "Model 3 · India temperature anomaly (°C)"),
                                      ("rain", "Rain model · predicted value (as logged)")]):
        graph(b, label, 12 * (i % 2), 34 + 6 * (i // 2), 12, 6,
              [prom(f'model_prediction_mean{{model="{key}"}}', key)],
              description="A sudden jump means the model is being asked something different "
                          "(prediction drift). The true answers arrive much later, so this is the "
                          "live stand-in. Empty until the model gets its first request.")

    # ============================================================ 4. drift
    row(b, "4 · Has the input data drifted away from the training data?", 46)
    tile(b, "Inputs that drifted", 0, drift("drift_share", "drift_share"),
         unit="percentunit", steps=GREEN_RED(DRIFT_LIMIT), w=6, y=47, h=5, text_mode="value_and_name",
         description="Per model, from its latest drift check: the share of watched input columns that "
                     "drifted. Red at 30% or more: the lowest threshold with no false alarm and no "
                     "missed drift in our measurements (reports/monitoring/n500, n1000).")
    tile(b, "Verdict", 6, drift("drift_detected_num", "drift_detected"),
         unit="none", steps=GREEN_RED(1), w=6, y=47, h=5, text_mode="value_and_name",
         mappings=[{"type": "value", "options": {"0": {"text": "no drift", "color": "green"},
                                                 "1": {"text": "DRIFT", "color": "red"}}}],
         description="DRIFT = at least 30% of the model's watched inputs drifted.")
    tile(b, "Predictions checked", 12, drift("rows_current", "drift_rows_checked"), w=6, y=47, h=5,
         decimals=0, text_mode="value_and_name",
         steps=[{"color": "red", "value": None}, {"color": "green", "value": 500}],
         description="How many recent predictions the verdict is based on. Fewer than 500 is not "
                     "trusted: small batches gave false alarms when we measured.")
    when = (loki(latest("checked_at_unix") + " * 1000", "{{model}}") if cloud
            else prom(f"last_drift_check_timestamp{{{M}}} * 1000", "{{model}}"))
    tile(b, "Last checked", 18, when, unit="dateTimeFromNow", w=6, y=47, h=5,
         text_mode="value_and_name", color_mode="value",
         description="Drift checks are run with drift_check.py; this is the newest one per model.")

    p = graph(b, "Drift share over time (red zone = drift)", 0, 52, 12, 9,
              [drift("drift_share", "drift_share")], unit="percentunit", limit=DRIFT_LIMIT, join_gaps=True,
              description="The result of each drift check, held until the next one. Above the red "
                          "line (30%) the model counts as drifted.")
    p["fieldConfig"]["defaults"]["custom"]["lineInterpolation"] = "stepAfter"
    p["fieldConfig"]["defaults"]["max"] = 1
    columns = (loki(f'last_over_time({column_stream} | json column="column", score="score" '
                    f'| unwrap score [{LOOKBACK}]) by (model, column)', "{{model}} · {{column}}") if cloud
               else prom(f"drift_column_score{{{M}}}", "{{model}} · {{column}}"))
    p = bars(b, "Which inputs drifted? (score per input)", 12, 52, 12, 9, columns, decimals=2,
             steps=[{"color": "green", "value": None}, {"color": "red", "value": 0.1}],
             description="How far each input has moved from the training data in the latest check "
                         "(Evidently's score; bigger = more different). Red from 0.1, Evidently's limit "
                         "for the Wasserstein distance used on these columns.")
    p["options"].update(displayMode="basic", valueMode="text")

    # ============================================================ 5. retraining
    row(b, "5 · Retraining: is it needed, and what did the trigger do?", 61)
    tile(b, "Retraining needed?", 0, retrain("retraining_needed", "retraining_needed"),
         unit="none", steps=GREEN_RED(1), w=8, y=62, h=5, text_mode="value_and_name", mappings=yes_no,
         description="The retraining trigger's last decision per model. YES when the latest drift "
                     "check, on enough predictions, said DRIFT. This is a rule, not a probability.")
    tile(b, "What the trigger did last", 8, retrain("action_num", "retrain_last_action"),
         unit="none", w=8, y=62, h=5, text_mode="value_and_name", color_mode="value",
         steps=[{"color": "text", "value": None}],
         mappings=[{"type": "value", "options": {
             "0": {"text": "nothing (no drift)", "color": "green"},
             "1": {"text": "dry run", "color": "blue"},
             "2": {"text": "retrained + registered", "color": "green"},
             "3": {"text": "retrain failed a gate", "color": "red"}}}],
         description="Dry run = it said what it would do and ran nothing. Retrained = training ran and "
                     "every quality gate passed, so a new version was registered. Failed = a step or a "
                     "gate failed, so the old champion keeps serving.")
    runs = (loki(f'sum by (model) (sum_over_time({retrain_stream} | json retrained_num="retrained_num" '
                 f'| unwrap retrained_num [{LOOKBACK}]))', "{{model}}") if cloud
            else prom(f"retrain_runs_total{{{M}}}", "{{model}}"))
    tile(b, "New versions from retraining", 16, runs, w=8, y=62, h=5, decimals=0,
         text_mode="value_and_name", color_mode="value",
         description="How many times the trigger retrained a model and the result passed every gate"
                     + (" (last 7 days)." if cloud else "."))

    # ============================================================ 6. records
    y = 67
    if cloud:
        row(b, "6 · The prediction records from the deployed API", y)
        p = graph(b, "Predictions per minute, by scenario", 0, y + 1, 24, 7,
                  [loki('sum by (scenario) (count_over_time({app="climate-api", kind="prediction", '
                        'env="render", ' + M + '} | json scenario="scenario" [1m]))', "{{scenario}}")],
                  by_model=False, bars=True, stacked=True,
                  description="Counted from the prediction records. 'normal' and 'drift' are the labels "
                              "simulate.py sends; traffic without a label is shown as unlabelled.")
        p["transformations"] = [{"id": "renameByRegex",
                                 "options": {"regex": "^(Value|\\{\\}|)$", "renamePattern": "unlabelled"}}]
        p = b.add("logs", "Latest prediction records sent by the deployed API", 0, y + 8, 24, 9,
                  [loki('{app="climate-api", kind="prediction", env="render", ' + M + "}")],
                  "Each line is one prediction: inputs, answer, model version. No personal data.")
        p["options"] = {"showTime": True, "wrapLogMessage": False, "prettifyLogMessage": False,
                        "enableLogDetails": True, "sortOrder": "Descending", "dedupStrategy": "none"}
        y += 17
        row(b, "7 · Alerts: what would e-mail the team right now?", y)
        p = b.add("alertlist", "Alert rules and their state", 0, y + 1, 24, 7, description=(
            "The four rules from monitoring/grafana/setup_alerts.py. Firing = the team has been "
            "e-mailed. Normal = the condition is not met."))
        p["options"] = {"viewMode": "list", "groupMode": "default", "groupBy": [], "maxItems": 20,
                        "sortOrder": 1, "dashboardAlerts": False, "alertName": "",
                        "alertInstanceLabelFilter": "",
                        "folder": {"uid": "climate-mlops-alerts", "title": "Climate MLOps alerts"},
                        "stateFilter": {"firing": True, "pending": True, "noData": True,
                                        "normal": True, "error": True}}
        del p["targets"]
        y += 8

    p = b.add("text", "How this page fits the MLOps pipeline", 0, y, 24, 6)
    where = ("**This is production.** Traffic and model-quality numbers come from the deployed API's "
             "`/metrics`, read by Grafana Cloud once a minute. The API sends every prediction record to "
             "Loki; `drift_check.py --source loki --publish` compares them with the training data, and "
             "`retrain_trigger.py --publish` records what was decided."
             if cloud else
             "**This is the laptop stack.** Numbers come from the local API's `/metrics`, read by "
             "Prometheus every 15 s. Drift and retraining numbers come from `drift_check.py` and "
             "`retrain_trigger.py`, whose result files the API reads.")
    links = " · ".join(f"[{name}]({url})" for name, url in LINKS)
    p["options"] = {"mode": "markdown", "content":
                    "**Pipeline:** data (DVC) → training + walk-forward exams (MLflow) → quality gates → "
                    "Model Registry (alias `champion`) → CI tests → Docker image → deploy → "
                    "**monitoring (this page)** → drift check (Evidently) → retraining trigger → gates "
                    f"again.\n\n{where} Drift is declared when at least **30%** of a model's watched "
                    f"input columns drift, on at least 500 predictions.\n\n**Where to look next:** {links}"}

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
    variables.append({
        "name": "model", "label": "Model", "type": "custom", "query": "m1,m2,m3,rain",
        "includeAll": True, "allValue": ".*", "multi": True, "hide": 0,
        "current": {"selected": True, "text": ["All"], "value": ["$__all"]},
        "options": [{"selected": True, "text": "All", "value": "$__all"}]
                   + [{"selected": False, "text": m, "value": m} for m in MODEL_COLORS],
        "description": "Show only the chosen models in the table, graphs and drift panels."})
    default = "5m" if cloud else "1m"
    variables.append({
        "name": "window", "label": "Rate window", "type": "custom", "query": "5m,2m,1m",
        "current": {"selected": True, "text": default, "value": default},
        "options": [{"selected": w == default, "text": w, "value": w} for w in ("5m", "2m", "1m")],
        "hide": 0, "includeAll": False, "multi": False,
        "description": "How far back each rate looks. It must cover at least two readings: Grafana "
                       "Cloud reads once a minute (use 5m); the laptop stack every 15 s (1m works)."})

    # vertical marks on every graph: when the API restarted (a deploy) and when drift was checked
    marks = [{"name": "API restarts (deploys)", "datasource": PROM, "enable": True, "iconColor": "blue",
              "expr": "max(process_start_time_seconds) * 1000", "useValueForTime": True,
              "titleFormat": "API restarted (deploy)", "step": "5m"}]
    if cloud:
        marks.append({"name": "Drift checks", "datasource": LOKI, "enable": True, "iconColor": "orange",
                      "expr": drift_stream + ' | json | line_format "drift share {{.drift_share}} on '
                                             '{{.rows_current}} predictions"',
                      "titleFormat": "Drift check: {{model}}"})
    else:
        marks.append({"name": "Drift checks", "datasource": PROM, "enable": True, "iconColor": "orange",
                      "expr": "last_drift_check_timestamp * 1000", "useValueForTime": True,
                      "titleFormat": "Drift check: {{model}}", "step": "5m"})

    return {"uid": "climate-mlops-prod" if cloud else "climate-mlops",
            "title": "Climate MLOps (production)" if cloud else "Climate MLOps",
            "tags": ["climate", "mlops"] + (["production"] if cloud else []),
            "timezone": "browser", "schemaVersion": 39, "version": 10, "editable": False,
            "graphTooltip": 1, "refresh": "30s" if cloud else "10s",
            "time": {"from": "now-1h" if cloud else "now-30m", "to": "now"},
            "links": [{"title": name, "url": url, "type": "link", "icon": "external link",
                       "targetBlank": True, "tooltip": name} for name, url in LINKS],
            "panels": b.panels, "templating": {"list": variables},
            "annotations": {"list": marks}}


def main():
    for cloud, path in [(False, HERE / "dashboards" / "climate_mlops.json"),
                        (True, HERE / "cloud" / "climate_mlops_cloud.json")]:
        path.parent.mkdir(parents=True, exist_ok=True)
        dash = build(cloud)
        path.write_text(json.dumps(dash, indent=2))
        print(f"wrote {path.relative_to(HERE.parents[1])} ({len(dash['panels'])} panels)")


if __name__ == "__main__":
    main()
