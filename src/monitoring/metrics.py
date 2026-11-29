"""
monitoring/metrics.py

Numbers for Prometheus, served by the API at /metrics.

Prometheus is a program that visits /metrics every few seconds ("scrapes" it),
stores each number with the time, and lets Grafana draw them as graphs.
/metrics is plain text, one number per line, for example:

    api_requests_total{endpoint="/predict/india_temperature",model="m3",status="200"} 57.0
    drift_share{model="m3"} 0.625

The metric names and labels are fixed in the Phase 3 shared plan, so both teams'
models appear in the same Grafana panels:

  api_requests_total{model,endpoint,status}     counter: requests answered
  api_request_latency_seconds{model,endpoint}   histogram: how long answers took
  model_info{model,version} = 1                 which version of each model is being served
  model_out_of_range_total{model,flag}          counter: answers flagged as outside the
                                                tested range (for example CO2 above 2024)
  model_prediction_mean{model}                  average of the model's last 100 predictions
  model_prediction_window{model}                how many predictions that average is over (up to 100)
                                                (both added after the shared plan, see
                                                "prediction drift" below)
  drift_share{model}                            share of watched columns that drifted (0 to 1)
  drift_detected{model}                         1 if the last drift check said "drift", else 0
  last_drift_check_timestamp{model}             when that check ran (seconds since 1970)
  drift_column_score{model,column}              each watched column's drift score in that check
  drift_rows_checked{model}                     how many predictions that check looked at
  retraining_needed{model}                      1 if the retraining trigger's last decision was
                                                "this model should be retrained", else 0
  retrain_last_action{model}                    its last action: 0 none, 1 dry run, 2 retrained, 3 failed
  retrain_runs_total{model}                     how many times it really retrained and registered
  model_gates_passed{model}, model_gates_total{model}
                                                quality gates the served version passed, out of how many
  model_exam_skill_pct{model}                   its skill on the final exam against the simple baseline
  model_training_info{model,champion,years}=1   which model type won and the years it was trained on

The quality numbers come from the model registry: download_models.py saves them into
model_store/versions.json when the image is built. The retraining numbers come from
reports/monitoring/retraining_log.csv, written by retrain_trigger.py.

Prediction drift: for our models the true answer (the real temperature, the real
CO2 growth) arrives months or years later, so accuracy cannot be watched live. What
CAN be watched live is the predictions themselves: if a model's average answer
suddenly moves (m3 normally around +0.5 C, now +2 C), something changed in what it
is being asked. Units differ per model (Mt CO2, ppm/yr, C), so each model gets its
own graph.

Why "average of the last 100" and not Prometheus's own sum/count: Grafana would work
out the average as (growth of the sum) / (growth of the count) over 5 minutes. With no
traffic in those 5 minutes that is 0 / 0, so the graph goes blank exactly when nobody
is using the API; and a negative prediction (a cooler-than-normal month, below-normal
rain) makes the sum fall, which Prometheus reads as a restart. The API keeps the last
100 answers of each model in memory instead, so the average stays visible and handles
negative numbers. It starts again empty when the API restarts. 100 is our choice.

The three drift numbers come from drift_check.py, which runs as a separate program
on the laptop. It writes reports/monitoring/<model>/drift_latest.json, and this file
reads those files every time Prometheus asks, so the API never has to run Evidently.
"""
import hmac
import json
import os
from pathlib import Path

import threading
from collections import deque

from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, Counter, Histogram, generate_latest
from prometheus_client.core import GaugeMetricFamily

from monitoring.logging_setup import get_logger

log = get_logger(__name__)

# Which model each address belongs to. A fixed list keeps the number of label values
# small (Prometheus slows down if every odd address becomes a new series).
ENDPOINT_MODEL = {
    "/predict/country_emissions": "m1",
    "/predict/co2_growth": "m2",
    "/predict/india_temperature": "m3",
    "/rain/forecast": "rain",
    "/rain/predict": "rain",
    "/rain/model-info": "rain",
    "/health": "none",
}
NOT_COUNTED = {"/metrics"}       # Prometheus visiting /metrics is not user traffic

REQUESTS = Counter("api_requests_total", "Requests answered by the API",
                   ["model", "endpoint", "status"])
LATENCY = Histogram("api_request_latency_seconds", "Time taken to answer a request",
                    ["model", "endpoint"])
OUT_OF_RANGE = Counter("model_out_of_range_total",
                       "Answers flagged as outside the range the model was trained or tested on",
                       ["model", "flag"])
PREDICTION_WINDOW = 100          # predictions per model kept for the average (our choice)
_recent = {}                     # model key -> its last PREDICTION_WINDOW predicted numbers
_recent_lock = threading.Lock()


# Create every prediction endpoint's counter at 0 when the API starts. Without this a counter
# first appears with its first requests already counted, and Prometheus cannot see growth
# from "nothing": the first burst after a restart was missing from "requests in the last hour".
for _endpoint, _model in ENDPOINT_MODEL.items():
    if _model != "none":
        REQUESTS.labels(model=_model, endpoint=_endpoint, status="200")
        LATENCY.labels(model=_model, endpoint=_endpoint)


def endpoint_label(path):
    """The address as a label: known addresses as they are, anything else 'other'."""
    return path if path in ENDPOINT_MODEL else "other"


def observe_request(path, status_code, seconds):
    if path in NOT_COUNTED:
        return
    endpoint = endpoint_label(path)
    model = ENDPOINT_MODEL.get(endpoint, "none")
    REQUESTS.labels(model=model, endpoint=endpoint, status=str(status_code)).inc()
    LATENCY.labels(model=model, endpoint=endpoint).observe(seconds)


def record_prediction(model, output):
    """Add one predicted number. Non-numbers (None for a failed request) are skipped."""
    if isinstance(output, bool) or not isinstance(output, (int, float)):
        return
    if output != output:          # NaN
        return
    with _recent_lock:
        _recent.setdefault(model, deque(maxlen=PREDICTION_WINDOW)).append(float(output))


def prediction_means():
    """{model: (average of its recent predictions, how many)}."""
    with _recent_lock:
        return {m: (sum(v) / len(v), len(v)) for m, v in _recent.items() if v}


def record_flags(model, flags):
    for flag, on in (flags or {}).items():
        if on:
            OUT_OF_RANGE.labels(model=model, flag=flag).inc()


# ---------------------------------------------------------------- read at every scrape
_model_info_provider = None


def set_model_info_provider(fn):
    """fn() returns {model key: version or None}. main.py passes a function that reads
    the same information as /health, so /metrics and /health can never disagree."""
    global _model_info_provider
    _model_info_provider = fn


def drift_report_dir():
    return Path(os.getenv("DRIFT_REPORT_DIR", "reports/monitoring"))


RETRAIN_ACTIONS = {"no_action": 0, "dry_run": 1, "retrained": 2, "failed": 3}


def read_retraining_log():
    """{model key: {"needed", "action", "retrained"}} from retraining_log.csv."""
    import csv
    path = drift_report_dir() / "retraining_log.csv"
    out = {}
    if not path.exists():
        return out
    try:
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):                    # oldest first: the last row wins
                m = out.setdefault(row.get("model", "?"), {"needed": 0, "action": 0, "retrained": 0})
                m["needed"] = 1 if str(row.get("retraining_needed", "")).strip() == "1" else 0
                m["action"] = RETRAIN_ACTIONS.get(row.get("action"), 0)
                m["retrained"] += 1 if row.get("action") == "retrained" else 0
    except Exception as e:
        log.warning("could not read %s: %s", path, e)
    return out


def read_model_quality():
    """{model key: quality dict} from model_store/versions.json (see download_models.py).
    The key is the first part of the registered name: m1_country_emissions -> m1.

    The rain model records its results differently from the climate models, so these
    are filled in from where rain does keep them:
      - gates: its registry tag reads "9/9" (passed/total), saved as "gates" in versions.json;
      - training years: "training_years" in the rain package's metadata.json;
      - exam skill: "test_skill" in the same file (0.0216 = 2.16%), the value the rain
        owner asked to show. NOTE the definition differs: rain's skill is % smaller MSE
        than climatology on its unseen test years; m1-m3 use % smaller RMSE than their
        baseline. Do not compare the rain number with the others one-to-one;
      - model type: "lightgbm", if the file records a lightgbm_version."""
    import re
    path = Path(os.getenv("MODEL_DIR", "model_store")) / "versions.json"
    out = {}
    if not path.exists():
        return out
    try:
        for name, entry in json.loads(path.read_text()).items():
            key = name.split("_")[0]
            quality = {k: v for k, v in (entry.get("quality") or {}).items() if v is not None}
            if not quality.get("gates_total"):
                counted = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", str(entry.get("gates", "")))
                if counted:
                    quality["gates_passed"], quality["gates_total"] = int(counted[1]), int(counted[2])
            if key == "rain":
                meta = Path(os.getenv("RAIN_MODEL_DIR", "rain_package")) / "metadata.json"
                if meta.exists():
                    recorded = json.loads(meta.read_text())
                    if not quality.get("years") and recorded.get("training_years"):
                        quality["years"] = str(recorded["training_years"])
                    if quality.get("final_exam_skill_pct") is None and recorded.get("test_skill") is not None:
                        quality["final_exam_skill_pct"] = round(float(recorded["test_skill"]) * 100, 4)
                    if not quality.get("champion") and recorded.get("lightgbm_version"):
                        quality["champion"] = "lightgbm"
            if quality.get("gates_total") or len(quality) > 2:
                out[key] = quality
    except Exception as e:
        log.warning("could not read %s: %s", path, e)
    return out


def read_drift_results():
    """{model key: contents of its drift_latest.json} for every model that has one."""
    results = {}
    base = drift_report_dir()
    if not base.exists():
        return results
    for f in sorted(base.glob("*/drift_latest.json")):
        try:
            results[f.parent.name] = json.loads(f.read_text())
        except Exception as e:
            log.warning("could not read %s: %s", f, e)
    return results


class _ReadAtScrape:
    """A Prometheus 'collector': its numbers are worked out when /metrics is visited."""

    def collect(self):
        info = GaugeMetricFamily("model_info", "Model version being served (value is always 1)",
                                 labels=["model", "version"])
        if _model_info_provider is not None:
            try:
                for model, version in _model_info_provider().items():
                    info.add_metric([model, "none" if version is None else str(version)], 1)
            except Exception as e:
                log.warning("model_info provider failed: %s", e)
        yield info

        mean = GaugeMetricFamily("model_prediction_mean",
                                 f"Average of the model's last {PREDICTION_WINDOW} predictions",
                                 labels=["model"])
        window = GaugeMetricFamily("model_prediction_window",
                                   "How many predictions model_prediction_mean is over",
                                   labels=["model"])
        for model, (avg, n) in prediction_means().items():
            mean.add_metric([model], avg)
            window.add_metric([model], n)
        yield mean
        yield window

        share = GaugeMetricFamily("drift_share", "Share of watched columns that drifted (0 to 1)",
                                  labels=["model"])
        detected = GaugeMetricFamily("drift_detected", "1 if the last drift check found drift",
                                     labels=["model"])
        when = GaugeMetricFamily("last_drift_check_timestamp",
                                 "When the last drift check ran (Unix seconds)", labels=["model"])
        rows = GaugeMetricFamily("drift_rows_checked", "Predictions the last drift check looked at",
                                 labels=["model"])
        col_score = GaugeMetricFamily("drift_column_score",
                                      "Drift score of one watched input column in the last check",
                                      labels=["model", "column"])
        for model, r in read_drift_results().items():
            for column, c in (r.get("columns") or {}).items():
                if isinstance(c, dict) and c.get("score") is not None:
                    col_score.add_metric([model, column], float(c["score"]))
            if r.get("rows_current") is not None:
                rows.add_metric([model], float(r["rows_current"]))
            try:
                share.add_metric([model], float(r["drift_share"]))
                detected.add_metric([model], 1.0 if r["drift_detected"] else 0.0)
                when.add_metric([model], float(r["checked_at_unix"]))
            except (KeyError, TypeError, ValueError) as e:
                log.warning("drift result for %s is incomplete: %s", model, e)
        yield share
        yield detected
        yield when
        yield col_score
        yield rows

        needed = GaugeMetricFamily("retraining_needed", "1 if the trigger's last decision was to retrain",
                                   labels=["model"])
        action = GaugeMetricFamily("retrain_last_action",
                                   "Last trigger action: 0 none, 1 dry run, 2 retrained, 3 failed",
                                   labels=["model"])
        runs = GaugeMetricFamily("retrain_runs_total", "Times the trigger retrained and registered",
                                 labels=["model"])
        for model, r in read_retraining_log().items():
            needed.add_metric([model], r["needed"])
            action.add_metric([model], r["action"])
            runs.add_metric([model], r["retrained"])
        yield needed
        yield action
        yield runs

        passed = GaugeMetricFamily("model_gates_passed", "Quality gates the served version passed",
                                   labels=["model"])
        total = GaugeMetricFamily("model_gates_total", "Quality gates the served version was checked on",
                                  labels=["model"])
        skill = GaugeMetricFamily("model_exam_skill_pct",
                                  "Skill on the final exam against the simple baseline (%)", labels=["model"])
        trained = GaugeMetricFamily("model_training_info", "Winning model type and training years (always 1)",
                                    labels=["model", "champion", "years"])
        for model, q in read_model_quality().items():
            if q.get("gates_total"):
                passed.add_metric([model], float(q.get("gates_passed", 0)))
                total.add_metric([model], float(q["gates_total"]))
            if q.get("final_exam_skill_pct") is not None:
                skill.add_metric([model], float(q["final_exam_skill_pct"]))
            if q.get("champion") or q.get("years"):
                trained.add_metric([model, str(q.get("champion") or "unknown"),
                                    str(q.get("years") or "unknown")], 1)
        yield passed
        yield total
        yield skill
        yield trained


_collector = _ReadAtScrape()
try:
    REGISTRY.register(_collector)
except ValueError:          # already registered (module imported twice in one process)
    pass


def metrics_allowed(authorization_header):
    """Who may read /metrics.

    METRICS_TOKEN not set (laptop, docker compose, CI): everyone, as before.
    METRICS_TOKEN set (Render): only requests with the header
        Authorization: Bearer <the token>
    Grafana Cloud refuses to scrape a page without a password, and the token means
    strangers cannot read our traffic numbers. compare_digest compares in constant
    time, so the token cannot be guessed letter by letter from response times."""
    token = os.getenv("METRICS_TOKEN", "")
    if not token:
        return True
    expected = f"Bearer {token}"
    return hmac.compare_digest((authorization_header or "").encode(), expected.encode())


def metrics_response():
    """(body, content type) for the /metrics endpoint."""
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST
