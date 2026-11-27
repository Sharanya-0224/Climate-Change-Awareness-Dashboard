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
  model_prediction_value{model}                 summary: the predicted numbers themselves
                                                (_sum and _count; Grafana divides them to show
                                                the average prediction over time). Added after
                                                the shared plan, see "prediction drift" below.
  drift_share{model}                            share of watched columns that drifted (0 to 1)
  drift_detected{model}                         1 if the last drift check said "drift", else 0
  last_drift_check_timestamp{model}             when that check ran (seconds since 1970)

Prediction drift: for our models the true answer (the real temperature, the real
CO2 growth) arrives months or years later, so accuracy cannot be watched live. What
CAN be watched live is the predictions themselves: if a model's average answer
suddenly moves (m3 normally around +0.5 C, now +2 C), something changed in what it
is being asked. Units differ per model (Mt CO2, ppm/yr, C), so each model gets its
own graph.

The three drift numbers come from drift_check.py, which runs as a separate program
on the laptop. It writes reports/monitoring/<model>/drift_latest.json, and this file
reads those files every time Prometheus asks, so the API never has to run Evidently.
"""
import json
import os
from pathlib import Path

from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, Counter, Histogram, Summary, generate_latest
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
PREDICTIONS = Summary("model_prediction_value",
                      "The numbers the models predicted (average = _sum / _count)", ["model"])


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
    PREDICTIONS.labels(model=model).observe(float(output))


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

        share = GaugeMetricFamily("drift_share", "Share of watched columns that drifted (0 to 1)",
                                  labels=["model"])
        detected = GaugeMetricFamily("drift_detected", "1 if the last drift check found drift",
                                     labels=["model"])
        when = GaugeMetricFamily("last_drift_check_timestamp",
                                 "When the last drift check ran (Unix seconds)", labels=["model"])
        for model, r in read_drift_results().items():
            try:
                share.add_metric([model], float(r["drift_share"]))
                detected.add_metric([model], 1.0 if r["drift_detected"] else 0.0)
                when.add_metric([model], float(r["checked_at_unix"]))
            except (KeyError, TypeError, ValueError) as e:
                log.warning("drift result for %s is incomplete: %s", model, e)
        yield share
        yield detected
        yield when


_collector = _ReadAtScrape()
try:
    REGISTRY.register(_collector)
except ValueError:          # already registered (module imported twice in one process)
    pass


def metrics_response():
    """(body, content type) for the /metrics endpoint."""
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST
