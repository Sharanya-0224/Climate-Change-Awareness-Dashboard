"""
monitoring/models: what to watch for each model.

Every model provides the same four things (the contract in the Phase 3 shared plan):

  MONITORED_COLUMNS   the input columns compared between training and production
  load_reference()    the training-time inputs, as a table with exactly those columns
                      (at most 5,000 rows): what "normal" looks like
  scenario_requests(scenario, n, seed=None)
                      n fake production requests, scenario "normal" or "drift":
                      a list of (method, path, body) where body is the JSON for POST
                      or the query parameters for GET
  RETRAIN_COMMAND     the command(s) that retrain the model and send it through the gates

climate.py covers m1, m2 and m3 (Sara). rain.py covers rain (teammate).
get("m3") returns the object holding those four things for that model.
"""
import importlib

KEYS = ["m1", "m2", "m3", "rain"]


def get(key):
    if key in ("m1", "m2", "m3"):
        from monitoring.models import climate
        return climate.MODELS[key]
    if key == "rain":
        return importlib.import_module("monitoring.models.rain")
    raise SystemExit(f"unknown model key '{key}'; use one of {KEYS}")
