"""
monitoring/prediction_log.py

The prediction log: every prediction the API makes is written as ONE line of
JSON to logs/predictions.jsonl (a "JSON Lines" file). Example line:

  {"ts": "2026-11-27T10:15:02.114Z", "model": "m3", "version": "2",
   "endpoint": "/predict/india_temperature",
   "inputs": {"lat": 26.9, "lon": 75.8, "year": 2030, "month": 5, "co2_ppm": 440.0, ...},
   "output": 1.234, "flags": {"beyond_training_range": true},
   "latency_ms": 3.1, "status": "ok", "scenario": "drift"}

Why keep it:
  - drift_check.py reads the inputs to see whether production data still looks
    like the training data (that is what drift detection compares);
  - every answer can be traced to the model version that gave it (governance);
  - it is the "production data" we monitor, simulated or real.

What is NOT stored: no IP addresses, no names, no secrets. The inputs are
climate numbers only. `scenario` is a label sent by simulate.py (header
X-Scenario) so a demo can tell its normal and drifted traffic apart.

On Render the file is deleted at every restart, so when LOKI_URL, LOKI_USER and
LOKI_TOKEN are set the same record is also sent to Loki (monitoring/loki.py).

Where: PREDICTION_LOG_PATH (default logs/predictions.jsonl). The logs/ folder is
in .gitignore: it is runtime data, not code.

Both teams call log_prediction() the same way (see the Phase 3 shared plan).
Writing the log must never break a prediction, so any error is only reported.
"""
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

from monitoring.logging_setup import get_logger

DEFAULT_PATH = "logs/predictions.jsonl"
FIELDS = ["ts", "model", "version", "endpoint", "inputs", "output", "flags",
          "latency_ms", "status", "scenario"]

log = get_logger(__name__)
_lock = threading.Lock()          # the API answers requests in several threads


def log_path():
    return Path(os.getenv("PREDICTION_LOG_PATH", DEFAULT_PATH))


def _plain(value):
    """Numbers, text, True/False and None as they are; anything else as text."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    try:
        return float(value)           # numpy numbers
    except (TypeError, ValueError):
        return str(value)


def log_prediction(model, version, endpoint, inputs, output, flags=None,
                   latency_ms=None, status="ok", scenario=None):
    """Append one prediction to the log. Returns the record (handy for tests)."""
    record = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "model": model,
        "version": None if version is None else str(version),
        "endpoint": endpoint,
        "inputs": {k: _plain(v) for k, v in (inputs or {}).items()},
        "output": _plain(output),
        "flags": {k: bool(v) for k, v in (flags or {}).items()},
        "latency_ms": None if latency_ms is None else round(float(latency_ms), 2),
        "status": status,
        "scenario": scenario,
    }
    try:
        path = log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, separators=(",", ":"))
        with _lock, open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception as e:                       # a full disk must not stop predictions
        log.warning("could not write prediction log: %s: %s", e.__class__.__name__, e)

    try:                                         # a copy to Loki, if configured (Render)
        from monitoring import loki
        loki.send_prediction(record)             # only queues it; a background thread sends
    except Exception:
        pass

    try:                                         # the same answer, as numbers for Prometheus
        from monitoring import metrics
        metrics.record_flags(model, record["flags"])
        if status == "ok":
            metrics.record_prediction(model, record["output"])
    except Exception:
        pass
    log.debug("prediction %s %s -> %s", model, endpoint, record["output"])
    return record


def records_to_table(records, model=None, scenario=None, status="ok", last=None):
    """Prediction records (dicts) as a table: one row per prediction, one column per
    input (inputs are spread into their own columns). Filters are optional.
    Used for both sources: the local file and Loki."""
    import pandas as pd

    rows = []
    for rec in records:
        if model and rec.get("model") != model:
            continue
        if scenario and rec.get("scenario") != scenario:
            continue
        if status and rec.get("status") != status:
            continue
        row = {k: rec.get(k) for k in FIELDS if k not in ("inputs", "flags")}
        row.update(rec.get("inputs") or {})
        row.update({f"flag_{k}": v for k, v in (rec.get("flags") or {}).items()})
        rows.append(row)
    df = pd.DataFrame(rows)
    if last and len(df) > last:
        df = df.tail(last).reset_index(drop=True)
    return df


def read_predictions(path=None, model=None, scenario=None, status="ok", last=None):
    """The local log file as a table (see records_to_table).
    Broken lines (for example a line cut off by a crash) are skipped and counted."""
    import pandas as pd

    path = Path(path) if path else log_path()
    if not path.exists():
        return pd.DataFrame()
    records, broken = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                broken += 1
    if broken:
        log.warning("skipped %d broken lines in %s", broken, path)
    return records_to_table(records, model, scenario, status, last)
