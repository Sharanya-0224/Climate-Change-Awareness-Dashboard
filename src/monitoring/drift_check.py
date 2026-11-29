"""
monitoring/drift_check.py

Data drift check: do the inputs the API has been receiving still look like the
data the model was trained on?

    python src/monitoring/drift_check.py --model m3
    python src/monitoring/drift_check.py --model m3 --last 200 --scenario drift

How it works
  1. reference = the training inputs (monitoring/models/<...>.load_reference())
  2. current   = the latest predictions' inputs from logs/predictions.jsonl
                 (by default the last 1,000: a "sliding window" of recent traffic; at least
                 500 are needed, because smaller batches gave false alarms when we measured)
  3. Evidently's DataDriftPreset compares each watched column, reference vs current,
     with a statistical test chosen by Evidently for the column's type and size,
     and says which columns drifted.
  4. OUR RULE: the model has drifted when at least 30% of its watched columns
     drifted. 30% is our judgment call (Evidently's own default is 50%); we chose a
     lower bar because every watched column is a direct model input, so even a few
     drifting means the model is being used outside what it learned.

Where the recent predictions come from
  --source file (default)  the local logs/predictions.jsonl (laptop / docker compose)
  --source loki            the records the DEPLOYED API on Render sent to Grafana Cloud.
                           Render keeps no file, so this is how production is checked.
                           Needs LOKI_URL, LOKI_USER and LOKI_READ_TOKEN (read-only token).
                           The exact window judged is saved as window_<time>.jsonl, because
                           Loki deletes records after 14 days.
  --publish                also send the RESULT to Loki, where the shared Grafana Cloud
                           dashboard reads it (needs LOKI_TOKEN, a write token).

Writes
  reports/monitoring/<model>/drift_<date>T<time>.html   Evidently's full report (open in a browser)
  reports/monitoring/<model>/drift_latest.json          the summary; the API's /metrics reads it
  reports/monitoring/<model>/drift_history.csv          one line per check, to show drift over time

Grouped models (optional; used by rain)
  A model file may also define
    GROUP_COLUMNS = ["region", "season"]   groups the comparison must respect
    prepare_current(df)                    adds those columns to the prediction-log table
  and its load_reference() then includes the group columns too. The check builds a
  MATCHED reference: it counts the recent predictions in each group and samples the
  reference in the same proportions, so northwest-monsoon traffic is compared with
  northwest-monsoon training data, in the right amounts. A rainy-season week is then
  not called drift just for being rainy season. Groups seen in production but never in
  the reference are reported as "unseen_groups" and left out of the test.
  --by-group also tests each group on its own, but only groups with at least --min-rows
  predictions (fewer is too little for the tests); the overall decision stays the
  matched check, so every model is judged by the same 30% rule.

Exit code: 0 no drift, 1 drift detected, 2 could not check (e.g. too few predictions).
Needs Evidently (in requirements-312.txt, NOT in the API image).
"""
import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from monitoring import models as model_specs                       # noqa: E402
from monitoring.logging_setup import get_logger, setup_logging    # noqa: E402
from monitoring.prediction_log import log_path, read_predictions, records_to_table  # noqa: E402

DRIFT_SHARE_THRESHOLD = 0.30      # our judgment call, see the docstring
# Window sizes come from a measurement, not a guess (threshold_table.py, 29 Nov 2026,
# reports/monitoring/threshold_sensitivity*.md): batches of normal traffic drawn from the
# training data were called drift at the 30% rule in
#     200 predictions : m1 3 of 5 batches, m3 2 of 5   (false alarms)
#     500 predictions : 0 of 20 for every model
#   1,000 predictions : 0 of 20 for every model
# while drifted batches were caught every time at all three sizes. A small batch never matches
# the training data exactly, and at 200 that mismatch is as large as Evidently's per-column limit.
DEFAULT_WINDOW = 1000             # last N predictions checked
MIN_ROWS = 500                    # the check refuses fewer (override with --min-rows: marked unreliable)
# A model file may set its own, larger MIN_ROWS. Rain does (1,000): in its 20-batch table one
# normal batch of 500 was still called DRIFT at the 30% rule, and none at 1,000.


def min_rows_for(spec):
    """The fewest predictions this model's drift verdict can be trusted on."""
    return int(getattr(spec, "MIN_ROWS", None) or MIN_ROWS)
SEED = 42                         # the matched reference is a random sample: same seed, same sample
OUT_DIR = Path("reports/monitoring")

log = get_logger("drift_check")


def decide(drift_share, threshold=DRIFT_SHARE_THRESHOLD):
    return bool(drift_share >= threshold)


# a column name written as column=b (in ids) or "column": "b" (in settings)
COLUMN_PATTERN = r"column(?:=|\"\s*:\s*\")([^,\)\"]+)"


def _find(pattern, obj):
    m = re.search(pattern, json.dumps(obj, default=str))
    return m.group(1) if m else None


# Evidently tests come in two kinds, and "drifted" points in opposite directions:
#   distances (Wasserstein, Jensen-Shannon, PSI, ...): bigger = more different,
#     so drifted when score >= threshold;
#   p-value tests (K-S, chi-square, Z-test, ...): smaller = less likely the same,
#     so drifted when p < threshold.
DISTANCE_WORDS = ("distance", "divergence", "psi")


def column_drifted(method, score, threshold):
    if score is None or threshold is None:
        return None
    if any(w in str(method).lower() for w in DISTANCE_WORDS):
        return bool(score >= threshold)
    return bool(score < threshold)


def summarise(result_dict, columns):
    """Pull the numbers we need out of Evidently's result.dict().

    Evidently 0.7.23 (checked on our laptop): 'metrics' holds
      - DriftedColumnsCount: {'count', 'share'} of drifted columns (the overall result), and
      - one ValueDrift per column, with config {'column', 'method', 'threshold'} and the
        score as 'value'. 'tests' is empty, so each column's yes/no is worked out from its
        score and threshold the same way Evidently's own report does (column_drifted).
    As a safety check, the per-column count must equal Evidently's own count."""
    metrics = result_dict.get("metrics", [])
    overall = None
    per_column = {c: {"score": None, "drifted": None, "method": None, "threshold": None}
                  for c in columns}
    for m in metrics:
        value = m.get("value")
        text = json.dumps(m, default=str)
        if overall is None and "DriftedColumnsCount" in text and isinstance(value, dict) and "share" in value:
            overall = value
            continue
        config = m.get("config") or {}
        col = config.get("column") or _find(r"ValueDrift\(column=([^,\)\"]+)", m)
        if col in per_column and isinstance(value, (int, float)):
            c = per_column[col]
            c["score"] = float(value)
            c["method"] = config.get("method")
            threshold = config.get("threshold")
            c["threshold"] = None if threshold is None else float(threshold)
            c["drifted"] = column_drifted(c["method"], c["score"], c["threshold"])
    for t in result_dict.get("tests", []):        # older/newer versions may report tests
        col = _find(COLUMN_PATTERN, t)
        status = str(t.get("status", "")).upper()
        if col in per_column and status:
            per_column[col]["drifted"] = status not in ("SUCCESS", "PASS", "PASSED")
    if overall is None:
        raise RuntimeError("Evidently result has no DriftedColumnsCount share. Metric ids found: "
                           + ", ".join(str(m.get("metric_name", m.get("id", "?"))) for m in metrics))
    count = int(round(float(overall.get("count", 0))))
    known = [c["drifted"] for c in per_column.values() if c["drifted"] is not None]
    if len(known) == len(columns) and sum(known) != count:
        log.warning("per-column results say %d drifted but Evidently counts %d; "
                    "trust Evidently's count and check the HTML report", sum(known), count)
    return {"drifted_columns": count, "drift_share": float(overall["share"]), "columns": per_column}


def run_evidently(reference, current, html_path=None):
    """Evidently DataDriftPreset on two tables with the same columns. Returns its result dict."""
    from evidently import Report
    from evidently.presets import DataDriftPreset

    result = Report([DataDriftPreset()]).run(current, reference)    # current first, reference second
    if html_path is not None:
        result.save_html(str(html_path))
    return result.dict()


def _group_key(df, group_cols):
    return df[group_cols].astype(str).agg(" | ".join, axis=1)


def matched_reference(reference, current, group_cols, size=None, seed=SEED):
    """Sample the reference so its groups come in the same proportions as in `current`.
    Returns (matched reference, {group: rows in current}, {unseen group: rows in current})."""
    import numpy as np
    import pandas as pd

    size = size or len(reference)
    ref_keys, cur_keys = _group_key(reference, group_cols), _group_key(current, group_cols)
    counts = cur_keys.value_counts()
    known = set(ref_keys)
    unseen = {g: int(n) for g, n in counts.items() if g not in known}
    seen = counts[[g for g in counts.index if g in known]]
    if seen.empty:
        raise SystemExit("none of the recent predictions' groups exist in the reference: "
                         + ", ".join(unseen))
    rng = np.random.default_rng(seed)
    parts = []
    for g, n in seen.items():
        rows = reference[ref_keys == g]
        k = max(1, int(round(size * n / seen.sum())))
        take = rng.choice(len(rows), size=k, replace=k > len(rows))   # repeat rows only if the group is small
        parts.append(rows.iloc[take])
    return (pd.concat(parts, ignore_index=True),
            {g: int(n) for g, n in seen.items()}, unseen)


def check(key, log_file=None, scenario=None, last=DEFAULT_WINDOW, min_rows=None,
          threshold=DRIFT_SHARE_THRESHOLD, out_dir=OUT_DIR, by_group=False,
          source="file", env="render", hours=24):
    spec = model_specs.get(key)
    columns = list(spec.MONITORED_COLUMNS)
    group_cols = list(getattr(spec, "GROUP_COLUMNS", None) or [])
    log_file = Path(log_file) if log_file else log_path()
    reliable_rows = min_rows_for(spec)            # 500, or the model's own (rain: 1,000)
    if min_rows is None:                          # not given: refuse anything below that
        min_rows = reliable_rows

    window_records = None
    if source == "loki":
        # production: the records the deployed API sent to Loki (Render keeps no file)
        from monitoring import loki
        window_records = loki.fetch(kind="prediction", model=key, env=env, hours=hours,
                                    limit=max(last or 1000, 1000))
        current_all = records_to_table(window_records, model=key, scenario=scenario, last=last)
        log_file = f"Loki (env={env}, last {hours:g} h)"
    else:
        current_all = read_predictions(log_file, model=key, scenario=scenario, last=last)
    if current_all.empty:
        raise SystemExit(f"no '{key}' predictions in {log_file}"
                         + (f" with scenario '{scenario}'" if scenario else "")
                         + ". Send some first: python src/monitoring/simulate.py --model " + key)
    if hasattr(spec, "prepare_current"):          # e.g. rain: add region and season
        current_all = spec.prepare_current(current_all)
    missing = [c for c in columns + group_cols if c not in current_all.columns]
    if missing:
        raise SystemExit(f"the prediction log has no column(s) {missing} for {key}")
    current = current_all[columns + group_cols].copy()
    current[columns] = current[columns].apply(lambda s: s.astype(float))
    current = current.dropna()
    if len(current) < min_rows:
        raise SystemExit(f"only {len(current)} '{key}' predictions to check; need at least {min_rows}")

    reference = spec.load_reference()
    missing = [c for c in columns + group_cols if c not in reference.columns]
    if missing:
        raise SystemExit(f"the reference for {key} has no column(s) {missing}")
    grouping = None
    if group_cols:
        full_reference = reference
        reference, groups_seen, unseen = matched_reference(reference, current, group_cols)
        if unseen:                                  # cannot be matched, so not tested
            current = current[~_group_key(current, group_cols).isin(unseen)]
            if len(current) < min_rows:
                raise SystemExit(f"only {len(current)} '{key}' predictions in groups the reference "
                                 f"knows; need at least {min_rows}. Unseen: {unseen}")
        grouping = {"columns": group_cols, "method": "matched reference (same group proportions)",
                    "groups_in_window": groups_seen, "unseen_groups": unseen}
        if by_group:
            grouping["by_group"] = _check_each_group(full_reference, current, columns, group_cols,
                                                     min_rows, threshold)
    reference = reference[columns].astype(float)
    current = current[columns]

    now = datetime.now(timezone.utc)
    folder = Path(out_dir) / key
    folder.mkdir(parents=True, exist_ok=True)
    html = folder / f"drift_{now.strftime('%Y-%m-%dT%H%M%S')}.html"

    summary = summarise(run_evidently(reference, current, html), columns)
    detected = decide(summary["drift_share"], threshold)

    try:
        from importlib.metadata import version as _pkg_version
        evidently_version = _pkg_version("evidently")
    except Exception:
        evidently_version = "unknown"
    versions = sorted({str(v) for v in current_all.get("version", []) if v is not None})
    scenarios = current_all["scenario"].fillna("none").value_counts().to_dict() \
        if "scenario" in current_all else {}
    result = {
        "model": key,
        "checked_at": now.isoformat(timespec="seconds").replace("+00:00", "Z"),
        "checked_at_unix": time.time(),
        "model_versions_seen": versions,
        "rows_current": int(len(current)),
        "rows_reference": int(len(reference)),
        "window": f"last {last} predictions" if last else "all predictions",
        "scenario_filter": scenario,
        "scenarios_in_window": {str(k): int(v) for k, v in scenarios.items()},
        "monitored_columns": columns,
        "drifted_columns": summary["drifted_columns"],
        "drift_share": round(summary["drift_share"], 4),
        "threshold": threshold,
        "drift_detected": detected,
        "drift_detected_num": 1 if detected else 0,      # a number, for Grafana panels
        "window_reliable": bool(len(current) >= reliable_rows),
        "min_rows_reliable": reliable_rows,
        "window_note": ("" if len(current) >= reliable_rows else
                        f"only {len(current)} predictions: below the {reliable_rows} at which we measured "
                        f"no false alarms, so a DRIFT verdict here may be sampling noise"),
        "columns": summary["columns"],
        "report_html": str(html),
        "source": str(log_file),
        "method": "Evidently DataDriftPreset (per-column tests chosen by Evidently)",
        "evidently_version": evidently_version,
    }
    if grouping:
        result["grouping"] = grouping
    if window_records is not None:
        # Loki deletes records after 14 days: keep the exact window this check judged
        kept = [r for r in window_records if r.get("status") == "ok"
                and (not scenario or r.get("scenario") == scenario)][-(last or len(window_records)):]
        window_file = folder / f"window_{now.strftime('%Y-%m-%dT%H%M%S')}.jsonl"
        window_file.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in kept))
        result["window_file"] = str(window_file)
    (folder / "drift_latest.json").write_text(json.dumps(result, indent=2))

    history = folder / "drift_history.csv"
    new_file = not history.exists()
    with open(history, "a", encoding="utf-8") as f:
        if new_file:
            f.write("checked_at,rows_current,drifted_columns,monitored_columns,drift_share,"
                    "drift_detected,model_versions_seen,report_html\n")
        f.write(f"{result['checked_at']},{len(current)},{summary['drifted_columns']},{len(columns)},"
                f"{result['drift_share']},{detected},{'|'.join(versions)},{html}\n")
    return result


def publish(result, env):
    """Send the drift result to Loki (kind="drift"). Grafana Cloud reads it from there:
    the result survives API restarts and every check stays visible for 14 days."""
    from monitoring import loki
    if not loki.sending_enabled():
        return "NOT PUBLISHED: set LOKI_URL, LOKI_USER and LOKI_TOKEN (write token) first"
    loki.send_drift_result(result, env)
    loki.send_drift_columns(result, env)          # one record per column, for the dashboard
    if loki.flush(15) and loki.stats["failed_batches"] == 0:
        return f"published to Grafana Cloud (Loki, env={env}, kind=drift)"
    return "NOT PUBLISHED: Loki did not accept the result (see the warning above)"


def _check_each_group(reference, current, columns, group_cols, min_rows, threshold):
    """Each group on its own, only where there are enough predictions to test."""
    ref_keys, cur_keys = _group_key(reference, group_cols), _group_key(current, group_cols)
    out = {}
    for g, n in cur_keys.value_counts().items():
        if n < min_rows:
            out[g] = {"rows_current": int(n), "result": f"too few to test (need {min_rows})"}
            continue
        ref_g = reference[ref_keys == g][columns].astype(float)
        cur_g = current[cur_keys == g][columns].astype(float)
        s = summarise(run_evidently(ref_g, cur_g), columns)
        out[g] = {"rows_current": int(n), "rows_reference": int(len(ref_g)),
                  "drift_share": round(s["drift_share"], 4),
                  "drift_detected": decide(s["drift_share"], threshold)}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="Data drift check with Evidently")
    p.add_argument("--model", required=True, choices=model_specs.KEYS)
    p.add_argument("--log", help="prediction log (default PREDICTION_LOG_PATH or logs/predictions.jsonl)")
    p.add_argument("--scenario", help="only predictions sent with this scenario label (e.g. drift)")
    p.add_argument("--last", type=int, default=DEFAULT_WINDOW, help="check the last N predictions (0 = all)")
    p.add_argument("--min-rows", type=int, default=None,
                   help="refuse fewer predictions than this (default: 500, or the model's own MIN_ROWS)")
    p.add_argument("--threshold", type=float, default=DRIFT_SHARE_THRESHOLD)
    p.add_argument("--out-dir", default=str(OUT_DIR))
    p.add_argument("--source", choices=["file", "loki"], default="file",
                   help="file = the local prediction log; loki = records the deployed API sent to "
                        "Grafana Cloud (needs LOKI_URL, LOKI_USER, LOKI_READ_TOKEN)")
    p.add_argument("--env", default="render", help="with --source loki: which API (render or local)")
    p.add_argument("--hours", type=float, default=24, help="with --source loki: how far back to look")
    p.add_argument("--publish", action="store_true",
                   help="also send the result to Loki, so the shared Grafana Cloud dashboard shows it "
                        "(needs LOKI_TOKEN, a write token)")
    p.add_argument("--by-group", action="store_true",
                   help="grouped models only: also test each group with enough predictions")
    a = p.parse_args(argv)
    setup_logging()
    try:
        r = check(a.model, a.log, a.scenario, a.last or None, a.min_rows, a.threshold, a.out_dir,
                  a.by_group, a.source, a.env, a.hours)
    except SystemExit as e:
        print(f"DRIFT CHECK NOT RUN: {e}")
        return 2

    print(f"\n{a.model}: {r['rows_current']} recent predictions vs {r['rows_reference']} training rows")
    print(f"source: {r['source']}")
    for col, c in r["columns"].items():
        mark = {True: "DRIFTED", False: "ok", None: "?"}[c["drifted"]]
        score = "" if c["score"] is None else f"  score {c['score']:.4f}"
        if c.get("threshold") is not None:
            score += f" (limit {c['threshold']:g}, {c['method']})"
        print(f"  {col:<24} {mark}{score}")
    print(f"drifted columns: {r['drifted_columns']} of {len(r['monitored_columns'])} "
          f"(share {r['drift_share']:.2f}, our threshold {r['threshold']:.2f})")
    if r.get("grouping"):
        g = r["grouping"]
        print(f"compared within groups {g['columns']}: {len(g['groups_in_window'])} groups in the window")
        if g["unseen_groups"]:
            print(f"  WARNING groups never seen in training (not tested): {g['unseen_groups']}")
        for name, res in g.get("by_group", {}).items():
            print(f"  {name:<32} {res.get('result') or ('DRIFT' if res['drift_detected'] else 'ok')}"
                  + (f"  share {res['drift_share']:.2f}" if 'drift_share' in res else ""))
    if not r["window_reliable"]:
        print(f"WARNING: {r['window_note']}")
    print("RESULT: DRIFT DETECTED" if r["drift_detected"] else "RESULT: no drift")
    print(f"report: {r['report_html']}")
    if a.publish:
        print(publish(r, a.env if a.source == "loki" else "local"))
    return 1 if r["drift_detected"] else 0


if __name__ == "__main__":
    sys.exit(main())
