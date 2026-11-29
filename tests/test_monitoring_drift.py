"""
tests/test_monitoring_drift.py

Phase 3 step A4: the drift decision and drift_check.py (incl. grouped matching).
Tests that need Evidently are skipped where it is not installed (the CI test job).
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from monitoring import prediction_log as plog
from monitoring import drift_check


# ---------------------------------------------------------------- prediction log
@pytest.fixture
def log_file(tmp_path, monkeypatch):
    path = tmp_path / "logs" / "predictions.jsonl"
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(path))
    return path




# ---------------------------------------------------------------- drift decision
def test_window_sizes_are_the_measured_ones():
    assert drift_check.DEFAULT_WINDOW == 1000 and drift_check.MIN_ROWS == 500


def test_drift_rule_is_at_least_30_percent_of_columns():
    assert drift_check.DRIFT_SHARE_THRESHOLD == 0.30
    assert drift_check.decide(0.30) is True
    assert drift_check.decide(0.29) is False
    assert drift_check.decide(0.625) is True


def test_summarise_reads_the_evidently_result_shape():
    fake = {"metrics": [
        {"metric_id": "DriftedColumnsCount(drift_share=0.5)", "value": {"count": 1.0, "share": 0.5}},
        {"metric_id": "ValueDrift(column=a)", "value": 0.01},
        {"metric_id": "ValueDrift(column=b)", "value": 0.4}],
        "tests": [{"name": "Value drift for b", "metric_config": {"params": {"column": "b"}},
                   "status": "FAIL"}]}
    s = drift_check.summarise(fake, ["a", "b"])
    assert s["drift_share"] == 0.5 and s["drifted_columns"] == 1
    assert s["columns"]["b"]["score"] == 0.4 and s["columns"]["b"]["drifted"] is True


def test_summarise_says_clearly_when_the_shape_is_unexpected():
    with pytest.raises(RuntimeError, match="DriftedColumnsCount"):
        drift_check.summarise({"metrics": [{"metric_id": "Something", "value": 1}]}, ["a"])


def test_evidently_finds_a_shift_and_not_a_copy():
    pytest.importorskip("evidently")
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"a": rng.normal(0, 1, 1000), "b": rng.normal(5, 1, 1000)})
    same = pd.DataFrame({"a": rng.normal(0, 1, 300), "b": rng.normal(5, 1, 300)})
    moved = pd.DataFrame({"a": rng.normal(3, 1, 300), "b": rng.normal(5, 1, 300)})
    share_same = drift_check.summarise(drift_check.run_evidently(ref, same), ["a", "b"])["drift_share"]
    share_moved = drift_check.summarise(drift_check.run_evidently(ref, moved), ["a", "b"])["drift_share"]
    assert share_moved >= 0.5                 # column a moved by 3 standard deviations
    assert share_same < share_moved


# ---------------------------------------------------------------- drift_check end to end (Evidently faked)
def test_drift_check_writes_latest_json_history_and_report(tmp_path, log_file, monkeypatch):
    import pandas as pd
    spec = SimpleNamespace(MONITORED_COLUMNS=["a", "b"],
                           load_reference=lambda: pd.DataFrame({"a": [0.0] * 60, "b": [1.0] * 60}))
    monkeypatch.setattr(drift_check.model_specs, "get", lambda key: spec)

    def fake_evidently(reference, current, html_path=None):
        assert list(current.columns) == ["a", "b"] and len(current) == 60
        html_path.write_text("<html>report</html>")
        return {"metrics": [{"metric_id": "DriftedColumnsCount(drift_share=0.5)",
                             "value": {"count": 1.0, "share": 0.5}}]}
    monkeypatch.setattr(drift_check, "run_evidently", fake_evidently)
    for i in range(60):
        plog.log_prediction("m2", "2", "/predict/co2_growth", {"a": float(i), "b": 1.0}, 2.0,
                            scenario="drift")
    r = drift_check.check("m2", out_dir=tmp_path / "reports", min_rows=50)
    assert r["window_reliable"] is False and "sampling noise" in r["window_note"]
    assert r["drift_detected"] is True and r["drift_share"] == 0.5
    assert r["model_versions_seen"] == ["2"] and r["scenarios_in_window"] == {"drift": 60}
    folder = tmp_path / "reports" / "m2"
    assert json.loads((folder / "drift_latest.json").read_text())["drifted_columns"] == 1
    assert len((folder / "drift_history.csv").read_text().splitlines()) == 2     # header + 1 check
    assert Path(r["report_html"]).exists()


def test_drift_check_refuses_too_few_predictions(tmp_path, log_file, monkeypatch):
    spec = SimpleNamespace(MONITORED_COLUMNS=["a"], load_reference=lambda: None)
    monkeypatch.setattr(drift_check.model_specs, "get", lambda key: spec)
    plog.log_prediction("m2", "2", "/predict/co2_growth", {"a": 1.0}, 2.0)
    with pytest.raises(SystemExit, match="at least"):
        drift_check.check("m2", out_dir=tmp_path)


# ---------------------------------------------------------------- grouped (matched) comparison
def _grouped_tables():
    import pandas as pd
    ref = pd.DataFrame({"x": [1.0] * 300 + [2.0] * 100, "region": ["north"] * 300 + ["south"] * 100,
                        "season": ["monsoon"] * 400})
    cur = pd.DataFrame({"x": [2.0] * 60 + [1.0] * 20 + [9.0] * 5,
                        "region": ["south"] * 60 + ["north"] * 20 + ["east"] * 5,
                        "season": ["monsoon"] * 85})
    return ref, cur


def test_matched_reference_copies_the_group_mix_of_recent_traffic():
    ref, cur = _grouped_tables()
    matched, seen, unseen = drift_check.matched_reference(ref, cur, ["region", "season"], size=400)
    assert seen == {"south | monsoon": 60, "north | monsoon": 20}
    assert unseen == {"east | monsoon": 5}                  # never in training: reported, not tested
    share_south = (matched.region == "south").mean()
    assert abs(share_south - 0.75) < 0.01                   # 60 of the 80 matchable predictions
    assert set(matched.x[matched.region == "south"]) == {2.0}   # south rows only from south


def test_grouped_check_reports_groups_and_tests_only_known_ones(tmp_path, log_file, monkeypatch):
    ref, cur = _grouped_tables()
    spec = SimpleNamespace(MONITORED_COLUMNS=["x"], GROUP_COLUMNS=["region", "season"],
                           load_reference=lambda: ref,
                           prepare_current=lambda df: df.assign(season="monsoon"))
    monkeypatch.setattr(drift_check.model_specs, "get", lambda key: spec)
    seen_rows = []

    def fake_evidently(reference, current, html_path=None):
        seen_rows.append(len(current))
        if html_path is not None:
            html_path.write_text("<html></html>")
        return {"metrics": [{"metric_id": "DriftedColumnsCount(drift_share=0.5)",
                             "value": {"count": 0.0, "share": 0.0}}]}
    monkeypatch.setattr(drift_check, "run_evidently", fake_evidently)
    for _, r in cur.iterrows():                             # the log has no season: prepare_current adds it
        plog.log_prediction("rain", "1", "/rain/forecast", {"x": r.x, "region": r.region}, 0.1)

    r = drift_check.check("rain", out_dir=tmp_path, min_rows=10, by_group=True)
    g = r["grouping"]
    assert g["unseen_groups"] == {"east | monsoon": 5}
    assert r["rows_current"] == 80                          # the 5 unseen ones left out
    assert g["by_group"]["south | monsoon"]["drift_detected"] is False
    assert g["by_group"]["north | monsoon"]["rows_current"] == 20
    assert "east | monsoon" not in g["by_group"]           # unseen groups are never tested
    assert seen_rows[-1] == 80                              # the main check (run last) saw only matchable rows


def test_summarise_reads_evidently_0_7_23_metrics_with_config():
    """The exact shape printed on our laptop: no tests, method and threshold in config."""
    fake = {"tests": [], "metrics": [
        {"metric_name": "DriftedColumnsCount(drift_share=0.5)", "value": {"count": 1.0, "share": 0.5}},
        {"metric_name": "ValueDrift(column=co2_ppm,method=Wasserstein distance (normed),threshold=0.1)",
         "config": {"type": "evidently:metric_v2:ValueDrift", "column": "co2_ppm",
                    "method": "Wasserstein distance (normed)", "threshold": 0.1}, "value": 1.68},
        {"metric_name": "ValueDrift(column=month,method=Wasserstein distance (normed),threshold=0.1)",
         "config": {"column": "month", "method": "Wasserstein distance (normed)", "threshold": 0.1},
         "value": 0.093}]}
    s = drift_check.summarise(fake, ["co2_ppm", "month"])
    assert s["columns"]["co2_ppm"]["drifted"] is True        # 1.68 >= 0.1
    assert s["columns"]["month"]["drifted"] is False         # 0.093 < 0.1
    assert s["columns"]["co2_ppm"]["method"] == "Wasserstein distance (normed)"


def test_p_value_tests_drift_when_small_distances_when_large():
    assert drift_check.column_drifted("K-S p_value", 0.01, 0.05) is True
    assert drift_check.column_drifted("K-S p_value", 0.30, 0.05) is False
    assert drift_check.column_drifted("Jensen-Shannon distance", 0.2, 0.1) is True
    assert drift_check.column_drifted("PSI", 0.05, 0.1) is False
    assert drift_check.column_drifted("Wasserstein distance (normed)", None, 0.1) is None


# ---------------------------------------------------------------- production source: Loki
def test_drift_check_can_read_the_deployed_apis_records_from_loki(tmp_path, monkeypatch):
    import pandas as pd
    from monitoring import loki
    spec = SimpleNamespace(MONITORED_COLUMNS=["a"],
                           load_reference=lambda: pd.DataFrame({"a": [0.0] * 60}))
    monkeypatch.setattr(drift_check.model_specs, "get", lambda key: spec)
    asked = {}

    def fake_fetch(kind, model, env, hours, limit):
        asked.update(kind=kind, model=model, env=env, hours=hours)
        ok = [{"ts": "t", "model": "m2", "version": "2", "endpoint": "/x", "inputs": {"a": float(i)},
               "output": 1.0, "flags": {}, "latency_ms": 1.0, "status": "ok", "scenario": "drift"}
              for i in range(70)]
        return ok + [dict(ok[0], status="error")]
    monkeypatch.setattr(loki, "fetch", fake_fetch)
    monkeypatch.setattr(drift_check, "run_evidently", lambda ref, cur, html_path=None: {
        "metrics": [{"metric_name": "DriftedColumnsCount", "value": {"count": 1.0, "share": 1.0}}]})

    r = drift_check.check("m2", out_dir=tmp_path, last=60, min_rows=50, source="loki", env="render", hours=6)
    assert asked == {"kind": "prediction", "model": "m2", "env": "render", "hours": 6}
    assert r["rows_current"] == 60 and r["source"] == "Loki (env=render, last 6 h)"
    saved = Path(r["window_file"]).read_text().splitlines()
    assert len(saved) == 60                                   # exactly the window that was judged
    assert json.loads(saved[-1])["inputs"] == {"a": 69.0}      # the newest record, error row left out


# ---------------------------------------------------------------- threshold sensitivity table
def test_threshold_table_counts_verdicts_per_threshold():
    import pandas as pd
    from monitoring import threshold_table as tt
    df = pd.DataFrame([
        {"model": "m3", "scenario": "normal", "seed": 1, "watched_columns": 8, "drift_share": 0.0},
        {"model": "m3", "scenario": "normal", "seed": 2, "watched_columns": 8, "drift_share": 0.125},
        {"model": "m3", "scenario": "drift", "seed": 1, "watched_columns": 8, "drift_share": 0.625},
        {"model": "m3", "scenario": "drift", "seed": 2, "watched_columns": 8, "drift_share": 0.625}])
    table = tt.summary(df)
    normal, drift = table.iloc[0], table.iloc[1]
    assert normal["drift share (lowest to highest)"] == "0% to 12%"
    assert normal["DRIFT at 20%"] == "0 of 2" and drift["DRIFT at 50%"] == "2 of 2"
    assert tt.verdict_is_stable(df) is True
    df.loc[1, "drift_share"] = 0.25                   # a normal batch above 20%: no longer stable
    assert tt.verdict_is_stable(df) is False
    assert tt.summary(df).iloc[0]["DRIFT at 20%"] == "1 of 2"


def test_threshold_table_runs_every_batch_through_the_drift_check(monkeypatch):
    import pandas as pd
    from monitoring import threshold_table as tt
    spec = SimpleNamespace(
        MONITORED_COLUMNS=["a"], load_reference=lambda: pd.DataFrame({"a": [0.0] * 10}),
        scenario_requests=lambda scenario, n, seed=None: [("POST", "/x", {"a": float(seed)})] * n)
    monkeypatch.setattr(tt.model_specs, "get", lambda key: spec)
    monkeypatch.setattr(tt.drift_check, "run_evidently", lambda ref, cur, html_path=None: {
        "metrics": [{"metric_name": "DriftedColumnsCount",
                     "value": {"count": float(cur["a"].iloc[0] > 1), "share": float(cur["a"].iloc[0] > 1)}}]})
    rows = tt.batches("m2", "drift", 20, [1, 2, 3])
    assert [r["drift_share"] for r in rows] == [0.0, 1.0, 1.0]
    assert rows[0]["requests"] == 20 and rows[0]["watched_columns"] == 1


def test_threshold_table_works_for_a_grouped_model_with_its_own_input_table(monkeypatch):
    """The rain case: watched columns are not request fields, and comparison is by group."""
    import pandas as pd
    from monitoring import threshold_table as tt
    ref = pd.DataFrame({"z": [0.0] * 40 + [5.0] * 40, "region": ["north"] * 40 + ["south"] * 40})
    seen = {}

    def fake_evidently(reference, current, html_path=None):
        seen["ref_mean"], seen["cur_cols"] = float(reference["z"].mean()), list(current.columns)
        return {"metrics": [{"metric_name": "DriftedColumnsCount", "value": {"count": 0.0, "share": 0.0}}]}
    spec = SimpleNamespace(
        MONITORED_COLUMNS=["z"], GROUP_COLUMNS=["region"], load_reference=lambda: ref,
        scenario_table=lambda scenario, n, seed: pd.DataFrame({"z": [5.1] * n, "lat": [10.0] * n}),
        prepare_current=lambda df: df.assign(region="south"))          # adds the group column
    monkeypatch.setattr(tt.model_specs, "get", lambda key: spec)
    monkeypatch.setattr(tt.drift_check, "run_evidently", fake_evidently)
    rows = tt.batches("rain", "normal", 30, [1])
    assert seen["ref_mean"] == 5.0            # compared only with the south rows of the reference
    assert seen["cur_cols"] == ["z"] and rows[0]["drift_share"] == 0.0


def test_threshold_table_names_the_lowest_threshold_without_mistakes():
    import pandas as pd
    from monitoring import threshold_table as tt
    df = pd.DataFrame(
        [{"model": "m1", "scenario": "normal", "seed": s, "watched_columns": 4, "drift_share": share}
         for s, share in enumerate([0.0, 0.25, 0.0, 0.25])] +
        [{"model": "m1", "scenario": "drift", "seed": s, "watched_columns": 4, "drift_share": 0.75}
         for s in range(4)])
    errors = tt.errors_by_threshold(df)
    at20, at30 = errors.iloc[0], errors.iloc[1]
    assert at20["false alarms (normal called DRIFT)"] == "2 of 4"      # 25% >= 20%
    assert at30["false alarms (normal called DRIFT)"] == "0 of 4"
    assert at30["missed (drift called no drift)"] == "0 of 4"
    assert tt.lowest_clean_threshold(df) == 0.30
    df.loc[df.scenario == "normal", "drift_share"] = 0.75              # nothing separates them
    assert tt.lowest_clean_threshold(df) is None
