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
    r = drift_check.check("m2", out_dir=tmp_path / "reports")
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
