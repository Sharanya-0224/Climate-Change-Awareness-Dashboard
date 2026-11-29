"""
tests/test_monitoring_retrain.py

Phase 3 step A6: the retraining trigger.
"""
import json
import sys
from types import SimpleNamespace

import pytest

from monitoring import retrain_trigger


# ---------------------------------------------------------------- retraining trigger
def _drift_result(folder, key, detected, share):
    (folder / key).mkdir(parents=True, exist_ok=True)
    (folder / key / "drift_latest.json").write_text(json.dumps(
        {"checked_at": "2026-11-27T10:00:00Z", "drift_share": share, "drift_detected": detected}))


@pytest.fixture
def fake_spec(monkeypatch):
    spec = SimpleNamespace(RETRAIN_COMMAND=[["python", "-c", "print('retraining')"]])
    monkeypatch.setattr(retrain_trigger.model_specs, "get", lambda key: spec)
    return spec


def _log_rows(folder):
    import csv
    with open(folder / "retraining_log.csv") as f:
        return list(csv.DictReader(f))


def test_no_drift_means_no_retraining(tmp_path, fake_spec):
    _drift_result(tmp_path, "m3", False, 0.125)
    row, problem = retrain_trigger.trigger("m3", out_dir=tmp_path)
    assert problem is None and row["action"] == "no_action"
    assert _log_rows(tmp_path)[0]["action"] == "no_action"


def test_dry_run_runs_nothing(tmp_path, fake_spec):
    _drift_result(tmp_path, "m3", True, 0.625)
    called = []
    row, _ = retrain_trigger.trigger("m3", dry_run=True, out_dir=tmp_path, runner=called.append)
    assert row["action"] == "dry_run" and called == []


def test_drift_runs_the_retrain_command_and_logs_the_result(tmp_path, fake_spec):
    _drift_result(tmp_path, "m3", True, 0.625)
    row, _ = retrain_trigger.trigger("m3", out_dir=tmp_path)
    assert row["action"] == "retrained" and row["return_code"] == 0


def test_a_failed_gate_is_logged_as_failed(tmp_path, fake_spec):
    fake_spec.RETRAIN_COMMAND = [["python", "-c", "import sys; sys.exit(1)"]]
    _drift_result(tmp_path, "m3", True, 0.625)
    row, _ = retrain_trigger.trigger("m3", out_dir=tmp_path)
    assert row["action"] == "failed" and row["return_code"] == 1


def test_no_drift_result_means_nothing_to_decide(tmp_path, fake_spec):
    row, problem = retrain_trigger.trigger("m3", out_dir=tmp_path)
    assert row is None and "drift_check.py" in problem


def test_python_in_the_command_is_this_venvs_python(fake_spec):
    assert retrain_trigger.commands_for(fake_spec)[0][0] == sys.executable



def test_a_drift_verdict_from_too_few_predictions_is_not_acted_on(tmp_path, fake_spec):
    (tmp_path / "m3").mkdir()
    (tmp_path / "m3" / "drift_latest.json").write_text(json.dumps(
        {"checked_at": "t", "drift_share": 0.875, "drift_detected": True, "window_reliable": False,
         "window_note": "only 65 predictions"}))
    called = []
    row, _ = retrain_trigger.trigger("m3", out_dir=tmp_path, runner=called.append)
    assert row["action"] == "no_action" and row["retraining_needed"] == 0 and called == []
    assert "too few predictions" in row["note"] and "65" in row["note"]


def test_retraining_needed_follows_the_drift_verdict(tmp_path, fake_spec):
    _drift_result(tmp_path, "m3", True, 0.625)
    assert retrain_trigger.trigger("m3", dry_run=True, out_dir=tmp_path)[0]["retraining_needed"] == 1
    _drift_result(tmp_path, "m3", False, 0.0)
    assert retrain_trigger.trigger("m3", dry_run=True, out_dir=tmp_path)[0]["retraining_needed"] == 0
    assert [r["retraining_needed"] for r in _log_rows(tmp_path)] == ["1", "0"]


def test_publish_needs_the_loki_settings(tmp_path, fake_spec, monkeypatch):
    for name in ("LOKI_URL", "LOKI_USER", "LOKI_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    _drift_result(tmp_path, "m3", True, 0.625)
    row, _ = retrain_trigger.trigger("m3", dry_run=True, out_dir=tmp_path)
    assert retrain_trigger.publish(row, "render").startswith("NOT PUBLISHED")
