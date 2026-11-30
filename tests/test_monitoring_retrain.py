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


def NEW(key):          # stand-in for data_check.new_data: data newer than the champion's exists
    return {"new_data": True, "champion_version": "2", "note": "data changed"}


def SAME(key):         # the champion was trained on the current data
    return {"new_data": False, "champion_version": "2", "note": "same data"}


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
    row, _ = retrain_trigger.trigger("m3", dry_run=True, out_dir=tmp_path, runner=called.append,
                                     data_checker=NEW)
    assert row["action"] == "dry_run" and called == []


def test_drift_runs_the_retrain_command_and_logs_the_result(tmp_path, fake_spec):
    _drift_result(tmp_path, "m3", True, 0.625)
    row, _ = retrain_trigger.trigger("m3", out_dir=tmp_path, data_checker=NEW)
    assert row["action"] == "retrained" and row["return_code"] == 0
    assert row["decision"] == "retrain_urgent"


def test_a_failed_gate_is_logged_as_failed(tmp_path, fake_spec):
    fake_spec.RETRAIN_COMMAND = [["python", "-c", "import sys; sys.exit(1)"]]
    _drift_result(tmp_path, "m3", True, 0.625)
    row, _ = retrain_trigger.trigger("m3", out_dir=tmp_path, data_checker=NEW)
    assert row["action"] == "failed" and row["return_code"] == 1


def test_without_a_drift_check_only_new_data_can_trigger(tmp_path, fake_spec):
    row, _ = retrain_trigger.trigger("m3", out_dir=tmp_path, data_checker=SAME)
    assert row["decision"] == "nothing" and "no drift check" in row["note"]
    row, _ = retrain_trigger.trigger("m3", dry_run=True, out_dir=tmp_path, data_checker=NEW)
    assert row["decision"] == "retrain_routine" and row["action"] == "dry_run"


def test_python_in_the_command_is_this_venvs_python(fake_spec):
    assert retrain_trigger.commands_for(fake_spec)[0][0] == sys.executable



def test_a_drift_verdict_from_too_few_predictions_is_not_acted_on(tmp_path, fake_spec):
    (tmp_path / "m3").mkdir()
    (tmp_path / "m3" / "drift_latest.json").write_text(json.dumps(
        {"checked_at": "t", "drift_share": 0.875, "drift_detected": True, "window_reliable": False,
         "window_note": "only 65 predictions"}))
    called = []
    row, _ = retrain_trigger.trigger("m3", out_dir=tmp_path, runner=called.append, data_checker=SAME)
    assert row["action"] == "no_action" and row["retraining_needed"] == 0 and called == []
    assert row["decision"] == "nothing"                   # not even an alert-only: the verdict is not trusted
    assert "too few predictions" in row["note"] and "65" in row["note"]


# ---------------------------------------------------------------- the decision table
@pytest.mark.parametrize("drift, new_data, decision", [
    (False, False, "nothing"), (False, True, "retrain_routine"),
    (True, True, "retrain_urgent"), (True, False, "alert_only"),
    (None, None, "nothing"), (None, True, "retrain_routine"),      # not known is treated as "no"
    (True, None, "alert_only")])
def test_the_decision_table(drift, new_data, decision):
    assert retrain_trigger.decide(drift, new_data)[0] == decision


def test_drift_without_new_data_alerts_but_never_retrains(tmp_path, fake_spec):
    _drift_result(tmp_path, "m3", True, 0.625)
    called = []
    row, _ = retrain_trigger.trigger("m3", out_dir=tmp_path, runner=called.append, data_checker=SAME)
    assert row["decision"] == "alert_only" and row["action"] == "no_action" and called == []
    assert row["retraining_needed"] == 0 and "same model" in row["note"]


def test_unknown_data_state_is_never_treated_as_new_data(tmp_path, fake_spec):
    """The real registry is switched off in tests, so the answer is 'unknown'."""
    _drift_result(tmp_path, "m3", True, 0.625)
    called = []
    row, _ = retrain_trigger.trigger("m3", out_dir=tmp_path, runner=called.append)
    assert row["new_data"] == "unknown" and row["decision"] == "alert_only" and called == []
    assert "could not tell whether new data exists" in row["note"]


def test_new_data_without_drift_is_a_routine_retrain(tmp_path, fake_spec):
    _drift_result(tmp_path, "m3", False, 0.0)
    row, _ = retrain_trigger.trigger("m3", out_dir=tmp_path, data_checker=NEW)
    assert row["decision"] == "retrain_routine" and row["action"] == "retrained"
    assert row["retraining_needed"] == 1 and row["champion_version"] == "2"


def test_force_retrains_whatever_the_table_says(tmp_path, fake_spec):
    _drift_result(tmp_path, "m3", False, 0.0)
    row, _ = retrain_trigger.trigger("m3", force=True, out_dir=tmp_path, data_checker=SAME)
    assert row["decision"] == "forced" and row["action"] == "retrained"


def test_every_decision_is_logged_with_its_reason(tmp_path, fake_spec):
    _drift_result(tmp_path, "m3", True, 0.625)
    retrain_trigger.trigger("m3", dry_run=True, out_dir=tmp_path, data_checker=NEW)
    retrain_trigger.trigger("m3", dry_run=True, out_dir=tmp_path, data_checker=SAME)
    rows = _log_rows(tmp_path)
    assert [r["decision"] for r in rows] == ["retrain_urgent", "alert_only"]
    assert [r["new_data"] for r in rows] == ["yes", "no"]
    assert [r["retraining_needed"] for r in rows] == ["1", "0"]


def test_a_log_from_before_the_decision_table_keeps_its_rows(tmp_path, fake_spec):
    old = "ts,model,trigger,drift_checked_at,drift_share,drift_detected,retraining_needed,action,commands,return_code,note\n" \
          "2026-11-28T10:00:00Z,m3,drift,t,0.625,True,1,dry_run,cmd,,would retrain\n"
    (tmp_path / "retraining_log.csv").write_text(old)
    _drift_result(tmp_path, "m3", False, 0.0)
    retrain_trigger.trigger("m3", out_dir=tmp_path, data_checker=SAME)
    rows = _log_rows(tmp_path)
    assert len(rows) == 2 and rows[0]["action"] == "dry_run" and rows[0]["decision"] == ""
    assert rows[1]["decision"] == "nothing"


def test_published_record_carries_numbers_for_the_dashboard(tmp_path, fake_spec, monkeypatch):
    from monitoring import loki
    sent = []
    monkeypatch.setattr(loki, "sending_enabled", lambda: True)
    monkeypatch.setattr(loki, "send_event", lambda kind, env, model, record: sent.append(record))
    monkeypatch.setattr(loki, "flush", lambda timeout: True)
    _drift_result(tmp_path, "m3", True, 0.625)
    row, _ = retrain_trigger.trigger("m3", out_dir=tmp_path, data_checker=SAME)
    retrain_trigger.publish(row, "render")
    assert sent[0]["decision_num"] == 1 and sent[0]["new_data_num"] == 0 and sent[0]["action_num"] == 0


def test_publish_needs_the_loki_settings(tmp_path, fake_spec, monkeypatch):
    for name in ("LOKI_URL", "LOKI_USER", "LOKI_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    _drift_result(tmp_path, "m3", True, 0.625)
    row, _ = retrain_trigger.trigger("m3", dry_run=True, out_dir=tmp_path)
    assert retrain_trigger.publish(row, "render").startswith("NOT PUBLISHED")


def test_the_printed_line_says_no_drift_when_the_check_found_none(tmp_path, fake_spec, monkeypatch, capsys):
    """'no drift' and 'not checked' are different facts and must not print the same."""
    monkeypatch.setattr(retrain_trigger.model_specs, "KEYS", ["m3"])
    _drift_result(tmp_path, "m3", False, 0.0)
    retrain_trigger.main(["--model", "m3", "--dry-run", "--out-dir", str(tmp_path)])
    assert "drift=no " in capsys.readouterr().out
    (tmp_path / "m3" / "drift_latest.json").unlink()
    retrain_trigger.main(["--model", "m3", "--dry-run", "--out-dir", str(tmp_path)])
    assert "drift=not checked" in capsys.readouterr().out


# ---------------------------------------------------------------- one build per data version
def WAITING(key):      # new data, and a challenger built from it is waiting for a person
    return {"new_data": True, "champion_version": "2", "note": "data changed",
            "already_tried": {"version": "3", "status": "pending_approval"}}


def REJECTED(key):     # new data, and the version built from it was turned down
    return {"new_data": True, "champion_version": "2", "note": "data changed",
            "already_tried": {"version": "3", "status": "rejected"}}


def test_a_waiting_challenger_is_not_built_a_second_time(tmp_path, fake_spec):
    _drift_result(tmp_path, "m3", True, 0.625)
    called = []
    row, _ = retrain_trigger.trigger("m3", out_dir=tmp_path, runner=called.append, data_checker=WAITING)
    assert row["decision"] == "awaiting_approval" and row["action"] == "no_action" and called == []
    assert row["retraining_needed"] == 0 and "version 3" in row["note"] and "approve or reject" in row["note"]


def test_a_rejected_or_rolled_back_build_is_not_proposed_again(tmp_path, fake_spec):
    _drift_result(tmp_path, "m3", True, 0.625)
    called = []
    row, _ = retrain_trigger.trigger("m3", out_dir=tmp_path, runner=called.append, data_checker=REJECTED)
    assert row["decision"] == "already_tried" and called == [] and "--force" in row["note"]


def test_a_person_can_still_force_a_retry(tmp_path, fake_spec):
    _drift_result(tmp_path, "m3", True, 0.625)
    row, _ = retrain_trigger.trigger("m3", force=True, out_dir=tmp_path, data_checker=REJECTED)
    assert row["decision"] == "forced" and row["action"] == "retrained"


# ---------------------------------------------------------------- what the GitHub job is told
def _rows(*pairs):
    return [{"model": m, "decision": d, "action": a, "drift_detected": True, "new_data": "yes", "note": "why"}
            for m, d, a in pairs]


def test_only_selected_and_allowed_models_are_handed_to_the_retrain_step(tmp_path, monkeypatch):
    out, page = tmp_path / "out.txt", tmp_path / "page.md"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(page))
    rows = _rows(("m1", "nothing", "no_action"), ("m2", "alert_only", "no_action"),
                 ("m3", "retrain_urgent", "dry_run"), ("rain", "retrain_routine", "dry_run"))
    selected = retrain_trigger.write_for_github(rows, ["m1", "m2", "m3"])
    assert selected == ["m3"]                                   # rain is its owner's to retrain
    assert out.read_text() == "retrain=m3\n"
    assert not page.exists()                                    # the run's page belongs to run_report.py
    assert "| m3 | yes | yes | **retrain urgent** | dry run | why |" in retrain_trigger.as_markdown(rows)


def test_nothing_is_handed_over_when_nothing_was_selected(tmp_path, monkeypatch):
    out = tmp_path / "out.txt"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    rows = _rows(("m3", "awaiting_approval", "no_action"), ("m1", "alert_only", "no_action"))
    assert retrain_trigger.write_for_github(rows, ["m1", "m2", "m3"]) == []
    assert out.read_text() == "retrain=\n"
