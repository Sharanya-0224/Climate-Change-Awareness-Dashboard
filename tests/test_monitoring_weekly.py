"""
tests/test_monitoring_weekly.py

Phase 3, retraining loop step 1: the scheduled drift check (weekly_monitor.py).
Loki and Evidently are replaced by stand-ins: these tests check the decisions,
and never reach a real service.
"""
import json
from types import SimpleNamespace

import pytest

from monitoring import drift_check, weekly_monitor


def _result(key, detected, share=0.0, rows=1000):
    return {"model": key, "drift_detected": detected, "drift_share": share, "drifted_columns": 5 if detected else 0,
            "monitored_columns": list("abcdefgh"), "rows_current": rows, "checked_at": "2026-11-30T03:17:00Z",
            "report_html": f"out/{key}/drift.html",
            "columns": {"co2_ppm": {"drifted": detected}, "lat": {"drifted": False}}}


@pytest.fixture
def stand_ins(monkeypatch):
    """Every model has its training data, Loki answers, and nothing is sent anywhere."""
    monkeypatch.setattr(weekly_monitor.model_specs, "get",
                        lambda key: SimpleNamespace(load_reference=lambda: "reference"))
    monkeypatch.setattr(weekly_monitor, "loki_problem", lambda env: None)
    sent = []
    monkeypatch.setattr(drift_check, "publish",
                        lambda result, env: sent.append(result["model"]) or "published to Grafana Cloud")
    return sent


def test_the_four_results(stand_ins, monkeypatch, tmp_path):
    def check(key, **kw):
        assert kw["source"] == "loki" and kw["env"] == "render"       # always the deployed API
        if key == "m1":
            return _result(key, False)
        if key == "m2":
            raise SystemExit("only 12 'm2' predictions to check; need at least 500")
        if key == "m3":
            return _result(key, True, 0.625)
        raise RuntimeError("boom")
    monkeypatch.setattr(drift_check, "check", check)
    summary = weekly_monitor.run(["m1", "m2", "m3", "rain"], out_dir=tmp_path, publish=True)
    got = {r["model"]: r["result"] for r in summary["results"]}
    assert got == {"m1": "no_drift", "m2": "not_checked", "m3": "drift", "rain": "error"}
    assert stand_ins == ["m1", "m3"]                 # only real verdicts are published
    saved = json.loads((tmp_path / "weekly_summary.json").read_text())
    assert [r["model"] for r in saved["results"]] == ["m1", "m2", "m3", "rain"]
    m3 = saved["results"][2]
    assert m3["drift_share"] == 0.625 and m3["rows_checked"] == 1000 and m3["note"] == "co2_ppm"


def test_nothing_is_published_unless_asked(stand_ins, monkeypatch, tmp_path):
    monkeypatch.setattr(drift_check, "check", lambda key, **kw: _result(key, True, 0.5))
    weekly_monitor.run(["m3"], out_dir=tmp_path)
    assert stand_ins == []


def test_missing_training_data_is_an_error_for_that_model_only(stand_ins, monkeypatch, tmp_path):
    def get(key):
        def load():
            if key == "m3":
                raise SystemExit("data/model_ready/m3_india_temp.csv not found. Run `dvc pull` first")
            return "reference"
        return SimpleNamespace(load_reference=load)
    monkeypatch.setattr(weekly_monitor.model_specs, "get", get)
    monkeypatch.setattr(drift_check, "check", lambda key, **kw: _result(key, False))
    summary = weekly_monitor.run(["m1", "m3"], out_dir=tmp_path)
    assert [r["result"] for r in summary["results"]] == ["no_drift", "error"]
    assert "dvc pull" in summary["results"][1]["note"]


def test_a_refused_token_is_reported_for_every_model_without_checking(stand_ins, monkeypatch, tmp_path):
    monkeypatch.setattr(weekly_monitor, "loki_problem", lambda env: "Loki refused the read (HTTP 401)")
    monkeypatch.setattr(drift_check, "check", lambda key, **kw: pytest.fail("must not be called"))
    summary = weekly_monitor.run(["m1", "m2"], out_dir=tmp_path)
    assert all(r["result"] == "error" and "401" in r["note"] for r in summary["results"])


def test_a_result_that_could_not_be_published_is_an_error(stand_ins, monkeypatch, tmp_path):
    monkeypatch.setattr(drift_check, "check", lambda key, **kw: _result(key, True, 0.5))
    monkeypatch.setattr(drift_check, "publish", lambda result, env: "NOT PUBLISHED: Loki did not accept the result")
    summary = weekly_monitor.run(["m3"], out_dir=tmp_path, publish=True)
    assert summary["results"][0]["result"] == "error"       # drift nobody would hear about


def test_exit_code_red_only_when_something_is_broken(stand_ins, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(drift_check, "check", lambda key, **kw: _result(key, True, 0.5))
    assert weekly_monitor.main(["--models", "m3", "--out-dir", str(tmp_path)]) == 0      # drift is a finding
    assert "DRIFT" in capsys.readouterr().out
    monkeypatch.setattr(drift_check, "check", lambda key, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    assert weekly_monitor.main(["--models", "m3", "--out-dir", str(tmp_path)]) == 1
    assert weekly_monitor.main(["--models", "m9", "--out-dir", str(tmp_path)]) == 2


def test_summary_is_written_for_github(stand_ins, monkeypatch, tmp_path):
    monkeypatch.setattr(drift_check, "check", lambda key, **kw: _result(key, False))
    page = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(page))
    weekly_monitor.main(["--models", "m1,m2", "--out-dir", str(tmp_path)])
    text = page.read_text()
    assert "| m1 | no drift | 0 of 8 (0%) | 1000 |" in text and "| m2 |" in text


# ---------------------------------------------------------------- a model's own minimum
def test_a_model_can_demand_more_predictions(monkeypatch):
    assert drift_check.min_rows_for(SimpleNamespace()) == 500
    assert drift_check.min_rows_for(SimpleNamespace(MIN_ROWS=1000)) == 1000


def test_the_workflow_file_is_valid_and_reads_only_secrets():
    yaml = pytest.importorskip("yaml")
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / ".github" / "workflows" / "monitor.yml").read_text()
    flow = yaml.safe_load(text)
    triggers = flow[True] if True in flow else flow["on"]          # YAML reads the word "on" as True
    assert "schedule" in triggers and "workflow_dispatch" in triggers
    env = flow["jobs"]["drift"]["env"]
    for name in ("LOKI_URL", "LOKI_USER", "LOKI_READ_TOKEN", "LOKI_TOKEN"):
        assert env[name] == "${{ secrets." + name + " }}"            # never a value typed into the file
    assert "glc_" not in text                                        # Grafana tokens start with glc_
    steps = {step.get("name"): step for step in flow["jobs"]["drift"]["steps"]}
    retrain = steps["Retrain the models the decision selected"]
    assert "steps.decide.outputs.retrain != ''" in retrain["if"]     # only when the table selected a model
    assert "--force" not in retrain["run"]                           # the scheduled path never forces
    assert env["CI_RETRAIN_MODELS"] == "m1,m2,m3"                    # rain is retrained by its owner
    assert "approve" not in text.replace("approves", "")             # this job never promotes a model
