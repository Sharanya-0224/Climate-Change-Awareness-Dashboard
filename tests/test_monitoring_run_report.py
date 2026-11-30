"""
tests/test_monitoring_run_report.py

The readable report of a pipeline run. The registry is a stand-in; the exam and gate
files are the ones committed in reports/ (written by the last real retraining).
"""
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("yaml")
from monitoring import run_report  # noqa: E402

NAME = "m3_india_temperature"


class Registry:
    """Versions 1-4 of Model 3: 2 serves, 3 was rejected, 4 is the waiting challenger."""

    def __init__(self):
        self.aliases = {"champion": "2", "challenger": "4"}
        self.tags = {
            "1": {"gates": "all passed", "promotion_status": "replaced", "data_md5": "aaaaaaaaaa11"},
            "2": {"gates": "all passed", "champion_model": "linear_co2", "final_exam_skill_pct": "12.53",
                  "data_md5": "df552674d2e4799f"},
            "3": {"gates": "all passed", "promotion_status": "rejected", "rejected_by": "sara23chhabra",
                  "rejected_at": "2026-11-30T07:40:00Z", "rejection_reason": "built on a laptop | while testing",
                  "rebuild_allowed": "true", "data_md5": "904b8c6953de7444"},
            "4": {"gates": "all passed", "promotion_status": "pending_approval", "compared_with_version": "2",
                  "comparison_note": "vs v2: same recipe, newer data", "champion_model": "linear_co2",
                  "training_years": "1951-2025", "final_exam_skill_pct": "11.83", "data_md5": "904b8c6953de7444"}}

    def get_model_version_by_alias(self, name, alias):
        if alias not in self.aliases:
            raise RuntimeError("RESOURCE_DOES_NOT_EXIST: alias not found")
        return SimpleNamespace(version=self.aliases[alias], run_id="r")

    def get_model_version(self, name, version):
        if str(version) not in self.tags:
            raise RuntimeError("RESOURCE_DOES_NOT_EXIST: version")
        return SimpleNamespace(tags=self.tags[str(version)])

    def search_model_versions(self, query):
        return [SimpleNamespace(version=v) for v in self.tags]


@pytest.fixture
def lock(tmp_path, monkeypatch):
    path = tmp_path / "dvc.lock"
    path.write_text("schema: '2.0'\nstages:\n  features_m3:\n    cmd: x\n    outs:\n"
                    "    - path: data/model_ready/m3_india_temp.csv\n      hash: md5\n"
                    "      md5: 904b8c6953de7444\n      size: 5\n")
    monkeypatch.setattr(run_report.data_check, "LOCK", path)
    real = run_report.data_check.new_data
    monkeypatch.setattr(run_report.data_check, "new_data", lambda key, client=None: real(key, client, path))
    return path


def test_fingerprints_explain_the_new_data_answer(lock):
    text = "\n".join(run_report.data_section(["m3"], Registry()))
    assert "| m3 | 2 | df552674d2 | 904b8c6953 | **yes** | version 4 (pending approval) |" in text


def test_retraining_section_names_every_recipe_and_says_what_was_chosen():
    text = "\n".join(run_report.retrain_section("m3", Registry()))
    for recipe in ("baseline_zero", "natural_only", "linear_cum_emissions", "hybrid_regional_gbm"):
        assert recipe in text
    assert "**linear_co2** (chosen)" in text
    assert "exam 2011-2025" in text                              # the final exam includes the new year
    assert "same recipe trained on newer data" in text           # nothing about the method changed
    assert "4.4 Quality gates: 9 of 9 passed" in text and "not_worse_than_champion" in text
    assert "4.3 Report card of the serving champion (version 2) on 2025" in text
    assert "4.5 Registered: version 4 as CHALLENGER" in text and "still version 2" in text
    order = [text.index(part) for part in ("4.1 ", "4.2 ", "4.3 ", "4.4 ", "4.5 ")]
    assert order == sorted(order)                                # shown in the order the work happens


def test_history_shows_every_version_and_who_decided():
    text = "\n".join(run_report.history_section(["m3"], Registry()))
    rows = [line for line in text.splitlines() if line.startswith("| ") and line[2].isdigit()]
    assert [r.split("|")[1].strip() for r in rows] == ["4", "3", "2", "1"]          # newest first
    assert "**challenger**" in rows[0] and "1951-2025" in rows[0] and "pending approval" in rows[0]
    assert "rejected" in rows[1] and run_report.promotion.shown_name("sara23chhabra") in rows[1] and "2026-11-30 07:40" in rows[1]
    assert "built on a laptop / while testing" in rows[1]        # a | in a reason cannot break the table
    assert "**champion**" in rows[2]


def test_one_broken_section_does_not_hide_the_others(lock):
    class Down:
        def __getattr__(self, name):
            raise ConnectionError("registry unreachable")
    text = run_report.build(["m3"], ["m3"], Down())
    assert "# Pipeline run, step by step" in text
    assert "4.1 The recipes" in text and "4.4 Quality gates" in text   # from files: still shown
    assert "not available" in text                               # registry parts say so


def test_models_retrained_in_this_run_come_from_its_log(tmp_path):
    (tmp_path / "retraining_log.csv").write_text(
        "ts,model,action\nt,m1,no_action\nt,m3,dry_run\nt,m3,retrained\nt,rain,no_action\n")
    assert run_report.retrained_in_this_run(tmp_path) == ["m3"]
    assert run_report.retrained_in_this_run(tmp_path / "nowhere") == []


def test_main_writes_the_report_file_and_the_github_page(tmp_path, monkeypatch, lock):
    registry = Registry()
    monkeypatch.setattr(run_report.promotion, "_client", lambda: registry)
    monkeypatch.setattr(run_report.data_check, "_client", lambda: registry)
    page = tmp_path / "page.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(page))
    assert run_report.main(["--out-dir", str(tmp_path), "--models", "m3", "--retrained", "m3"]) == 0
    assert (tmp_path / "run_report.md").read_text() == page.read_text()
    assert "Version history" in page.read_text()


# ---------------------------------------------------------------- the page follows the pipeline's order
def _run_files(folder, retrained):
    (folder / "weekly_summary.json").write_text(json.dumps({
        "ran_at": "2026-11-30T08:00:00Z", "env": "render", "hours": 168, "published": True, "results": [
            {"model": "m3", "result": "drift", "drift_share": 0.625, "drifted_columns": 5, "monitored_columns": 8,
             "rows_checked": 1000, "published": True, "note": "co2_ppm, nino_lag1"}]}))
    log = ("ts,model,drift_detected,new_data,decision,action,note\n"
           "t,m3,True,yes,retrain_urgent,dry_run,inputs drifted and data newer than the champion's exists; "
           "would retrain, nothing was run\n")
    if retrained:
        log += "t,m3,True,yes,retrain_urgent,retrained,gates passed: new version registered\n"
    (folder / "retraining_log.csv").write_text(log)


def test_the_page_has_every_step_in_order_when_a_model_was_retrained(tmp_path, lock):
    _run_files(tmp_path, retrained=True)
    text = run_report.build(["m3"], run_report.retrained_in_this_run(tmp_path), Registry(), tmp_path)
    marks = ["## Step 1 · Do the live inputs", "## Step 2 · Has new data arrived", "## Step 3 · Decision",
             "## Step 4 · Retraining", "4.1 The recipes", "4.5 Registered: version 4",
             "## Step 5 · What happens next", "## Version history"]
    places = [text.index(m) for m in marks]
    assert places == sorted(places)
    assert "| m3 | 1000 | 5 of 8 (62.5%) | **DRIFT** | co2_ppm, nino_lag1 |" in text          # step 1
    assert "| m3 | yes | yes | **retrain urgent** |" in text                                  # step 3
    assert "would retrain, nothing was run" not in text                                       # the decision, not the dry run
    assert "m3: version 4 is waiting" in text and "still serves version 2" in text            # step 5
    assert "Promote a model" in text


def test_when_nothing_was_retrained_the_page_says_so_and_shows_the_waiting_build(tmp_path, lock):
    _run_files(tmp_path, retrained=False)
    text = run_report.build(["m3"], run_report.retrained_in_this_run(tmp_path), Registry(), tmp_path)
    assert "No model was retrained in this run" in text
    assert "the retraining behind waiting version 4 (results saved in the repository)" in text
    assert "4.1 The recipes" in text


def test_a_run_without_a_drift_result_still_produces_a_page(tmp_path, lock):
    text = run_report.build(["m3"], [], Registry(), tmp_path)
    assert "The drift check did not produce a result" in text and "No decision was recorded" in text
