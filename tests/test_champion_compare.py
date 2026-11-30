"""
tests/test_champion_compare.py

Retraining loop step 3: compare a retrained model with the serving champion.
The registry is a stand-in; the exam tables are the ones committed in reports/models.
"""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from climate_models.m3_model import INPUT_COLS, MODELS, TARGET, M3Model
from quality import gates as G



@pytest.fixture
def cc():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))
    import champion_compare
    return champion_compare


class FakeRegistry:
    def __init__(self, tags, years="1951-2024", version="2"):
        self.tags, self.years, self.version = tags, years, version

    def get_model_version_by_alias(self, name, alias):
        assert alias == "champion"
        return SimpleNamespace(version=self.version, run_id="run1")

    def get_model_version(self, name, version):
        return SimpleNamespace(tags=self.tags)

    def get_run(self, run_id):
        return SimpleNamespace(data=SimpleNamespace(params={"years": self.years}))


def _reports(tmp_path, key, champion, rows):
    folder = tmp_path / key
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text(json.dumps({"champion": champion}))
    (folder / "comparison.csv").write_text("model,exam,skill_vs_zero_pct\n" + "\n".join(rows) + "\n")
    return tmp_path


# ---------------------------------------------------------------- the gate
def test_same_recipe_passes_and_says_so():
    g = G.not_worse_than_champion("linear_co2", 4.26, "linear_co2", 4.26)
    assert g["passed"] and "same recipe, newer data" in g["detail"]


def test_a_worse_recipe_is_refused():
    assert not G.not_worse_than_champion("natural_only", 0.2, "linear_co2", 4.3)["passed"]
    assert G.not_worse_than_champion("regional", 9.9, "linear_co2", 4.3)["passed"]


def test_a_serving_recipe_missing_from_the_exams_cannot_pass():
    g = G.not_worse_than_champion("linear_co2", 4.3, "old_recipe", None)
    assert not g["passed"] and "cannot be compared" in g["detail"]


# ---------------------------------------------------------------- reading the registry
def test_serving_champion_is_read_from_the_registry(cc):
    c = cc.serving_champion("m3", FakeRegistry({"champion_model": "linear_co2", "final_exam_skill_pct": "12.53",
                                                "data_md5": "abc"}))
    assert c["version"] == "2" and c["recipe"] == "linear_co2" and c["trained_through"] == 2024
    assert c["final_exam_skill_pct"] == 12.53 and c["name"] == "m3_india_temperature"


# ---------------------------------------------------------------- recipe comparison
def test_recipe_comparison_averages_the_exams(cc, tmp_path):
    reports = _reports(tmp_path, "m3", "linear_co2",
                       ["linear_co2,1990,2.0", "linear_co2,2000,4.0", "linear_co2,2010,12.0",
                        "natural_only,1990,0.0", "natural_only,2000,1.0", "natural_only,2010,2.0"])
    r = cc.recipe_comparison("m3", "linear_co2", reports)
    assert r["candidate_avg_exam_skill_pct"] == pytest.approx(6.0) and r["same_recipe"] and r["gate"]["passed"]
    r = cc.recipe_comparison("m3", "natural_only", reports)      # serving recipe is the weaker one
    assert r["serving_avg_exam_skill_pct"] == pytest.approx(1.0) and r["gate"]["passed"]


def test_recipe_comparison_refuses_a_step_backwards(cc, tmp_path):
    reports = _reports(tmp_path, "m3", "natural_only",
                       ["linear_co2,2010,12.0", "natural_only,2010,2.0"])
    assert not cc.recipe_comparison("m3", "linear_co2", reports)["gate"]["passed"]


def test_the_committed_exam_tables_can_be_read_for_every_model(cc):
    for key in ("m1", "m2", "m3"):
        skills = cc.exam_skills(key)
        assert skills and all(np.isfinite(v) for v in skills.values())
    # the average must agree with what the training script itself wrote in summary.json
    # (no fixed number here: these files are rewritten by every retraining)
    summary = json.loads((cc.REPORT_DIR / "m3" / "summary.json").read_text())
    for recipe, average in summary["average_skill_vs_zero"].items():
        assert cc.exam_skills("m3")[recipe] == pytest.approx(average, abs=1e-6)


# ---------------------------------------------------------------- report card
def test_report_card_scores_only_years_after_training(cc, m3):
    trained_through = 2020
    train = m3[m3.year <= trained_through]
    model = M3Model(**MODELS["linear_co2"]).fit(train[INPUT_COLS], train[TARGET])
    card = cc.m3_report_card(model, m3, trained_through)
    new = m3[m3.year > trained_through]
    assert card["available"] and card["years"] == [2021, 2022, 2023, 2024] and card["rows"] == len(new)
    pred = model.predict(new[INPUT_COLS])
    rmse = np.sqrt(np.mean((new[TARGET] - pred) ** 2))
    assert card["skill_vs_zero_pct"] == pytest.approx((1 - rmse / np.sqrt(np.mean(new[TARGET] ** 2))) * 100)
    assert card["bias_degC"] == pytest.approx(float(np.mean(pred - new[TARGET])))
    assert "indicative" in card["note"]                      # 4 years is a small test, and it says so


def test_report_card_with_no_new_years_says_so_and_needs_no_model(cc, m3):
    card = cc.m3_report_card(None, m3, 2024)
    assert card["available"] is False and "nothing unseen" in card["note"]


def test_no_report_card_for_the_other_models_yet(cc):
    assert cc.report_card("m1", {"trained_through": 2022})["available"] is False
