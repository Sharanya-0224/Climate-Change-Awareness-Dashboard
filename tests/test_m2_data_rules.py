"""
tests/test_m2_data_rules.py

Two rules for Model 2 when a new edition of the Global Carbon Budget arrives:
a projection is never used as data, and the final exam follows the newest year.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src" / "data", ROOT / "src" / "models"):
    sys.path.insert(0, str(extra))

import build_global_budget as gb  # noqa: E402


def _table(years):
    return pd.DataFrame({"year": years, "atmospheric_growth": [4.0] * len(years)})


def test_the_editions_own_year_is_a_projection_and_is_dropped(capsys):
    """The 2026 edition ends with a 2026 row whose budget imbalance is exactly 0: a forecast."""
    kept = gb.drop_projections(_table([2023, 2024, 2025, 2026]), last_observed=2025)
    assert list(kept["year"]) == [2023, 2024, 2025]
    assert "Dropped projection row(s), not measurements: [2026]" in capsys.readouterr().out


def test_measured_years_are_all_kept_and_nothing_is_reported(capsys):
    kept = gb.drop_projections(_table([2023, 2024, 2025]), last_observed=2025)
    assert list(kept["year"]) == [2023, 2024, 2025] and capsys.readouterr().out == ""


def test_the_script_is_set_to_the_2026_edition_and_its_last_measured_year():
    assert gb.SRC.name == "Global_Carbon_Budget_2026.xlsx" and gb.LAST_OBSERVED_YEAR == 2025
    lock = (ROOT / "dvc.yaml").read_text()
    assert "Global_Carbon_Budget_2026.xlsx" in lock and "Global_Carbon_Budget_2025" not in lock


def test_the_final_exam_follows_the_newest_year_and_the_cutoffs_never_move():
    pytest.importorskip("mlflow")
    import train_m2_co2 as m2
    before = list(m2.EXAMS)
    try:
        assert m2.use_latest_year(pd.DataFrame({"year": range(1960, 2026)})) == (2009, 2025)
        assert m2.EXAMS[:2] == before[:2] and m2.EXAMS[-1] == (2009, 2025)
    finally:
        m2.EXAMS[:] = before
