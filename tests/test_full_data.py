"""
tests/test_full_data.py

The same cleanliness checks as test_data.py, but on the FULL model-ready tables.
They run on your computer (where DVC has the data) and are skipped automatically
on GitHub Actions (where the big files do not exist).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from climate_models.m3_model import INPUT_COLS, TARGET

READY = Path(__file__).resolve().parents[1] / "data" / "model_ready"


@pytest.fixture(scope="module")
def full_m3():
    path = READY / "m3_india_temp.csv"
    if not path.exists():
        pytest.skip("full data not available here (expected on GitHub Actions)")
    return pd.read_csv(path, usecols=INPUT_COLS + [TARGET])


@pytest.fixture(scope="module")
def full_m2():
    path = READY / "m2_co2_growth.csv"
    if not path.exists():
        pytest.skip("full data not available here (expected on GitHub Actions)")
    return pd.read_csv(path)


def test_full_m3_no_missing_values(full_m3):
    assert full_m3.isna().sum().sum() == 0


def test_full_m3_no_duplicate_square_months(full_m3):
    assert not full_m3.duplicated(["cell_id", "year", "month"]).any()


def test_full_m3_every_square_has_enough_months(full_m3):
    """Squares with more than 30% missing months were dropped, so each kept square has at least 70%."""
    counted = full_m3[full_m3["year"].between(1951, 2024)]     # the rule is counted over 1951-2024 only
    months_per_square = counted.groupby("cell_id").size()
    assert (months_per_square >= 0.7 * 888).all(), months_per_square.min()


def test_full_m3_always_has_the_same_344_squares(full_m3):
    """The squares are chosen on 1951-2024 coverage, so a new year of data cannot change the set."""
    assert full_m3["cell_id"].nunique() == 344
    assert not {"35.5_78.5", "36.5_75.5"} & set(full_m3["cell_id"])


def test_full_m3_years_start_1951_and_have_no_gap(full_m3):
    """The last year grows when new data arrives (2024, then 2025, ...); no year may be missing."""
    years = sorted(full_m3["year"].unique())
    assert years[0] == 1951 and years[-1] >= 2024
    assert years == list(range(1951, years[-1] + 1))


def test_full_m3_anomalies_plausible(full_m3):
    assert full_m3[TARGET].abs().max() < 15


def test_full_m2_clean_and_consecutive(full_m2):
    assert full_m2.isna().sum().sum() == 0
    assert np.all(np.diff(full_m2["year"].to_numpy()) == 1)
