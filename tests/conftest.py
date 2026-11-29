"""
tests/conftest.py

Shared setup for all tests (pytest loads this file automatically).
- Puts src/ on the import path so tests can import climate_models and quality.
- Loads the sample data once per test session.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SAMPLE = ROOT / "tests" / "sample_data"


def _load(name):
    path = SAMPLE / name
    if not path.exists():
        pytest.skip(f"{path} missing: run python3 tests/make_sample_data.py once and commit the files")
    return pd.read_csv(path)


@pytest.fixture(scope="session")
def m1():
    return _load("m1_emissions.csv").sort_values(["country", "year"]).reset_index(drop=True)


@pytest.fixture(scope="session")
def m2():
    return _load("m2_co2_growth.csv").sort_values("year").reset_index(drop=True)


@pytest.fixture(scope="session")
def m3():
    df = _load("m3_india_temp.csv")
    return df.sort_values(["cell_id", "year", "month"]).reset_index(drop=True)


@pytest.fixture(autouse=True)
def _tests_never_use_real_monitoring_services(monkeypatch):
    """If the terminal has the real Grafana Cloud settings (LOKI_URL, tokens), the tests
    would send their made-up predictions to the real Loki. Remove the settings for every
    test; tests that need them set their own (pointing at a fake server)."""
    for name in ("LOKI_URL", "LOKI_USER", "LOKI_TOKEN", "LOKI_READ_TOKEN", "METRICS_TOKEN", "APP_ENV"):
        monkeypatch.delenv(name, raising=False)

    # the retraining loop asks the MLflow registry which data the champion was trained on.
    # Tests must not reach the real registry: any test that needs an answer passes its own.
    def _no_registry():
        raise RuntimeError("tests do not use the real MLflow registry")
    try:
        from monitoring import data_check
        monkeypatch.setattr(data_check, "_client", _no_registry)
    except ImportError:
        pass
