"""
tests/test_monitoring_climate.py

Tests for the climate models' monitoring details (monitoring/models/climate.py):
reference tables, simulated requests, retrain commands, and (with Evidently,
on the laptop) that normal traffic shows no drift and drifted traffic does.
Uses tests/sample_data, like the other tests.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from api import limits as L
from api.schemas import CO2GrowthRequest, CountryEmissionsRequest, IndiaTemperatureRequest
from climate_models.m3_model import co2_forcing_from_ppm
from monitoring.models import climate
from monitoring import models as model_specs

SAMPLE = Path(__file__).resolve().parent / "sample_data"
SCHEMA = {"m1": CountryEmissionsRequest, "m2": CO2GrowthRequest, "m3": IndiaTemperatureRequest}
KEYS = ["m1", "m2", "m3"]


@pytest.fixture(autouse=True)
def sample_data(monkeypatch):
    if not all((SAMPLE / f).exists() for f in climate.FILES.values()):
        pytest.skip("tests/sample_data missing: run python3 tests/make_sample_data.py once")
    monkeypatch.setenv("MONITORING_DATA_DIR", str(SAMPLE))


def _as_table(key, requests):
    return pd.DataFrame([body for _, _, body in requests])[model_specs.get(key).MONITORED_COLUMNS]


@pytest.mark.parametrize("key", KEYS)
def test_reference_has_exactly_the_watched_columns_and_no_gaps(key):
    spec = model_specs.get(key)
    ref = spec.load_reference()
    assert list(ref.columns) == spec.MONITORED_COLUMNS
    assert 0 < len(ref) <= climate.MAX_REFERENCE_ROWS
    assert not ref.isna().any().any()


def test_m3_reference_turns_forcing_back_into_ppm():
    ppm = np.array([280.0, 350.0, 424.61])
    assert np.allclose(climate.ppm_from_forcing(co2_forcing_from_ppm(ppm)), ppm)
    ref = climate.m3_reference()
    assert ref.co2_ppm.between(280, L.TRAINED_CO2_PPM_MAX + 1).all()


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("scenario", ["normal", "drift"])
def test_every_simulated_request_is_one_the_api_accepts(key, scenario):
    requests = model_specs.get(key).scenario_requests(scenario, 50, seed=1)
    assert len(requests) == 50
    for method, path, body in requests:
        assert method == "POST" and path.startswith("/predict/")
        SCHEMA[key](**body)                # raises if the API would reject it


@pytest.mark.parametrize("key", KEYS)
def test_same_seed_gives_the_same_requests(key):
    spec = model_specs.get(key)
    assert spec.scenario_requests("drift", 20, seed=7) == spec.scenario_requests("drift", 20, seed=7)


def test_drift_requests_really_are_outside_the_training_data():
    m3 = _as_table("m3", climate.MODELS["m3"].scenario_requests("drift", 100, seed=1))
    assert (m3.co2_ppm >= 450).all() and climate.m3_reference().co2_ppm.max() < 450
    m2 = _as_table("m2", climate.MODELS["m2"].scenario_requests("drift", 100, seed=1))
    assert m2.total_emissions_gtc.min() > climate.m2_reference().total_emissions_gtc.max()
    m1 = _as_table("m1", climate.MODELS["m1"].scenario_requests("drift", 100, seed=1))
    assert m1.years_ahead.min() > climate.m1_reference().years_ahead.max()


def test_unknown_scenario_is_refused():
    with pytest.raises(ValueError):
        climate.MODELS["m2"].scenario_requests("chaos", 5)


@pytest.mark.parametrize("key", KEYS)
def test_retraining_ends_with_the_gated_registration(key):
    cmds = climate.MODELS[key].RETRAIN_COMMAND
    assert cmds[-1][-2:] == ["src/models/register_champions.py", key]
    assert Path(cmds[0][1]).name.startswith(f"train_{key}_")


@pytest.mark.parametrize("key", KEYS)
def test_evidently_says_normal_is_normal_and_drift_is_drift(key):
    pytest.importorskip("evidently")
    from monitoring import drift_check
    spec = model_specs.get(key)
    ref = spec.load_reference().astype(float)
    normal = _as_table(key, spec.scenario_requests("normal", 200, seed=3)).astype(float)
    drift = _as_table(key, spec.scenario_requests("drift", 200, seed=3)).astype(float)
    s_normal = drift_check.summarise(drift_check.run_evidently(ref, normal), spec.MONITORED_COLUMNS)
    s_drift = drift_check.summarise(drift_check.run_evidently(ref, drift), spec.MONITORED_COLUMNS)
    assert not drift_check.decide(s_normal["drift_share"]), s_normal
    assert drift_check.decide(s_drift["drift_share"]), s_drift
