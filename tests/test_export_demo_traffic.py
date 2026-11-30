"""
tests/test_export_demo_traffic.py

The website's demo buttons replay files made by export_demo_traffic.py.
Uses tests/sample_data, so it checks the method, not the real traffic.
"""
import json
from pathlib import Path

import pytest

from monitoring import export_demo_traffic as E
from monitoring import models as model_specs

SAMPLE = Path(__file__).resolve().parent / "sample_data"


@pytest.fixture(autouse=True)
def sample_data(monkeypatch):
    if not (SAMPLE / "m3_india_temp.csv").exists():
        pytest.skip("tests/sample_data missing")
    monkeypatch.setenv("MONITORING_DATA_DIR", str(SAMPLE))


@pytest.mark.parametrize("key,path", [("m1", "/predict/country_emissions"),
                                      ("m2", "/predict/co2_growth"),
                                      ("m3", "/predict/india_temperature")])
def test_one_endpoint_and_the_asked_number_of_requests(key, path):
    for scenario in E.SCENARIOS:
        c = E.build(key, scenario, n=50)
        assert c["path"] == path and c["method"] == "POST"
        assert c["count"] == len(c["requests"]) == 50
        assert c["scenario"] == scenario


def test_same_requests_as_simulate_py():
    """The button must send what simulate.py sends, for the same seed."""
    c = E.build("m3", "normal", n=20, seed=7)
    expected = [body for _, _, body in model_specs.get("m3").scenario_requests("normal", 20, 7)]
    assert c["requests"] == expected


def test_fixed_seeds_give_the_same_file_twice():
    assert E.build("m2", "drift", n=30) == E.build("m2", "drift", n=30)


def test_drift_requests_differ_from_normal_ones():
    normal = E.build("m3", "normal", n=200)["requests"]
    drift = E.build("m3", "drift", n=200)["requests"]
    assert max(r["co2_ppm"] for r in normal) < 450 <= min(r["co2_ppm"] for r in drift)


def test_writes_six_files(tmp_path):
    assert E.main(["--n", "10", "--out-dir", str(tmp_path)]) == 0
    names = sorted(p.name for p in tmp_path.glob("*.json"))
    assert names == sorted(f"{k}_{s}.json" for k in E.KEYS for s in E.SCENARIOS)
    assert json.loads((tmp_path / "m1_drift.json").read_text())["count"] == 10


def test_unknown_model_is_refused(tmp_path):
    assert E.main(["--models", "rain", "--out-dir", str(tmp_path)]) == 2
    assert not list(tmp_path.glob("*.json"))
