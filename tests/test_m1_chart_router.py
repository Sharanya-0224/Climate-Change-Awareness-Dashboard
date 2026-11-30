"""
tests/test_m1_chart_router.py

POST /m1/path through the real app (FastAPI test client): answers, uses the
same input limits, and does NOT write to the prediction log.
"""
import os

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
os.environ["API_SKIP_MODEL_LOAD"] = "1"       # never contact the registry during tests

from fastapi.testclient import TestClient

from api import model_store
from api.main import app
from climate_models.m1_model import M1GrowthModel

GOOD = {"co2_last_mt": 2800.0, "population_change_pct": 8.0, "income_change_pct": 60.0, "years_ahead": 10}


@pytest.fixture()
def client(m1):
    model_store.clear()
    model_store.set_model("m1", M1GrowthModel(step=5).fit(m1))
    yield TestClient(app)
    model_store.clear()


def test_path_answers_with_three_lines_and_the_version(client):
    r = client.post("/m1/path", json=GOOD)
    assert r.status_code == 200
    body = r.json()
    assert len(body["your_scenario"]) == len(body["income_flat"]) == len(body["no_change"]) == 10
    assert body["served_model"] == "m1_country_emissions"
    last = client.post("/predict/country_emissions", json=GOOD).json()["co2_mt"]
    assert body["your_scenario"][-1] == pytest.approx(last)


def test_path_refuses_what_the_prediction_refuses(client):
    assert client.post("/m1/path", json={**GOOD, "years_ahead": 31}).status_code == 422


def test_path_is_not_written_to_the_prediction_log(client, monkeypatch):
    from monitoring import prediction_log
    calls = []
    monkeypatch.setattr(prediction_log, "log_prediction", lambda **kw: calls.append(kw))
    assert client.post("/m1/path", json=GOOD).status_code == 200
    assert calls == []
    client.post("/predict/country_emissions", json=GOOD)      # the ordinary prediction IS logged
    assert len(calls) == 1


def test_path_says_503_when_m1_is_not_loaded(client):
    model_store.clear()
    assert client.post("/m1/path", json=GOOD).status_code == 503
