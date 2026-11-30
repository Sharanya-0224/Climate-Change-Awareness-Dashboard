"""
tests/test_m3_chart_router.py

POST /m3/split through the real app: answers, same limits as the prediction,
NOT written to the prediction log, and handles a whole map in one call.
"""
import os

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
os.environ["API_SKIP_MODEL_LOAD"] = "1"       # never contact the registry during tests

from fastapi.testclient import TestClient

from api import model_store
from api.main import app
from climate_models.m3_model import INPUT_COLS, MODELS, TARGET, M3Model

ROW = {"lat": 26.9, "lon": 75.8, "year": 2030, "month": 5, "co2_ppm": 440.0}


@pytest.fixture()
def client(m3):
    model_store.clear()
    model_store.set_model("m3", M3Model(**MODELS["linear_co2"]).fit(m3[INPUT_COLS], m3[TARGET]))
    yield TestClient(app)
    model_store.clear()


def test_split_answers_and_matches_the_prediction(client):
    r = client.post("/m3/split", json={"rows": [ROW], "natural_co2_ppm": 311.0})
    assert r.status_code == 200
    body = r.json()
    assert body["served_model"] == "m3_india_temperature"
    single = client.post("/predict/india_temperature", json=ROW).json()["anomaly_degc"]
    assert body["with_co2"][0] == pytest.approx(single, abs=1e-3)


def test_a_whole_map_in_one_call(client):
    rows = [{**ROW, "lat": 8.5 + (i // 30), "lon": 68.5 + (i % 30)} for i in range(344)]
    r = client.post("/m3/split", json={"rows": rows, "natural_co2_ppm": 311.0})
    assert r.status_code == 200 and len(r.json()["co2_part"]) == 344


def test_split_refuses_bad_input(client):
    assert client.post("/m3/split", json={"rows": [{**ROW, "month": 13}], "natural_co2_ppm": 311.0}).status_code == 422
    assert client.post("/m3/split", json={"rows": [ROW], "natural_co2_ppm": 5.0}).status_code == 422
    assert client.post("/m3/split", json={"rows": [], "natural_co2_ppm": 311.0}).status_code == 422


def test_split_is_not_written_to_the_prediction_log(client, monkeypatch):
    from monitoring import prediction_log
    calls = []
    monkeypatch.setattr(prediction_log, "log_prediction", lambda **kw: calls.append(kw))
    assert client.post("/m3/split", json={"rows": [ROW] * 100, "natural_co2_ppm": 311.0}).status_code == 200
    assert calls == []


def test_split_says_503_when_m3_is_not_loaded(client):
    model_store.clear()
    assert client.post("/m3/split", json={"rows": [ROW], "natural_co2_ppm": 311.0}).status_code == 503
