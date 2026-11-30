"""
tests/test_m2_chart_router.py

POST /m2/split through the real app: answers, uses the same input limits, and does
NOT write to the prediction log.
"""
import os

import pytest
from sklearn.linear_model import LinearRegression

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
os.environ["API_SKIP_MODEL_LOAD"] = "1"       # never contact the registry during tests

from fastapi.testclient import TestClient

from api import model_store, service
from api.main import app

ROW = {"total_emissions_gtc": 11.0, "nino34": 1.5, "nino34_lag1": 0.5}


@pytest.fixture()
def client(m2):
    model_store.clear()
    model_store.set_model("m2", LinearRegression().fit(m2[service.M2_FEATURES], m2["growth_ppm"]))
    yield TestClient(app)
    model_store.clear()


def test_split_answers_and_matches_the_prediction(client):
    r = client.post("/m2/split", json={"rows": [ROW]})
    assert r.status_code == 200
    body = r.json()
    assert body["served_model"] == "m2_co2_growth"
    single = client.post("/predict/co2_growth", json=ROW).json()["co2_growth_ppm"]
    assert body["with_el_nino"][0] == pytest.approx(single)


def test_split_refuses_bad_rows_and_too_many(client):
    assert client.post("/m2/split", json={"rows": [{**ROW, "nino34": 9.0}]}).status_code == 422
    assert client.post("/m2/split", json={"rows": []}).status_code == 422
    assert client.post("/m2/split", json={"rows": [ROW] * 101}).status_code == 422


def test_split_is_not_written_to_the_prediction_log(client, monkeypatch):
    from monitoring import prediction_log
    calls = []
    monkeypatch.setattr(prediction_log, "log_prediction", lambda **kw: calls.append(kw))
    assert client.post("/m2/split", json={"rows": [ROW] * 60}).status_code == 200
    assert calls == []


def test_split_says_503_when_m2_is_not_loaded(client):
    model_store.clear()
    assert client.post("/m2/split", json={"rows": [ROW]}).status_code == 503
