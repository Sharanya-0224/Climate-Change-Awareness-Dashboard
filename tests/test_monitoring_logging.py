"""
tests/test_monitoring_logging.py

Phase 3 steps A1 + A2: the prediction log, the Prometheus metrics, and the API
writing to the log and serving /metrics.
"""
import json
import os

import pytest

from monitoring import prediction_log as plog


# ---------------------------------------------------------------- prediction log
@pytest.fixture
def log_file(tmp_path, monkeypatch):
    path = tmp_path / "logs" / "predictions.jsonl"
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(path))
    return path


def test_log_prediction_writes_one_json_line_with_every_field(log_file):
    plog.log_prediction("m3", 2, "/predict/india_temperature", {"lat": 26.9, "co2_ppm": 440.0},
                        1.234, {"beyond_training_range": True}, latency_ms=3.14159, scenario="drift")
    lines = log_file.read_text().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert set(rec) == set(plog.FIELDS)
    assert rec["ts"].endswith("Z") and "T" in rec["ts"]           # ISO time in UTC
    assert rec["version"] == "2" and rec["output"] == 1.234
    assert rec["flags"] == {"beyond_training_range": True}
    assert rec["latency_ms"] == 3.14 and rec["status"] == "ok" and rec["scenario"] == "drift"


def test_read_predictions_spreads_inputs_into_columns_and_filters(log_file):
    for i in range(3):
        plog.log_prediction("m2", "2", "/predict/co2_growth", {"nino34": float(i)}, 2.0, scenario="normal")
    plog.log_prediction("m2", "2", "/predict/co2_growth", {"nino34": 9.0}, 2.0, scenario="drift")
    plog.log_prediction("m3", "2", "/predict/india_temperature", {"lat": 20.0}, 1.0)
    plog.log_prediction("m2", "2", "/predict/co2_growth", {"nino34": 5.0}, None, status="error")
    df = plog.read_predictions(model="m2")
    assert len(df) == 4                                   # the error row is left out by default
    assert list(df["nino34"]) == [0.0, 1.0, 2.0, 9.0]
    assert len(plog.read_predictions(model="m2", scenario="drift")) == 1
    assert list(plog.read_predictions(model="m2", last=2)["nino34"]) == [2.0, 9.0]


def test_broken_lines_are_skipped_not_fatal(log_file):
    plog.log_prediction("m1", "2", "/predict/country_emissions", {"years_ahead": 5}, 100.0)
    with open(log_file, "a") as f:
        f.write('{"ts": "cut off in the middle\n')
    assert len(plog.read_predictions(model="m1")) == 1


def test_a_log_that_cannot_be_written_never_breaks_a_prediction(tmp_path, monkeypatch):
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(tmp_path))      # a folder, not a file
    rec = plog.log_prediction("m1", "2", "/predict/country_emissions", {}, 1.0)
    assert rec["model"] == "m1"


def test_no_log_file_gives_an_empty_table(tmp_path):
    assert plog.read_predictions(tmp_path / "nothing.jsonl").empty


def _drift_result(folder, key, detected, share):
    (folder / key).mkdir(parents=True, exist_ok=True)
    (folder / key / "drift_latest.json").write_text(json.dumps(
        {"checked_at": "2026-11-27T10:00:00Z", "drift_share": share, "drift_detected": detected}))



# ---------------------------------------------------------------- Prometheus metrics
def test_metrics_count_requests_and_read_drift_results(tmp_path, monkeypatch):
    pytest.importorskip("prometheus_client")
    from monitoring import metrics
    monkeypatch.setenv("DRIFT_REPORT_DIR", str(tmp_path))
    _drift_result(tmp_path, "m3", True, 0.625)
    (tmp_path / "m3" / "drift_latest.json").write_text(json.dumps(
        {"drift_share": 0.625, "drift_detected": True, "checked_at_unix": 1764237600.0,
         "columns": {"co2_ppm": {"score": 1.68, "drifted": True}, "month": {"score": None}}}))
    # monkeypatch puts the API's own provider back after this test, so later tests
    # (and other test files) still see the real model versions
    monkeypatch.setattr(metrics, "_model_info_provider", lambda: {"m3": "2", "rain": None})
    metrics.observe_request("/predict/india_temperature", 200, 0.01)
    metrics.observe_request("/some/odd/address", 404, 0.01)
    metrics.observe_request("/metrics", 200, 0.01)
    metrics.record_flags("m3", {"beyond_training_range": True, "other": False})

    text = metrics.metrics_response()[0].decode()
    assert 'api_requests_total{endpoint="/predict/india_temperature",model="m3",status="200"}' in text
    assert 'endpoint="other"' in text                       # odd addresses do not create new series
    assert 'endpoint="/metrics"' not in text
    assert 'model_out_of_range_total{flag="beyond_training_range",model="m3"}' in text
    assert 'flag="other"' not in text
    assert 'model_info{model="m3",version="2"} 1.0' in text
    assert 'model_info{model="rain",version="none"} 1.0' in text
    assert 'drift_share{model="m3"} 0.625' in text
    assert 'drift_detected{model="m3"} 1.0' in text
    assert 'drift_column_score{column="co2_ppm",model="m3"} 1.68' in text
    assert 'column="month"' not in text                     # no score, so no number


def test_average_prediction_handles_negatives_and_skips_failures(monkeypatch):
    pytest.importorskip("prometheus_client")
    from prometheus_client import REGISTRY
    from monitoring import metrics
    monkeypatch.setattr(metrics, "_recent", {})        # start empty, restored afterwards
    metrics.record_prediction("rain", 2.0)
    metrics.record_prediction("rain", -1.0)           # below normal: must be fine
    metrics.record_prediction("rain", None)           # failed request: skipped
    metrics.record_prediction("rain", float("nan"))   # not a number: skipped
    assert REGISTRY.get_sample_value("model_prediction_mean", {"model": "rain"}) == 0.5
    assert REGISTRY.get_sample_value("model_prediction_window", {"model": "rain"}) == 2


def test_average_prediction_only_keeps_the_last_window(monkeypatch):
    pytest.importorskip("prometheus_client")
    from monitoring import metrics
    monkeypatch.setattr(metrics, "_recent", {})
    for _ in range(metrics.PREDICTION_WINDOW):
        metrics.record_prediction("m2", 1.0)
    for _ in range(metrics.PREDICTION_WINDOW):
        metrics.record_prediction("m2", 3.0)          # the older 1.0s have dropped out
    assert metrics.prediction_means()["m2"] == (3.0, metrics.PREDICTION_WINDOW)


# ---------------------------------------------------------------- the API writes the log
@pytest.fixture(scope="module")
def client(m1, m2, m3):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    pytest.importorskip("prometheus_client")
    os.environ["API_SKIP_MODEL_LOAD"] = "1"
    from fastapi.testclient import TestClient
    from sklearn.linear_model import LinearRegression
    from api import model_store, service
    from api.main import app
    from climate_models.m1_model import M1GrowthModel
    from climate_models.m3_model import M3Model, MODELS, INPUT_COLS, TARGET
    model_store.clear()
    model_store.set_model("m1", M1GrowthModel(step=5).fit(m1))
    model_store.set_model("m2", LinearRegression().fit(m2[service.M2_FEATURES], m2["growth_ppm"]))
    model_store.set_model("m3", M3Model(**MODELS["linear_co2"]).fit(m3[INPUT_COLS], m3[TARGET]))
    yield TestClient(app)
    model_store.clear()


def test_every_climate_prediction_is_logged_with_its_version(client, log_file):
    client.post("/predict/india_temperature", headers={"X-Scenario": "drift"},
                json={"lat": 26.9, "lon": 75.8, "year": 2030, "month": 5, "co2_ppm": 440.0})
    client.post("/predict/co2_growth", json={"total_emissions_gtc": 11.0})
    client.post("/predict/country_emissions", json={"co2_last_mt": 2800.0, "population_change_pct": 8.0,
                                                    "income_change_pct": 60.0, "years_ahead": 20})
    recs = [json.loads(line) for line in log_file.read_text().splitlines()]
    assert [r["model"] for r in recs] == ["m3", "m2", "m1"]
    m3, m2, m1 = recs
    assert m3["version"] == "test" and m3["scenario"] == "drift"
    assert m3["inputs"]["co2_ppm"] == 440.0
    assert m3["flags"] == {"beyond_training_range": True}
    assert m2["scenario"] is None and m2["flags"] == {}
    assert m1["flags"] == {"beyond_tested_horizon": True}          # 20 years is beyond the tested 12
    assert all(r["latency_ms"] >= 0 for r in recs)


def test_odd_scenario_labels_are_not_stored(client, log_file):
    client.post("/predict/co2_growth", headers={"X-Scenario": "<script>alert(1)</script>"},
                json={"total_emissions_gtc": 11.0})
    assert json.loads(log_file.read_text().splitlines()[-1])["scenario"] is None


def test_invalid_requests_are_rejected_and_not_logged(client, log_file):
    r = client.post("/predict/co2_growth", json={"total_emissions_gtc": -5})
    assert r.status_code == 422
    assert not log_file.exists()


def test_metrics_endpoint_serves_prometheus_text(client):
    client.post("/predict/co2_growth", json={"total_emissions_gtc": 11.0})
    r = client.get("/metrics")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    assert 'api_requests_total{endpoint="/predict/co2_growth",model="m2",status="200"}' in r.text
    assert 'model_info{model="m2",version="test"} 1.0' in r.text
    assert 'model_prediction_mean{model="m2"}' in r.text
    assert "/metrics" not in client.get("/openapi.json").text        # hidden from the public docs



# ---------------------------------------------------------------- /metrics password (METRICS_TOKEN)
def test_metrics_is_open_when_no_token_is_set(client, monkeypatch):
    monkeypatch.delenv("METRICS_TOKEN", raising=False)       # laptop, docker compose, CI
    assert client.get("/metrics").status_code == 200


def test_metrics_needs_the_right_token_when_one_is_set(client, monkeypatch):
    monkeypatch.setenv("METRICS_TOKEN", "test-token-123")     # like on Render
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/metrics", headers={"Authorization": "test-token-123"}).status_code == 401
    ok = client.get("/metrics", headers={"Authorization": "Bearer test-token-123"})
    assert ok.status_code == 200 and "api_requests_total" in ok.text
    assert client.get("/health").status_code == 200           # nothing else is locked


def test_token_check_without_the_api():
    import os
    from monitoring import metrics
    old = os.environ.pop("METRICS_TOKEN", None)
    try:
        assert metrics.metrics_allowed(None) is True
        os.environ["METRICS_TOKEN"] = "abc"
        assert metrics.metrics_allowed("Bearer abc") is True
        assert metrics.metrics_allowed("Bearer abcd") is False
        assert metrics.metrics_allowed(None) is False
    finally:
        os.environ.pop("METRICS_TOKEN", None)
        if old is not None:
            os.environ["METRICS_TOKEN"] = old


# ---------------------------------------------------------------- pipeline numbers on /metrics
def test_metrics_show_model_quality_from_the_registry(tmp_path, monkeypatch):
    pytest.importorskip("prometheus_client")
    from monitoring import metrics
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    (tmp_path / "versions.json").write_text(json.dumps({
        "m3_india_temperature": {"version": "2", "quality": {
            "gates_passed": 7, "gates_total": 7, "final_exam_skill_pct": 12.5,
            "champion": "linear_co2", "years": "1951-2024"}},
        "rain_v2_3month_lgbm": {"version": "2", "quality": {}}}))          # nothing recorded: no numbers
    text = metrics.metrics_response()[0].decode()
    assert 'model_gates_passed{model="m3"} 7.0' in text and 'model_gates_total{model="m3"} 7.0' in text
    assert 'model_exam_skill_pct{model="m3"} 12.5' in text
    assert 'model_training_info{champion="linear_co2",model="m3",years="1951-2024"} 1.0' in text
    assert 'model_gates_passed{model="rain"}' not in text


def test_metrics_show_retraining_decisions_and_rows_checked(tmp_path, monkeypatch):
    pytest.importorskip("prometheus_client")
    from monitoring import metrics
    monkeypatch.setenv("DRIFT_REPORT_DIR", str(tmp_path))
    (tmp_path / "m3").mkdir()
    (tmp_path / "m3" / "drift_latest.json").write_text(json.dumps(
        {"drift_share": 0.625, "drift_detected": True, "checked_at_unix": 1.0, "rows_current": 1000}))
    (tmp_path / "retraining_log.csv").write_text(
        "ts,model,retraining_needed,action\n"
        "t1,m3,1,retrained\n"
        "t2,m3,0,no_action\n"
        "t3,m3,1,dry_run\n")
    text = metrics.metrics_response()[0].decode()
    assert 'drift_rows_checked{model="m3"} 1000.0' in text
    assert 'retraining_needed{model="m3"} 1.0' in text                 # the last decision
    assert 'retrain_last_action{model="m3"} 1.0' in text               # 1 = dry run
    assert 'retrain_runs_total{model="m3"} 1.0' in text                # one real retrain so far


def test_request_counters_exist_at_zero_before_any_request():
    """So the first requests after a restart are seen as growth from 0."""
    pytest.importorskip("prometheus_client")
    from prometheus_client import REGISTRY
    from monitoring import metrics
    for endpoint, model in metrics.ENDPOINT_MODEL.items():
        if model == "none":
            continue                  # /health: counted only once it has been visited
        value = REGISTRY.get_sample_value(
            "api_requests_total", {"model": model, "endpoint": endpoint, "status": "200"})
        assert value is not None, endpoint                         # every model endpoint has a counter


def test_rain_quality_comes_from_its_registry_tag_and_package(tmp_path, monkeypatch):
    """Exactly what versions.json holds for rain on our deployment: nothing in 'quality',
    but the tag says 9/9 and the package says which years it was trained on."""
    pytest.importorskip("prometheus_client")
    from monitoring import metrics
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("RAIN_MODEL_DIR", str(tmp_path / "rain"))
    (tmp_path / "rain").mkdir()
    (tmp_path / "rain" / "metadata.json").write_text(json.dumps({"training_years": "1901-2002"}))
    (tmp_path / "versions.json").write_text(json.dumps({
        "rain_v2_3month_lgbm": {"version": "2", "gates": "9/9", "quality": {
            "gates_passed": 0, "gates_total": 0, "champion": None, "years": None}},
        "m2_co2_growth": {"version": "2", "gates": "all passed", "quality": {}}}))   # nothing to show
    text = metrics.metrics_response()[0].decode()
    assert 'model_gates_passed{model="rain"} 9.0' in text and 'model_gates_total{model="rain"} 9.0' in text
    assert 'model_training_info{champion="unknown",model="rain",years="1901-2002"} 1.0' in text
    assert 'model_exam_skill_pct{model="rain"}' not in text          # not invented
    assert 'model_gates_passed{model="m2"}' not in text


def test_rain_skill_and_model_type_come_from_its_package(tmp_path, monkeypatch):
    """The rain package records test_skill (a share, 0.0216) and its LightGBM version.
    The dashboard shows them as 2.16 % and "lightgbm"; nothing is typed in by hand."""
    pytest.importorskip("prometheus_client")
    from monitoring import metrics
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("RAIN_MODEL_DIR", str(tmp_path / "rain"))
    (tmp_path / "rain").mkdir()
    (tmp_path / "rain" / "metadata.json").write_text(json.dumps(
        {"training_years": "1901-2002", "test_skill": 0.0216, "lightgbm_version": "4.7.0"}))
    (tmp_path / "versions.json").write_text(json.dumps({
        "rain_v2_3month_lgbm": {"version": "2", "gates": "9/9", "quality": {}}}))
    text = metrics.metrics_response()[0].decode()
    assert 'model_exam_skill_pct{model="rain"} 2.16' in text
    assert 'model_training_info{champion="lightgbm",model="rain",years="1901-2002"} 1.0' in text


def test_rain_values_from_the_registry_win_over_the_package(tmp_path, monkeypatch):
    """If the registry run ever records these itself, that is what is shown."""
    pytest.importorskip("prometheus_client")
    from monitoring import metrics
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("RAIN_MODEL_DIR", str(tmp_path / "rain"))
    (tmp_path / "rain").mkdir()
    (tmp_path / "rain" / "metadata.json").write_text(json.dumps(
        {"training_years": "1901-2002", "test_skill": 0.0216, "lightgbm_version": "4.7.0"}))
    (tmp_path / "versions.json").write_text(json.dumps({
        "rain_v2_3month_lgbm": {"version": "3", "gates": "9/9", "quality": {
            "final_exam_skill_pct": 3.5, "champion": "ridge", "years": "1901-2025"}}}))
    text = metrics.metrics_response()[0].decode()
    assert 'model_exam_skill_pct{model="rain"} 3.5' in text
    assert 'model_training_info{champion="ridge",model="rain",years="1901-2025"} 1.0' in text
