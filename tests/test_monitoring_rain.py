"""
tests/test_monitoring_rain.py

Tests for the rainfall model's Phase 3 monitoring integration:
  - B1: prediction logging and Prometheus metrics for /rain/forecast and /rain/predict
  - B2: monitoring/models/rain.py contract (MONITORED_COLUMNS, GROUP_COLUMNS,
        load_reference, prepare_current, RETRAIN_COMMAND)
  - B3: normal and drift scenario requests + matched-reference Evidently check
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from api import rain_router
from api.rain_router import RainPredictRequest
from monitoring import models as model_specs
from monitoring import prediction_log as plog
from monitoring.models import rain

REGIONS = ["central", "east_northeast", "northwest", "south_peninsula"]
SEASONS = ["winter", "pre_monsoon", "monsoon", "post_monsoon"]
RAIN_PKG = Path(__file__).resolve().parents[1] / "rain_package"


def _make_reference_df(rows_per_group: int = 40, seed: int = 42) -> pd.DataFrame:
    """Small deterministic 16-group reference table so tests run in CI without DVC."""
    rng = np.random.default_rng(seed)
    parts = []
    for reg in REGIONS:
        for sea in SEASONS:
            parts.append(
                pd.DataFrame(
                    {
                        "rain_z_t": rng.normal(0.0, 0.8, size=rows_per_group),
                        "rain_z_roll3": rng.normal(0.0, 0.7, size=rows_per_group),
                        "rain_z_roll6": rng.normal(0.0, 0.6, size=rows_per_group),
                        "nino34_t": rng.normal(0.0, 0.5, size=rows_per_group),
                        "nino34_mean3": rng.normal(0.0, 0.45, size=rows_per_group),
                        "nino34_chg3": rng.normal(0.0, 0.35, size=rows_per_group),
                        "dmi_t": rng.normal(0.0, 0.3, size=rows_per_group),
                        "dmi_mean3": rng.normal(0.0, 0.25, size=rows_per_group),
                        "region": reg,
                        "season": sea,
                    }
                )
            )
    return pd.concat(parts, ignore_index=True)


@pytest.fixture
def rain_ref_env(tmp_path, monkeypatch):
    if not (RAIN_PKG / "points.csv").exists():
        pytest.skip("rain_package/points.csv not found")
    ref_csv = tmp_path / "reference_dataset.csv"
    _make_reference_df().to_csv(ref_csv, index=False)
    monkeypatch.setenv("MONITORING_RAIN_REF_PATH", str(ref_csv))
    monkeypatch.setenv("MONITORING_RAIN_DRIFT_PATH", str(tmp_path / "missing_drift.parquet"))
    monkeypatch.setenv("RAIN_MODEL_DIR", str(RAIN_PKG))
    rain._reference_table.cache_clear()
    rain._load_points.cache_clear()
    yield ref_csv
    rain._reference_table.cache_clear()
    rain._load_points.cache_clear()


@pytest.fixture
def log_file(tmp_path, monkeypatch):
    path = tmp_path / "logs" / "predictions.jsonl"
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(path))
    return path


@pytest.fixture(scope="module")
def rain_client():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    pytest.importorskip("prometheus_client")
    if not (RAIN_PKG / "model.txt").exists():
        pytest.skip("rain_package/model.txt not found")
    os.environ["API_SKIP_MODEL_LOAD"] = "1"
    from fastapi.testclient import TestClient
    from api.main import app

    assert rain_router.load_rain_model(str(RAIN_PKG))
    yield TestClient(app)


# ---------------------------------------------------------------- B2: contract
def test_registry_returns_rain_module():
    spec = model_specs.get("rain")
    assert spec is rain
    assert spec.KEY == "rain"
    assert spec.GROUP_COLUMNS == ["region", "season"]


def test_reference_has_watched_and_group_columns_with_no_gaps(rain_ref_env):
    ref = rain.load_reference()
    assert list(ref.columns) == rain.MONITORED_COLUMNS + rain.GROUP_COLUMNS
    assert 0 < len(ref) <= rain.MAX_REFERENCE_ROWS
    assert not ref.isna().any().any()
    assert set(ref["region"].unique()) == set(REGIONS)
    assert set(ref["season"].unique()) == set(SEASONS)


def test_prepare_current_derives_region_and_season_from_lat_lon_month(rain_ref_env):
    pts = pd.read_csv(RAIN_PKG / "points.csv")
    sample_pt = pts.iloc[0]
    df = pd.DataFrame(
        [
            {"lat": float(sample_pt["latitude"]), "lon": float(sample_pt["longitude"]), "month": 7},
            {"lat": float(sample_pt["latitude"]), "lon": float(sample_pt["longitude"]), "month": 1},
        ]
    )
    out = rain.prepare_current(df)
    assert list(out["region"]) == [str(sample_pt["region"]), str(sample_pt["region"])]
    assert list(out["season"]) == ["monsoon", "winter"]


def test_retrain_command_points_to_rain_orchestrator():
    cmds = rain.RETRAIN_COMMAND
    assert len(cmds) == 1
    assert cmds[0][0] == "python"
    assert Path(cmds[0][1]).name == "retrain_and_register.py"
    assert "--incoming-monthly" in cmds[0]


# ---------------------------------------------------------------- B3: scenarios & drift
@pytest.mark.parametrize("scenario", ["normal", "drift"])
def test_every_simulated_request_is_accepted_by_rain_schema(rain_ref_env, scenario):
    requests = rain.scenario_requests(scenario, 50, seed=1)
    assert len(requests) == 50
    for method, path, body in requests:
        assert method == "POST" and path == "/rain/predict"
        RainPredictRequest(**body)  # raises if out of API bounds


def test_same_seed_gives_identical_requests(rain_ref_env):
    assert rain.scenario_requests("drift", 20, seed=7) == rain.scenario_requests("drift", 20, seed=7)


def test_unknown_scenario_is_refused(rain_ref_env):
    with pytest.raises(ValueError):
        rain.scenario_requests("chaos", 5)


def test_evidently_says_normal_is_normal_and_drift_is_drift(rain_ref_env):
    pytest.importorskip("evidently")
    from monitoring import drift_check

    ref = rain.load_reference()
    normal_df = rain.prepare_current(
        pd.DataFrame([body for _, _, body in rain.scenario_requests("normal", 200, seed=3)])
    )
    drift_df = rain.prepare_current(
        pd.DataFrame([body for _, _, body in rain.scenario_requests("drift", 200, seed=3)])
    )

    matched_norm, _, unseen_norm = drift_check.matched_reference(ref, normal_df, rain.GROUP_COLUMNS)
    matched_drift, _, unseen_drift = drift_check.matched_reference(ref, drift_df, rain.GROUP_COLUMNS)
    assert unseen_norm == {} and unseen_drift == {}

    cols = rain.MONITORED_COLUMNS
    s_norm = drift_check.summarise(
        drift_check.run_evidently(matched_norm[cols].astype(float), normal_df[cols].astype(float)),
        cols,
    )
    s_drift = drift_check.summarise(
        drift_check.run_evidently(matched_drift[cols].astype(float), drift_df[cols].astype(float)),
        cols,
    )
    assert not drift_check.decide(s_norm["drift_share"]), s_norm
    assert drift_check.decide(s_drift["drift_share"]), s_drift


# ---------------------------------------------------------------- B1: API logging & metrics
def test_rain_forecast_and_predict_write_prediction_log(rain_client, log_file):
    pts = pd.read_csv(RAIN_PKG / "points.csv")
    lat, lon = float(pts.iloc[0]["latitude"]), float(pts.iloc[0]["longitude"])

    r_forecast = rain_client.get(
        "/rain/forecast",
        params={"lat": lat, "lon": lon},
        headers={"X-Scenario": "normal"},
    )
    assert r_forecast.status_code == 200

    payload = {
        "lat": lat, "lon": lon, "month": 6,
        "rain_z_t": 0.1, "rain_z_lag1": 0.0, "rain_z_roll3": 0.05, "rain_z_roll6": -0.1,
        "nino34_t": 0.2, "nino34_lag1": 0.1, "nino34_lag2": 0.0, "nino34_lag3": -0.1,
        "nino34_mean3": 0.1, "nino34_chg3": 0.3,
        "dmi_t": 0.1, "dmi_lag1": 0.0, "dmi_lag2": -0.1, "dmi_lag3": 0.0, "dmi_mean3": 0.0,
    }
    r_predict = rain_client.post(
        "/rain/predict",
        json=payload,
        headers={"X-Scenario": "drift"},
    )
    assert r_predict.status_code == 200

    recs = [json.loads(line) for line in log_file.read_text().splitlines()]
    assert len(recs) == 2
    assert [r["model"] for r in recs] == ["rain", "rain"]
    assert [r["endpoint"] for r in recs] == ["/rain/forecast", "/rain/predict"]
    assert [r["scenario"] for r in recs] == ["normal", "drift"]
    for rec in recs:
        assert set(rec) == set(plog.FIELDS)
        assert rec["status"] == "ok"
        assert rec["latency_ms"] >= 0
        for col in ("lat", "lon", "month", *rain.MONITORED_COLUMNS):
            assert col in rec["inputs"]


def test_rain_odd_scenario_label_is_ignored(rain_client, log_file):
    pts = pd.read_csv(RAIN_PKG / "points.csv")
    lat, lon = float(pts.iloc[0]["latitude"]), float(pts.iloc[0]["longitude"])
    r = rain_client.get(
        "/rain/forecast",
        params={"lat": lat, "lon": lon},
        headers={"X-Scenario": "<script>alert(1)</script>"},
    )
    assert r.status_code == 200
    assert json.loads(log_file.read_text().splitlines()[-1])["scenario"] is None


def test_rain_metrics_appear_on_metrics_endpoint(rain_client, monkeypatch):
    monkeypatch.delenv("METRICS_TOKEN", raising=False)
    pts = pd.read_csv(RAIN_PKG / "points.csv")
    lat, lon = float(pts.iloc[0]["latitude"]), float(pts.iloc[0]["longitude"])
    assert rain_client.get("/rain/forecast", params={"lat": lat, "lon": lon}).status_code == 200
    r = rain_client.get("/metrics")
    assert r.status_code == 200
    assert 'api_requests_total{endpoint="/rain/forecast",model="rain",status="200"}' in r.text
    assert 'model_prediction_mean{model="rain"}' in r.text

def test_scenario_table_has_monitored_and_prepare_current_columns(rain_ref_env):
    df1 = rain.scenario_table("normal", 25, seed=9)
    df2 = rain.scenario_table("normal", 25, seed=9)
    assert df1.equals(df2)
    assert list(df1.columns) == rain.MONITORED_COLUMNS + ["lat", "lon", "month"]
    prepared = rain.prepare_current(df1)
    assert set(rain.GROUP_COLUMNS).issubset(prepared.columns)
    assert not prepared[rain.MONITORED_COLUMNS + rain.GROUP_COLUMNS].isna().any().any()    