"""
api/main.py

The inference service: a small web server that answers prediction requests.

Run on your laptop from the repo root:
    uvicorn api.main:app --app-dir src --port 8000
then open http://127.0.0.1:8000/docs for the interactive page.

Endpoints
  GET  /health                       is the service up, which model versions are loaded
  POST /predict/india_temperature    Model 3: temperature anomaly for a place, month and CO2 level
  POST /predict/co2_growth           Model 2: yearly CO2 rise from emissions and El Nino
  POST /predict/country_emissions    Model 1: a country's emissions from population and income change
  GET  /metrics                      numbers for Prometheus (monitoring, hidden from /docs)

Monitoring (Phase 3): every climate prediction is written to the prediction log
(monitoring/prediction_log.py) and every request is counted and timed (monitoring/metrics.py).

Every answer says which model and version produced it (traceability).
"""
import os
import re
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse, Response

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # .../src, so climate_models imports

from api import model_store, service

# The rain model is a separate part of the app. If its code cannot even be imported
# (for example LightGBM is not installed), the three climate endpoints must still work,
# so the import is guarded. The Docker build is strict instead: its smoke test fails
# when the rain model is missing, so an image without it can never be built.
try:
    from api import rain_router as rain
    RAIN_IMPORT_ERROR = None
except Exception as e:
    rain = None
    RAIN_IMPORT_ERROR = f"{e.__class__.__name__}: {e}"
from api.schemas import (CO2GrowthRequest, CO2GrowthResponse, CountryEmissionsRequest,
                         CountryEmissionsResponse, HealthResponse, IndiaTemperatureRequest,
                         IndiaTemperatureResponse)
from monitoring import metrics, prediction_log
from monitoring.logging_setup import get_logger, setup_logging

log = get_logger("api")


@asynccontextmanager
async def lifespan(app):
    # Runs once when the server starts: set up logging, load the champion models.
    setup_logging()
    if os.getenv("API_SKIP_MODEL_LOAD") != "1":
        model_store.load_all()
        if rain is None:
            print(f"could NOT import the rain router: {RAIN_IMPORT_ERROR}")
        elif rain.load_rain_model():        # never raises; returns True or False
            status = rain.rain_status()
            print(f"loaded {status['name']} v{status['version']} from rain package")
        else:
            print("could NOT load the rain model (its routes will answer 503)")
    yield


app = FastAPI(
    title="Climate Change Awareness API",
    description="Serves the three champion models: country emissions, CO2 growth, India temperature.",
    version="1.0.0",
    lifespan=lifespan,
)


# CORS: lets a dashboard running in a browser on another address call this API.
# ALLOWED_ORIGINS is a comma-separated list; "*" (any site) is fine for a public,
# read-only API with no logins. Set it to the dashboard's address to tighten it.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",")],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ---- Monitoring: every request is counted and timed for Prometheus ----
@app.middleware("http")
async def count_and_time_requests(request: Request, call_next):
    start = time.perf_counter()
    status = 500                       # if the app crashes, the request counts as an error
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        metrics.observe_request(request.url.path, status, time.perf_counter() - start)


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics(request: Request):
    """Numbers for Prometheus, as plain text. Hidden from /docs: it is for the monitoring
    system, not for users. It contains no personal data, only counts, times and versions.
    When METRICS_TOKEN is set (on Render), it needs "Authorization: Bearer <token>"."""
    if not metrics.metrics_allowed(request.headers.get("authorization")):
        raise HTTPException(status_code=401, detail="metrics need a valid token",
                            headers={"WWW-Authenticate": "Bearer"})
    body, content_type = metrics.metrics_response()
    return Response(content=body, media_type=content_type)


# Rain routes: /rain/forecast, /rain/predict, /rain/model-info
if rain is not None:
    app.include_router(rain.router, prefix="/rain")

# Model 1 line chart: POST /m1/path (read-only, NOT written to the prediction log)
from api import m1_chart_router  # noqa: E402
app.include_router(m1_chart_router.router, prefix="/m1")

# Model 2 natural vs human split: POST /m2/split (read-only, NOT written to the prediction log)
from api import m2_chart_router  # noqa: E402
app.include_router(m2_chart_router.router, prefix="/m2")

# Model 3 natural vs CO2 split, city chart and map: POST /m3/split (read-only, NOT logged)
from api import m3_chart_router  # noqa: E402
app.include_router(m3_chart_router.router, prefix="/m3")


def _rain_info():
    """The rain model in the same shape as the other models in /health."""
    if rain is None:
        return {"name": "rain_v2_3month_lgbm", "version": None, "source": "not loaded"}
    status = rain.rain_status()
    version = None if status["version"] is None else str(status["version"])
    return {"name": status["name"], "version": version,
            "source": "rain package" if status["loaded"] else "not loaded"}


def _all_models():
    """Every model and its version. /health and /metrics (model_info) both use this,
    so they can never disagree about which version is being served."""
    return {**model_store.info(), "rain": _rain_info()}


metrics.set_model_info_provider(lambda: {k: v["version"] for k, v in _all_models().items()})

_SCENARIO = re.compile(r"^[a-z0-9_-]{1,32}$")


def _scenario(request):
    """The X-Scenario label sent by simulate.py (normal / drift). Anything that is not a
    short simple word is ignored, so nothing odd can be written into the log."""
    value = (request.headers.get("x-scenario") or "").strip().lower()
    return value if _SCENARIO.match(value) else None


def _log(key, info, endpoint, req, output, flags, start, request, status="ok"):
    """Write one line to the prediction log (never raises)."""
    prediction_log.log_prediction(
        model=key, version=info["version"], endpoint=endpoint,
        inputs=req.model_dump(exclude_none=True), output=output, flags=flags,
        latency_ms=(time.perf_counter() - start) * 1000, status=status,
        scenario=_scenario(request))


def _model(key):
    """The loaded model, or error 503 (service unavailable) if it is not loaded."""
    try:
        return model_store.get(key)
    except KeyError:
        raise HTTPException(status_code=503, detail=f"model '{key}' is not loaded")


def _served(info):
    return {"served_model": info["name"], "served_version": info["version"]}


@app.get("/", include_in_schema=False)
def root():
    """Opening the main address sends you to the interactive docs page."""
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse)
def health():
    models = _all_models()
    all_ok = model_store.all_loaded() and models["rain"]["source"] != "not loaded"
    return {"status": "ok" if all_ok else "degraded", "models": models}


@app.post("/predict/india_temperature", response_model=IndiaTemperatureResponse)
def india_temperature(req: IndiaTemperatureRequest, request: Request):
    start = time.perf_counter()
    model, info = _model("m3")
    try:
        result = service.predict_india_temperature(model, **req.model_dump())
    except ValueError as e:
        _log("m3", info, "/predict/india_temperature", req, None, {}, start, request, status="error")
        raise HTTPException(status_code=422, detail=str(e))
    _log("m3", info, "/predict/india_temperature", req, result["anomaly_degc"],
         {"beyond_training_range": result["beyond_training_range"]}, start, request)
    return {**result, **_served(info)}


@app.post("/predict/co2_growth", response_model=CO2GrowthResponse)
def co2_growth(req: CO2GrowthRequest, request: Request):
    start = time.perf_counter()
    model, info = _model("m2")
    result = service.predict_co2_growth(model, **req.model_dump())
    _log("m2", info, "/predict/co2_growth", req, result["co2_growth_ppm"], {}, start, request)
    return {**result, **_served(info)}


@app.post("/predict/country_emissions", response_model=CountryEmissionsResponse)
def country_emissions(req: CountryEmissionsRequest, request: Request):
    start = time.perf_counter()
    model, info = _model("m1")
    result = service.predict_country_emissions(model, **req.model_dump())
    _log("m1", info, "/predict/country_emissions", req, result["co2_mt"],
         {"beyond_tested_horizon": result["beyond_tested_horizon"]}, start, request)
    return {**result, **_served(info)}
