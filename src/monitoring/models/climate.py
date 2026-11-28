"""
monitoring/models/climate.py

Monitoring details for the three climate models (m1, m2, m3).

The reference ("what normal looks like") is the TRAINING data, turned into the
same inputs the API receives. Example: Model 3 was trained on co2_forcing, but
the API is sent co2_ppm, so the reference converts forcing back to ppm. That way
drift_check.py compares like with like: the prediction log's inputs against the
training data's inputs.

The training tables come from DVC (data/model_ready/, run `dvc pull` once). Tests
point MONITORING_DATA_DIR at tests/sample_data instead.

Scenarios for simulate.py:
  normal  requests drawn from the training data itself, so no drift should be found
  drift   requests deliberately pushed outside what the model learned from
          (the plan's "induce the drift"). Every drifted request is still a VALID
          request (inside the API limits), so the API answers it: drift is about
          inputs that are unusual, not inputs that are wrong.

          m1  population and income growing much faster than in the history,
              predicted further ahead (15-30 years) than the exams tested
          m2  world emissions 40-60% above the highest year on record, during a
              strong El Nino
          m3  CO2 at 450-500 ppm (training ended at 424.6) and a strong El Nino
              in every lag

The numbers in the drift scenarios are our choice for a clear demonstration,
not values from a source.
"""
import os
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from climate_models import m1_model

MAX_REFERENCE_ROWS = 5000
SEED = 42
FILES = {"m1": "m1_emissions.csv", "m2": "m2_co2_growth.csv", "m3": "m3_india_temp.csv"}


def data_dir():
    return Path(os.getenv("MONITORING_DATA_DIR", "data/model_ready"))


def _read(key, **kw):
    path = data_dir() / FILES[key]
    if not path.exists():
        raise SystemExit(f"{path} not found. Run `dvc pull` first (or set MONITORING_DATA_DIR).")
    return pd.read_csv(path, **kw)


def _sample(df, seed=SEED):
    if len(df) > MAX_REFERENCE_ROWS:
        df = df.sample(MAX_REFERENCE_ROWS, random_state=seed)
    return df.reset_index(drop=True)


def _script(prefix):
    """The training script whose name starts with prefix (e.g. train_m1_...)."""
    found = sorted(Path("src/models").glob(f"{prefix}*.py"))
    return str(found[0]) if found else f"src/models/{prefix}*.py"


def _rows(reference, n, rng):
    return reference.iloc[rng.integers(0, len(reference), size=n)].reset_index(drop=True)


def _r(x, digits=4):
    return round(float(x), digits)


# ====================================================================== Model 1
M1_COLUMNS = ["co2_last_mt", "population_change_pct", "income_change_pct", "years_ahead"]


@lru_cache(maxsize=None)
def _m1_table(folder):
    """Every (last known year -> later year) pair the exams use, from several cut-off
    years, written the way the API receives them (Mt and total % changes)."""
    df = _read("m1").dropna(subset=m1_model.PANEL_COLS)
    first, last = int(df.year.min()), int(df.year.max())
    parts = [m1_model.exam_table(df, cutoff) for cutoff in range(first + 10, last, 3)]
    t = pd.concat(parts, ignore_index=True)
    out = pd.DataFrame({
        "co2_last_mt": np.exp(t["log_co2_last"]),
        "population_change_pct": (np.exp(t["d_pop"]) - 1) * 100,
        "income_change_pct": (np.exp(t["d_income"]) - 1) * 100,
        "years_ahead": t["span"].astype(int),
    }).replace([np.inf, -np.inf], np.nan).dropna()
    # keep only what the API would accept (its limits are in api/limits.py)
    from api import limits as L
    ok = (out.co2_last_mt.between(L.CO2_MT_MIN, L.CO2_MT_MAX)
          & out.population_change_pct.between(L.PCT_CHANGE_MIN, L.PCT_CHANGE_MAX)
          & out.income_change_pct.between(L.PCT_CHANGE_MIN, L.PCT_CHANGE_MAX)
          & out.years_ahead.between(L.YEARS_AHEAD_MIN, L.YEARS_AHEAD_MAX))
    return _sample(out[ok])


def m1_reference():
    return _m1_table(str(data_dir()))[M1_COLUMNS].copy()


def m1_requests(scenario, n, seed=None):
    rng = np.random.default_rng(seed)
    rows = _rows(_m1_table(str(data_dir())), n, rng)
    out = []
    for _, r in rows.iterrows():
        body = {"co2_last_mt": _r(r.co2_last_mt), "population_change_pct": _r(r.population_change_pct, 2),
                "income_change_pct": _r(r.income_change_pct, 2), "years_ahead": int(r.years_ahead)}
        if scenario == "drift":
            body.update(population_change_pct=_r(rng.uniform(40, 90), 2),
                        income_change_pct=_r(rng.uniform(150, 300), 2),
                        years_ahead=int(rng.integers(15, 31)))
        out.append(("POST", "/predict/country_emissions", body))
    return out


# ====================================================================== Model 2
M2_COLUMNS = ["total_emissions_gtc", "nino34", "nino34_lag1"]


@lru_cache(maxsize=None)
def _m2_table(folder):
    df = _read("m2")
    out = df.rename(columns={"total_emissions": "total_emissions_gtc"})[M2_COLUMNS].dropna()
    return _sample(out)


def m2_reference():
    return _m2_table(str(data_dir())).copy()


def m2_requests(scenario, n, seed=None):
    rng = np.random.default_rng(seed)
    ref = _m2_table(str(data_dir()))
    rows = _rows(ref, n, rng)
    record = float(ref.total_emissions_gtc.max())
    out = []
    for _, r in rows.iterrows():
        body = {"total_emissions_gtc": _r(r.total_emissions_gtc), "nino34": _r(r.nino34),
                "nino34_lag1": _r(r.nino34_lag1)}
        if scenario == "drift":
            body.update(total_emissions_gtc=_r(min(record * rng.uniform(1.4, 1.6), 30.0)),
                        nino34=_r(rng.uniform(1.8, 2.8)), nino34_lag1=_r(rng.uniform(1.5, 2.5)))
        out.append(("POST", "/predict/co2_growth", body))
    return out


# ====================================================================== Model 3
M3_COLUMNS = ["co2_ppm", "nino_lag1", "nino_lag3", "nino_lag6", "nino_prev12_mean",
              "lat", "lon", "month"]
_M3_READ = ["year", "month", "lat", "lon", "nino_lag1", "nino_lag3", "nino_lag6",
            "nino_prev12_mean", "co2_forcing"]


def ppm_from_forcing(forcing):
    """co2_forcing = 5.35 * ln(ppm / 280), so ppm = 280 * exp(forcing / 5.35)."""
    return 280.0 * np.exp(np.asarray(forcing, float) / 5.35)


@lru_cache(maxsize=None)
def _m3_table(folder):
    df = _read("m3", usecols=_M3_READ).dropna()
    df = _sample(df)
    df["co2_ppm"] = ppm_from_forcing(df["co2_forcing"])
    return df[["year"] + M3_COLUMNS]


def m3_reference():
    return _m3_table(str(data_dir()))[M3_COLUMNS].copy()


def m3_requests(scenario, n, seed=None):
    rng = np.random.default_rng(seed)
    rows = _rows(_m3_table(str(data_dir())), n, rng)
    out = []
    for _, r in rows.iterrows():
        body = {"lat": _r(r.lat, 2), "lon": _r(r.lon, 2), "year": int(r.year), "month": int(r.month),
                "co2_ppm": _r(r.co2_ppm, 2), "nino_lag1": _r(r.nino_lag1), "nino_lag3": _r(r.nino_lag3),
                "nino_lag6": _r(r.nino_lag6), "nino_prev12_mean": _r(r.nino_prev12_mean)}
        if scenario == "drift":
            body.update(year=int(rng.integers(2040, 2061)), co2_ppm=_r(rng.uniform(450, 500), 2),
                        nino_lag1=_r(rng.uniform(1.8, 2.8)), nino_lag3=_r(rng.uniform(1.8, 2.8)),
                        nino_lag6=_r(rng.uniform(1.8, 2.8)), nino_prev12_mean=_r(rng.uniform(1.5, 2.5)))
        out.append(("POST", "/predict/india_temperature", body))
    return out


# ====================================================================== the contract
def _checked(fn):
    def scenario_requests(scenario, n, seed=None):
        if scenario not in ("normal", "drift"):
            raise ValueError(f"scenario must be 'normal' or 'drift', not '{scenario}'")
        return fn(scenario, int(n), seed)
    return scenario_requests


# Retraining = run the training script (walk-forward exams + champion rule), then
# register_champions.py, which refits on all years and runs the quality gates. A new
# version is registered ONLY if every gate passes; otherwise the old champion stays.
MODELS = {
    "m1": SimpleNamespace(
        KEY="m1", MONITORED_COLUMNS=M1_COLUMNS, load_reference=m1_reference,
        scenario_requests=_checked(m1_requests),
        RETRAIN_COMMAND=[["python", _script("train_m1_")],
                         ["python", "src/models/register_champions.py", "m1"]]),
    "m2": SimpleNamespace(
        KEY="m2", MONITORED_COLUMNS=M2_COLUMNS, load_reference=m2_reference,
        scenario_requests=_checked(m2_requests),
        RETRAIN_COMMAND=[["python", _script("train_m2_")],
                         ["python", "src/models/register_champions.py", "m2"]]),
    "m3": SimpleNamespace(
        KEY="m3", MONITORED_COLUMNS=M3_COLUMNS, load_reference=m3_reference,
        scenario_requests=_checked(m3_requests),
        RETRAIN_COMMAND=[["python", _script("train_m3_")],
                         ["python", "src/models/register_champions.py", "m3"]]),
}
