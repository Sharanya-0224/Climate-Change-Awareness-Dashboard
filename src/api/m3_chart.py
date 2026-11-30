"""
api/m3_chart.py

The "natural vs CO2" split for the India Temperature page (Model 3): the city
chart, the future path and the India heat map.

For each row of inputs (a place, a year, a month, CO2, El Nino) it returns two
predictions from the served model:

    with_co2   the inputs as given
    natural    the same inputs with CO2 held at a fixed early level (the page sends
               the 1951 value): what the model expects from El Nino and the season
               alone, without the CO2 rise
    co2_part   the difference: the warming the model gives to CO2

The answers are temperature anomalies in degC against each square's 1961-1990 normal,
exactly like POST /predict/india_temperature (the inputs are built the same way as
service.india_temperature_inputs, for many rows at once). A test checks that both
give the same numbers.

These points are NOT written to the prediction log: a city chart is 900 model calls
and a map is 344; logging them would crowd real requests out of the drift check.

No FastAPI in this file, so it can be tested without a web server.
"""
import math

import numpy as np
import pandas as pd

from api import limits as L
from climate_models.m3_model import INPUT_COLS, co2_forcing_from_ppm

MAX_ROWS = 5000     # a city chart (12 months x ~150 years) or the whole map (344 squares)
NINO_COLS = ["nino_lag1", "nino_lag3", "nino_lag6", "nino_prev12_mean"]


def inputs_table(rows):
    """The model's input table for many rows: same rules as service.india_temperature_inputs."""
    df = pd.DataFrame(rows)
    for c in NINO_COLS:
        df[c] = df[c].fillna(0.0) if c in df else 0.0
    sq_lat = np.floor(df["lat"].astype(float)) + 0.5
    sq_lon = np.floor(df["lon"].astype(float)) + 0.5
    month = df["month"].astype(int)
    out = pd.DataFrame({
        "cell_id": [f"{a}_{b}" for a, b in zip(sq_lat, sq_lon)],
        "year": df["year"].astype(int), "month": month,
        "lat": sq_lat, "lon": sq_lon,
        "month_sin": np.sin(2 * math.pi * month / 12), "month_cos": np.cos(2 * math.pi * month / 12),
        **{c: df[c].astype(float) for c in NINO_COLS},
        "co2_forcing": co2_forcing_from_ppm(df["co2_ppm"]),
        "cum_emissions_gtco2": (df["cum_emissions_gtco2"].astype(float)
                                if "cum_emissions_gtco2" in df else np.nan),
    })
    return out[INPUT_COLS]


def split(model, rows, natural_co2_ppm):
    if getattr(model, "co2_col", None) == "cum_emissions_gtco2":
        raise ValueError("the served model version works from cumulative emissions, not CO2 in the air, "
                         "so the natural vs CO2 split is not available for it")
    X = inputs_table(rows)
    with_co2 = np.asarray(model.predict(X), float)
    Xn = X.copy()
    Xn["co2_forcing"] = float(co2_forcing_from_ppm(natural_co2_ppm))
    natural = np.asarray(model.predict(Xn), float)
    r = lambda a: [round(float(v), 3) for v in a]     # noqa: E731
    return {"with_co2": r(with_co2), "natural": r(natural), "co2_part": r(with_co2 - natural),
            "natural_co2_ppm": float(natural_co2_ppm),
            "trained_co2_ppm_max": float(getattr(model, "trained_co2_ppm_max_", L.TRAINED_CO2_PPM_MAX))}
