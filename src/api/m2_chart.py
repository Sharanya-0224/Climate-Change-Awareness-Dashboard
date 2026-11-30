"""
api/m2_chart.py

The "natural vs human" split on the CO2 Growth page (Model 2).

Model 2 predicts this year's rise of CO2 in the air from human emissions and from
El Nino (this year and last year). El Nino is the natural part: in El Nino years
forests and soils take up less CO2, so more of it stays in the air.

For each set of inputs this returns two predictions from the served model:

    with_el_nino     the inputs as given
    neutral_el_nino  the same emissions with El Nino set to 0 (neutral) in both years

The difference is what El Nino adds (or, in La Nina years, takes away). The
neutral line is "the human part": the rise the model expects from emissions alone.

Used for one what-if and for the page's chart of every real year (up to MAX_ROWS
rows in one call). These points are NOT written to the prediction log, for the same
reason as api/m1_chart.py: they would crowd real requests out of the drift check.

No FastAPI in this file, so it can be tested without a web server.
"""
from api import service

MAX_ROWS = 100      # one call covers every year since 1960 with room to spare


def split(model, rows):
    """rows: dicts with total_emissions_gtc, nino34, nino34_lag1."""
    with_nino, neutral = [], []
    for r in rows:
        e = r["total_emissions_gtc"]
        with_nino.append(service.predict_co2_growth(model, e, r.get("nino34", 0.0),
                                                    r.get("nino34_lag1", 0.0))["co2_growth_ppm"])
        neutral.append(service.predict_co2_growth(model, e, 0.0, 0.0)["co2_growth_ppm"])
    return {"with_el_nino": with_nino, "neutral_el_nino": neutral,
            "el_nino_part": [round(a - b, 3) for a, b in zip(with_nino, neutral)]}
