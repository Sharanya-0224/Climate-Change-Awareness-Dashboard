"""
api/m1_chart.py

The yearly path behind the line chart on the Country Emissions page (Model 1).

One prediction answers "how much in N years?". The chart also needs every year on
the way there, for three cases:

    your_scenario   population and income change as the user said
    income_flat     population changes as the user said, income per person stays the same
    no_change       emissions stay at the last known level (the exams' own baseline)

Every point is a normal Model 1 prediction (service.predict_country_emissions), so
the chart shows exactly what the served model says.

Assumption, stated in the answer: the user gives the TOTAL change over N years; the
years in between get the same yearly rate (8% over 10 years = about 0.77% a year).

These points are NOT written to the prediction log. A 20-year chart is 40 model
calls; logging them would fill the drift check's window with chart traffic instead of
real requests. The single prediction the user asks for is logged as usual by
POST /predict/country_emissions.

No FastAPI in this file, so it can be tested without a web server.
"""
from api import limits as L
from api import service

ASSUMPTION = ("The total changes are spread evenly: every year in between grows at the same "
              "yearly rate.")


def part_of_change(total_pct, k, n):
    """Total % change over n years -> % change after k of those years, same yearly rate."""
    return ((1 + total_pct / 100) ** (k / n) - 1) * 100


def emission_path(model, co2_last_mt, population_change_pct, income_change_pct, years_ahead):
    n = int(years_ahead)
    years = list(range(1, n + 1))

    def line(pop_pct, income_pct):
        return [service.predict_country_emissions(
                    model, co2_last_mt, part_of_change(pop_pct, k, n),
                    part_of_change(income_pct, k, n), k)["co2_mt"] for k in years]

    return {"years_ahead": years,
            "your_scenario": line(population_change_pct, income_change_pct),
            "income_flat": line(population_change_pct, 0.0),
            "no_change": [round(float(co2_last_mt), 3)] * n,
            "tested_years_ahead": L.TESTED_YEARS_AHEAD,
            "assumption": ASSUMPTION}
