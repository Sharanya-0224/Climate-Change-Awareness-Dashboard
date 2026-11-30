"""
data/export_m2_years.py

Saves the real years for the CO2 Growth page (Model 2).

    python3 src/data/export_m2_years.py

From the Model 2 training table (data/model_ready/m2_co2_growth.csv) it keeps, for
every year:
    total_emissions_gtc       human CO2 emissions that year (Global Carbon Budget, GtC)
    nino34, nino34_lag1       El Nino index this year and last year (NOAA)
    growth_ppm                the measured rise of CO2 in the air that year
                              (Global Carbon Budget atmospheric growth, in ppm)

The page uses them to fill the form with a real year, and for its chart of every
year since 1960. Values are copied, never filled in. Writes
frontend/public/data/m2_years.json. Needs `dvc pull` once.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

DATA = Path("data/model_ready/m2_co2_growth.csv")
OUT = Path("frontend/public/data/m2_years.json")
COLS = ["year", "total_emissions", "nino34", "nino34_lag1", "growth_ppm"]


def build(df):
    df = df[COLS].dropna().sort_values("year")
    years = [{"year": int(r.year), "total_emissions_gtc": round(float(r.total_emissions), 4),
              "nino34": round(float(r.nino34), 4), "nino34_lag1": round(float(r.nino34_lag1), 4),
              "growth_ppm": round(float(r.growth_ppm), 3)} for r in df.itertuples()]
    return {"source": "Global Carbon Budget (emissions, atmospheric growth) and NOAA Nino 3.4, "
                      "via data/model_ready/m2_co2_growth.csv",
            "made_by": "src/data/export_m2_years.py", "years": years}


def main(argv=None):
    p = argparse.ArgumentParser(description="Real years for the CO2 Growth page")
    p.add_argument("--data", default=str(DATA))
    p.add_argument("--out", default=str(OUT))
    a = p.parse_args(argv)
    if not Path(a.data).exists():
        print(f"data file not found: {a.data}  (run `dvc pull` first)")
        return 2
    content = build(pd.read_csv(a.data, usecols=COLS))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(content, separators=(",", ":")))
    y = content["years"]
    print(f"saved {out}: {len(y)} years, {y[0]['year']}-{y[-1]['year']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
