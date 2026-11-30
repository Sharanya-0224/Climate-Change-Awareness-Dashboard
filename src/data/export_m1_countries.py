"""
data/export_m1_countries.py

Saves the country list for the dropdown on the Country Emissions page.

    python3 src/data/export_m1_countries.py

For every country in the Model 1 training table (data/model_ready/m1_emissions.csv,
Our World in Data, countries only, 1965-2022) it keeps:
    last_year, co2_last_mt     the last known yearly emissions (what the form needs)
    history                    [year, co2 Mt, population (millions), GDP per person]
                               from 1990 on: the chart's real past, and the
                               "use its own last N years" button (changes are ratios,
                               so the GDP unit does not matter)

Values are copied from the table, never filled in: a country appears only with the
years it has. Writes frontend/public/data/m1_countries.json. Needs `dvc pull` once.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

DATA = Path("data/model_ready/m1_emissions.csv")
OUT = Path("frontend/public/data/m1_countries.json")
HISTORY_FROM = 1990          # 30+ years back from 2022: enough for a 30-year "own trend"
COLS = ["country", "iso_code", "year", "co2", "log_population", "log_gdp_per_capita"]


def build(df, history_from=HISTORY_FROM):
    df = df[COLS].dropna().sort_values(["country", "year"])
    countries = []
    for (name, iso), g in df.groupby(["country", "iso_code"], sort=True):
        last = g.iloc[-1]
        hist = g[g.year >= history_from]
        countries.append({
            "country": name, "iso": iso,
            "last_year": int(last.year), "co2_last_mt": round(float(last.co2), 3),
            "history": [[int(r.year), round(float(r.co2), 3),
                         round(math.exp(r.log_population) / 1e6, 4),
                         round(math.exp(r.log_gdp_per_capita), 1)] for r in hist.itertuples()]})
    years = f"{int(df.year.min())}-{int(df.year.max())}"
    return {"source": "Our World in Data CO2 dataset (data/model_ready/m1_emissions.csv)",
            "data_years": years, "history_columns": ["year", "co2_mt", "population_millions", "gdp_per_person"],
            "made_by": "src/data/export_m1_countries.py", "countries": countries}


def main(argv=None):
    p = argparse.ArgumentParser(description="Country list for the Country Emissions page")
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
    print(f"saved {out}: {len(content['countries'])} countries, data {content['data_years']}, "
          f"{out.stat().st_size / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
