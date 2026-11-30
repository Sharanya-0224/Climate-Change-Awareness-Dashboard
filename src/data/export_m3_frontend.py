"""
data/export_m3_frontend.py

Saves what the India Temperature page (Model 3) needs, from the Model 3 training
table (data/model_ready/m3_india_temp.csv: IMD temperature on 1-degree squares,
CO2, El Nino):

    python3 src/data/export_m3_frontend.py

Writes frontend/public/data/m3_grid.json with:
    squares     every 1-degree square in the data (centre lat/lon), for the map
    years       the years in the data
    measured    per square, the measured YEARLY average anomaly (degC vs the
                square's 1961-1990 normal). A year gets a value only when all 12
                months are present; otherwise null. Nothing is filled in.
    months      per year and month: CO2 (ppm) and the four El Nino values. These are
                the same for every square, so they are stored once.
    natural_co2_ppm   CO2 in the first year (1951): the level the page's
                "natural only" line keeps CO2 at
    places      Indian cities and state capitals (PLACES below), each matched to the
                square it lies in. If that square is not in the data (coasts,
                islands), the nearest square within 1 degree is used and the place is
                marked own_square=false; places with no square that close are left out
                and listed when the script runs.

Needs `dvc pull` once. Sends nothing anywhere.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

DATA = Path("data/model_ready/m3_india_temp.csv")
OUT = Path("frontend/public/data/m3_grid.json")
COLS = ["year", "month", "cell_id", "lat", "lon", "tmean_anom", "co2_ppm",
        "nino_lag1", "nino_lag3", "nino_lag6", "nino_prev12_mean"]
NEAREST_MAX_DEG = 1.0

# (name, state or union territory, lat, lon): city centres, rounded to 0.01 degree
PLACES = [
    ("Delhi", "Delhi", 28.61, 77.21), ("Mumbai", "Maharashtra", 19.08, 72.88),
    ("Kolkata", "West Bengal", 22.57, 88.36), ("Chennai", "Tamil Nadu", 13.08, 80.27),
    ("Bengaluru", "Karnataka", 12.97, 77.59), ("Hyderabad", "Telangana", 17.39, 78.49),
    ("Ahmedabad", "Gujarat", 23.02, 72.57), ("Pune", "Maharashtra", 18.52, 73.86),
    ("Jaipur", "Rajasthan", 26.91, 75.79), ("Lucknow", "Uttar Pradesh", 26.85, 80.95),
    ("Kanpur", "Uttar Pradesh", 26.45, 80.33), ("Nagpur", "Maharashtra", 21.15, 79.09),
    ("Indore", "Madhya Pradesh", 22.72, 75.86), ("Bhopal", "Madhya Pradesh", 23.26, 77.41),
    ("Patna", "Bihar", 25.59, 85.14), ("Surat", "Gujarat", 21.17, 72.83),
    ("Vadodara", "Gujarat", 22.31, 73.18), ("Ludhiana", "Punjab", 30.90, 75.85),
    ("Amritsar", "Punjab", 31.63, 74.87), ("Chandigarh", "Chandigarh", 30.73, 76.78),
    ("Agra", "Uttar Pradesh", 27.18, 78.01), ("Varanasi", "Uttar Pradesh", 25.32, 82.97),
    ("Srinagar", "Jammu and Kashmir", 34.08, 74.80), ("Jammu", "Jammu and Kashmir", 32.73, 74.86),
    ("Leh", "Ladakh", 34.15, 77.58), ("Shimla", "Himachal Pradesh", 31.10, 77.17),
    ("Dehradun", "Uttarakhand", 30.32, 78.03), ("Guwahati", "Assam", 26.14, 91.74),
    ("Shillong", "Meghalaya", 25.58, 91.89), ("Imphal", "Manipur", 24.82, 93.94),
    ("Agartala", "Tripura", 23.83, 91.29), ("Aizawl", "Mizoram", 23.73, 92.72),
    ("Kohima", "Nagaland", 25.67, 94.11), ("Itanagar", "Arunachal Pradesh", 27.08, 93.61),
    ("Gangtok", "Sikkim", 27.33, 88.61), ("Bhubaneswar", "Odisha", 20.30, 85.82),
    ("Raipur", "Chhattisgarh", 21.25, 81.63), ("Ranchi", "Jharkhand", 23.34, 85.31),
    ("Thiruvananthapuram", "Kerala", 8.52, 76.94), ("Kochi", "Kerala", 9.93, 76.27),
    ("Kozhikode", "Kerala", 11.26, 75.78), ("Madurai", "Tamil Nadu", 9.93, 78.12),
    ("Coimbatore", "Tamil Nadu", 11.02, 76.96), ("Visakhapatnam", "Andhra Pradesh", 17.69, 83.22),
    ("Vijayawada", "Andhra Pradesh", 16.51, 80.65), ("Mangaluru", "Karnataka", 12.91, 74.86),
    ("Panaji", "Goa", 15.49, 73.83), ("Jodhpur", "Rajasthan", 26.24, 73.02),
    ("Bikaner", "Rajasthan", 28.02, 73.31), ("Jaisalmer", "Rajasthan", 26.92, 70.91),
    ("Port Blair", "Andaman and Nicobar Islands", 11.62, 92.73),
]


def cell_of(lat, lon):
    """Same rule as the API (service.grid_square): squares are centred on .5 values."""
    a, b = math.floor(lat) + 0.5, math.floor(lon) + 0.5
    return f"{a}_{b}", a, b


def match_places(squares, places=PLACES, max_deg=NEAREST_MAX_DEG):
    """Each place -> its square, or the nearest square within max_deg. Returns (kept, left_out)."""
    by_cell = {s["cell"]: s for s in squares}
    kept, left_out = [], []
    for name, state, lat, lon in places:
        cell, _, _ = cell_of(lat, lon)
        if cell in by_cell:
            kept.append({"name": name, "state": state, "lat": lat, "lon": lon, "cell": cell, "own_square": True})
            continue
        best = min(squares, key=lambda s: (s["lat"] - lat) ** 2 + (s["lon"] - lon) ** 2)
        if max(abs(best["lat"] - lat), abs(best["lon"] - lon)) <= max_deg:
            kept.append({"name": name, "state": state, "lat": best["lat"], "lon": best["lon"],
                         "cell": best["cell"], "own_square": False})
        else:
            left_out.append(name)
    return kept, left_out


def build(df):
    df = df[COLS].dropna(subset=["tmean_anom", "co2_ppm"])
    years = sorted(int(y) for y in df["year"].unique())
    squares = (df[["cell_id", "lat", "lon"]].drop_duplicates("cell_id").sort_values(["lat", "lon"]))
    squares = [{"cell": r.cell_id, "lat": float(r.lat), "lon": float(r.lon)} for r in squares.itertuples()]

    g = df.groupby(["cell_id", "year"])["tmean_anom"].agg(["mean", "count"])
    full = g[g["count"] == 12]["mean"]
    measured = {}
    for s in squares:
        vals = full.get(s["cell"])
        by_year = {} if vals is None else {int(y): round(float(v), 3) for y, v in vals.items()}
        measured[s["cell"]] = [by_year.get(y) for y in years]

    m = (df.groupby(["year", "month"])[["co2_ppm", "nino_lag1", "nino_lag3", "nino_lag6", "nino_prev12_mean"]]
         .first().reset_index().sort_values(["year", "month"]))
    months = [{"year": int(r.year), "month": int(r.month), "co2_ppm": round(float(r.co2_ppm), 2),
               "nino_lag1": round(float(r.nino_lag1), 4), "nino_lag3": round(float(r.nino_lag3), 4),
               "nino_lag6": round(float(r.nino_lag6), 4), "nino_prev12_mean": round(float(r.nino_prev12_mean), 4)}
              for r in m.itertuples()]
    natural = next(x["co2_ppm"] for x in months if x["year"] == years[0])

    places, left_out = match_places(squares)
    return {"source": "IMD gridded temperature (1-degree squares), NOAA CO2 and Nino 3.4, "
                      "via data/model_ready/m3_india_temp.csv",
            "anomaly_normal": "each square's 1961-1990 average",
            "made_by": "src/data/export_m3_frontend.py",
            "years": years, "squares": squares, "measured": measured, "months": months,
            "natural_co2_ppm": natural, "places": places}, left_out


def main(argv=None):
    p = argparse.ArgumentParser(description="Grid, measured values and places for the India Temperature page")
    p.add_argument("--data", default=str(DATA))
    p.add_argument("--out", default=str(OUT))
    a = p.parse_args(argv)
    if not Path(a.data).exists():
        print(f"data file not found: {a.data}  (run `dvc pull` first)")
        return 2
    content, left_out = build(pd.read_csv(a.data, usecols=COLS))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(content, separators=(",", ":")))
    near = [p["name"] for p in content["places"] if not p["own_square"]]
    print(f"saved {out}: {len(content['squares'])} squares, years {content['years'][0]}-{content['years'][-1]}, "
          f"{len(content['places'])} places, {out.stat().st_size / 1024:.0f} KB")
    if near:
        print(f"  using the nearest square for: {', '.join(near)}")
    if left_out:
        print(f"  left out (no square within {NEAREST_MAX_DEG} degree): {', '.join(left_out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
