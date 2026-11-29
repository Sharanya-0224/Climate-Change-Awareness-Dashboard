"""
Generate a simulated incoming monthly rainfall dataset for Version 3 pipeline verification.

Writes to precipitation/data/processed/retraining_sim_v3/ so the real 2026 dataset
in precipitation/data/processed/retraining/ remains untouched for the Version 4 demo.
"""

import argparse
import calendar
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import config

MONTHLY_COLUMNS = [
    "key",
    "year",
    "month",
    "rain_mm",
    "days_present",
    "days_expected",
]

DEFAULT_OUT_PATH = (
    config.PROCESSED
    / "retraining_sim_v3"
    / "simulated_incoming_monthly_2026.parquet"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build simulated incoming monthly rainfall data for v3 verification."
    )
    parser.add_argument(
        "--historical-monthly",
        type=Path,
        default=config.MONTHLY_CLEAN_PATH,
        help="Historical cleaned monthly rainfall parquet.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Output parquet path for the simulated incoming monthly data.",
    )
    parser.add_argument(
        "--target-year",
        type=int,
        default=2026,
        help="Year to assign to the simulated incoming months.",
    )
    parser.add_argument(
        "--end-month",
        type=int,
        default=10,
        help="Last month to generate (10 allows 3-month targets through July).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible simulation.",
    )
    return parser.parse_args()


def build_simulated_months(historical, target_year, end_month, seed):
    rng = np.random.default_rng(seed)

    # use recent decade as a realistic spatial template for each calendar month
    max_hist_year = int(historical["year"].max())
    recent = historical[historical["year"] >= max_hist_year - 9].copy()
    eligible_keys = np.sort(historical["key"].unique())

    parts = []
    for month in range(1, end_month + 1):
        month_df = recent[recent["month"] == month]
        avail_years = np.sort(month_df["year"].unique())
        chosen_year = int(rng.choice(avail_years))

        template = (
            month_df[month_df["year"] == chosen_year]
            .set_index("key")
            .reindex(eligible_keys)
        )

        # fill any rare missing template cell with that cell's recent monthly median
        if template["rain_mm"].isna().any():
            medians = month_df.groupby("key")["rain_mm"].median()
            template["rain_mm"] = template["rain_mm"].fillna(
                template.index.to_series().map(medians)
            ).fillna(0.0)

        # apply mild multiplicative jitter while preserving zero-rain dry cells
        scale = np.clip(rng.normal(1.02, 0.08, size=len(eligible_keys)), 0.75, 1.30)
        sim_rain = np.maximum(0.0, template["rain_mm"].to_numpy(dtype="float64") * scale)

        days = calendar.monthrange(target_year, month)[1]
        parts.append(
            pd.DataFrame(
                {
                    "key": eligible_keys.astype("int64"),
                    "year": np.full(len(eligible_keys), target_year, dtype="int64"),
                    "month": np.full(len(eligible_keys), month, dtype="int64"),
                    "rain_mm": np.round(sim_rain, 4),
                    "days_present": np.full(len(eligible_keys), days, dtype="int64"),
                    "days_expected": np.full(len(eligible_keys), days, dtype="int64"),
                }
            )
        )

    out = pd.concat(parts, ignore_index=True)
    return out[MONTHLY_COLUMNS].sort_values(["key", "year", "month"]).reset_index(drop=True)


def main():
    args = parse_args()

    if not args.historical_monthly.exists():
        raise FileNotFoundError(
            f"Historical monthly dataset not found: {args.historical_monthly}"
        )

    historical = pd.read_parquet(args.historical_monthly)
    simulated = build_simulated_months(
        historical=historical,
        target_year=args.target_year,
        end_month=args.end_month,
        seed=args.seed,
    )

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    simulated.to_parquet(args.output_path, index=False)

    print("Simulated v3 incoming monthly data written:", args.output_path)
    print("Rows:", len(simulated))
    print("Unique grid points:", simulated["key"].nunique())
    print("Periods:", f"{args.target_year}-01 to {args.target_year}-{args.end_month:02d}")
    print("Mean rain_mm:", round(float(simulated["rain_mm"].mean()), 3))


if __name__ == "__main__":
    main()