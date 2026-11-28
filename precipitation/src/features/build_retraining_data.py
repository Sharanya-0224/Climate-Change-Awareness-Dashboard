
"""
Build prediction-ready and labelled retraining datasets for rain v2.

Historical monthly data and training normals remain the reference.
New monthly rainfall is appended without changing the eligible grid.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


SRC_DIR = Path(__file__).resolve().parents[1]
FEATURE_DIR = Path(__file__).resolve().parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

if str(FEATURE_DIR) not in sys.path:
    sys.path.insert(0, str(FEATURE_DIR))

import config
import build_features as bf


MONTHLY_COLUMNS = [
    "key",
    "year",
    "month",
    "rain_mm",
    "days_present",
    "days_expected",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build prediction-ready and labelled rainfall datasets."
    )

    parser.add_argument(
        "--incoming-monthly",
        type=Path,
        required=True,
        help="CSV or Parquet containing accumulated new monthly rainfall.",
    )

    parser.add_argument(
        "--historical-monthly",
        type=Path,
        default=config.MONTHLY_CLEAN_PATH,
    )

    parser.add_argument(
        "--indices-dir",
        type=Path,
        default=config.RAW,
    )

    parser.add_argument(
        "--point-region",
        type=Path,
        default=config.POINT_REGION_PATH,
    )

    parser.add_argument(
        "--feature-list",
        type=Path,
        default=config.FEATURE_PATH,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=config.PROCESSED / "retraining",
    )

    parser.add_argument(
        "--extension-path",
        type=Path,
        default=None,
        help=(
            "Cumulative incoming rainfall Parquet. "
            "Defaults to output-dir/monthly_rainfall_extension.parquet."
        ),
    )

    return parser.parse_args()


def read_table(path):
    path = Path(path)

    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)

    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)

    raise ValueError(f"Unsupported input format: {path}")



def load_feature_list(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        features = data
    elif isinstance(data, dict):
        features = (
            data.get("inputs")
            or data.get("features")
            or data.get("feature_names")
        )
    else:
        features = None

    if not isinstance(features, list) or not features:
        raise ValueError(
            "Could not find a valid feature list in the feature JSON."
        )

    return features


def load_monthly_data(path, source_name):
    df = read_table(path)

    missing = set(MONTHLY_COLUMNS) - set(df.columns)

    if missing:
        raise ValueError(
            f"{source_name} is missing columns: {sorted(missing)}"
        )

    df = df[MONTHLY_COLUMNS].copy()

    df["key"] = df["key"].astype("int64")
    df["year"] = df["year"].astype("int64")
    df["month"] = df["month"].astype("int64")

    if not df["month"].between(1, 12).all():
        raise ValueError(f"{source_name} contains invalid months.")

    if df.duplicated(["key", "year", "month"]).any():
        raise ValueError(
            f"{source_name} contains duplicate key-year-month rows."
        )

    return df


def load_and_combine_monthly(args):
    historical = load_monthly_data(
        args.historical_monthly,
        "Historical monthly dataset",
    )

    incoming = load_monthly_data(
        args.incoming_monthly,
        "Incoming monthly dataset",
    )

    historical_keys = np.sort(historical["key"].unique())

    historical_periods = pd.PeriodIndex(
        pd.to_datetime(
            historical["year"].astype(str)
            + "-"
            + historical["month"].astype(str).str.zfill(2)
        ),
        freq="M",
    )

    historical_last = historical_periods.max()

    incoming["period"] = pd.PeriodIndex(
        pd.to_datetime(
            incoming["year"].astype(str)
            + "-"
            + incoming["month"].astype(str).str.zfill(2)
        ),
        freq="M",
    )

    # Keep only grid points belonging to the historical model grid.
    incoming = incoming[
        incoming["key"].isin(historical_keys)
    ].copy()

    if incoming.empty:
        raise ValueError(
            "No incoming rainfall records match the historical eligible grid."
        )

    if (incoming["period"] <= historical_last).any():
        raise ValueError(
            "Incoming rainfall contains periods already covered by "
            "the historical dataset."
        )

    incoming = incoming.drop(columns="period")

    # Load the previously accumulated extension, if one exists.
    extension_path = args.extension_path

    if extension_path is None:
        extension_path = (
            args.output_dir / "monthly_rainfall_extension.parquet"
        )

    extension_path.parent.mkdir(parents=True, exist_ok=True)

    if extension_path.exists():
        previous_extension = load_monthly_data(
            extension_path,
            "Previously accumulated rainfall extension",
        )
    else:
        previous_extension = pd.DataFrame(
            columns=MONTHLY_COLUMNS
        )

    # Combine previous observations with the newly supplied observations.
    extension = pd.concat(
        [previous_extension, incoming],
        ignore_index=True,
    )

    extension["key"] = extension["key"].astype("int64")
    extension["year"] = extension["year"].astype("int64")
    extension["month"] = extension["month"].astype("int64")

    extension = extension[
        extension["key"].isin(historical_keys)
    ].copy()

    if extension.empty:
        raise ValueError("The cumulative rainfall extension is empty.")

    extension["period"] = pd.PeriodIndex(
        pd.to_datetime(
            extension["year"].astype(str)
            + "-"
            + extension["month"].astype(str).str.zfill(2)
        ),
        freq="M",
    )

    if (extension["period"] <= historical_last).any():
        raise ValueError(
            "The cumulative extension contains historical periods."
        )

    # Allow missing observations to be filled by later incoming data.
    # Reject genuinely conflicting non-missing values.
    duplicate_groups = extension.groupby(
        ["key", "year", "month"],
        sort=False,
    )

    value_columns = [
        "rain_mm",
        "days_present",
        "days_expected",
    ]

    for column in value_columns:
        conflicting = duplicate_groups[column].nunique(
            dropna=True
        )

        if (conflicting > 1).any():
            raise ValueError(
                "Conflicting overlapping rainfall observations found "
                f"in column '{column}'. Resolve the source records "
                "before continuing."
            )

    # GroupBy.first selects the first non-null value in each column.
    extension = (
        extension.groupby(
            ["key", "year", "month"],
            as_index=False,
            sort=False,
        )[value_columns]
        .first()
    )

    extension = extension.sort_values(
        ["key", "year", "month"]
    ).reset_index(drop=True)

    # Save only actual incoming observations, not generated placeholders.
    extension.to_parquet(
        extension_path,
        index=False,
    )

    extension["period"] = pd.PeriodIndex(
        pd.to_datetime(
            extension["year"].astype(str)
            + "-"
            + extension["month"].astype(str).str.zfill(2)
        ),
        freq="M",
    )

    # Use the latest month containing at least one observed rainfall value.
    observed = extension.loc[
        extension["rain_mm"].notna(),
        "period",
    ]

    if observed.empty:
        raise ValueError(
            "The cumulative extension contains no observed rainfall values."
        )

    first_new = extension["period"].min()
    latest_rain = observed.max()

    combined = pd.concat(
        [
            historical,
            extension.drop(columns="period"),
        ],
        ignore_index=True,
    )

    combined = combined.sort_values(
        ["key", "year", "month"]
    ).reset_index(drop=True)

    if combined.duplicated(
        ["key", "year", "month"]
    ).any():
        raise ValueError(
            "Combined rainfall contains duplicate key-year-month rows."
        )

    print("Cumulative extension:", extension_path)
    print("Cumulative extension rows:", len(extension))
    print("First extension period:", first_new)
    print("Latest observed rainfall period:", latest_rain)

    return combined, historical_keys, first_new, latest_rain


def complete_monthly_panel(df, keys, latest_period):
    """
    Create a continuous key-month panel.

    Missing observations remain NaN. No rainfall values are invented.
    The panel extends through December of the latest observed year.
    """

    end_year = latest_period.year

    periods = pd.period_range(
        f"{config.START_YEAR}-01",
        f"{end_year}-12",
        freq="M",
    )

    df = df.copy()

    df["period"] = pd.PeriodIndex(
        pd.to_datetime(
            df["year"].astype(str)
            + "-"
            + df["month"].astype(str).str.zfill(2)
        ),
        freq="M",
    )

    if df.duplicated(["key", "period"]).any():
        raise ValueError(
            "Monthly panel contains duplicate key-period records."
        )

    full_index = pd.MultiIndex.from_product(
        [keys, periods],
        names=["key", "period"],
    )

    panel = (
        df.set_index(["key", "period"])
        .reindex(full_index)
        .reset_index()
    )

    panel["year"] = panel["period"].dt.year.astype("int64")
    panel["month"] = panel["period"].dt.month.astype("int64")

    # Missing records represent unavailable observations, not zero rainfall.
    panel["days_present"] = panel["days_present"].fillna(0)
    panel["days_expected"] = panel["days_expected"].fillna(0)

    panel = panel[MONTHLY_COLUMNS]

    return panel.sort_values(
        ["key", "year", "month"]
    ).reset_index(drop=True)


def load_points(point_region_path, keys):
    points = pd.read_csv(point_region_path)

    required = {
        "key",
        "latitude",
        "longitude",
        "state",
        "region",
    }

    missing = required - set(points.columns)

    if missing:
        raise ValueError(
            f"Point-region file is missing columns: {sorted(missing)}"
        )

    points["key"] = points["key"].astype("int64")

    if points["key"].duplicated().any():
        raise ValueError("Point-region file contains duplicate keys.")

    points = points[points["key"].isin(keys)].copy()
    points = points.set_index("key").sort_index()

    if len(points) != len(keys):
        raise ValueError(
            "Point-region mapping does not contain every eligible key."
        )

    if points[["latitude", "longitude", "state", "region"]].isna().any().any():
        raise ValueError("Point-region mapping contains missing values.")

    if not set(points["region"].unique()).issubset(set(config.REGIONS)):
        raise ValueError("Point-region mapping contains unknown regions.")

    return points


def load_index_arrays(indices, end_year, latest_common_period):
    """
    Create full-length index arrays.

    Missing values after the latest common usable month are allowed.
    Missing values before that month are not allowed.
    """

    periods = pd.period_range(
        f"{config.START_YEAR}-01",
        f"{end_year}-12",
        freq="M",
    )

    indexed = indices.copy()
    indexed["period"] = pd.PeriodIndex(
        indexed["date"],
        freq="M",
    )

    if indexed["period"].duplicated().any():
        raise ValueError("Climate index data contains duplicate months.")

    indexed = indexed.set_index("period")

    arrays = {}

    for column in ["nino34", "dmi"]:
        if column not in indexed.columns:
            raise ValueError(f"Missing climate index: {column}")

        values = indexed[column].reindex(periods).to_numpy(
            dtype="float64"
        )

        latest_position = (
            latest_common_period.year - config.START_YEAR
        ) * 12 + latest_common_period.month - 1

        if not np.isfinite(values[:latest_position + 1]).all():
            raise ValueError(
                f"{column} contains missing values before the latest "
                "common usable month."
            )

        arrays[column] = values

    return arrays["nino34"], arrays["dmi"]


def get_latest_common_period(indices, rainfall_last):
    indices = indices.copy()

    indices["period"] = pd.PeriodIndex(
        indices["date"],
        freq="M",
    )

    latest_nino = indices.loc[
        indices["nino34"].notna(), "period"
    ].max()

    latest_dmi = indices.loc[
        indices["dmi"].notna(), "period"
    ].max()

    if pd.isna(latest_nino) or pd.isna(latest_dmi):
        raise ValueError("Could not determine latest climate index months.")

    latest_common = min(
        rainfall_last,
        latest_nino,
        latest_dmi,
    )

    if latest_common < pd.Period(
        f"{config.START_YEAR}-01",
        freq="M",
    ):
        raise ValueError("No usable common feature period.")

    return latest_common


def build_outputs(
    X,
    keys,
    points,
    inputs,
    nino,
    dmi,
    first_new_period,
    latest_rainfall_period,
    latest_common_period,
    output_dir,
):
    end_year = X.shape[1] // 12 + config.START_YEAR - 1

    mu_m, sd_m = bf.monthly_normals(
        X,
        config.TRAIN_END,
        config.SD_FLOOR,
    )

    mu_w, sd_w = bf.target_normals(
        X,
        config.TRAIN_END,
        config.SD_FLOOR,
    )

    arrays = bf.feature_arrays(
        X,
        mu_m,
        sd_m,
        nino,
        dmi,
    )

    first_position = (
        (first_new_period.year - config.START_YEAR) * 12
        + first_new_period.month - 1
    )

    last_position = (
        (latest_common_period.year - config.START_YEAR) * 12
        + latest_common_period.month - 1
    )

    positions = range(
        first_position,
        last_position + 1,
    )

    feature_rows = bf.rows_at(
        arrays,
        keys,
        points,
        positions,
        inputs,
    )

    finite_features = np.isfinite(
        feature_rows[inputs].to_numpy(dtype="float64")
    ).all(axis=1)

    prediction_rows = feature_rows.loc[
        finite_features
    ].copy().reset_index(drop=True)

    target_mm_array = bf.target_window(X)

    key_positions = {
        key: i for i, key in enumerate(keys)
    }

    row_key_positions = (
        feature_rows["key"].map(key_positions).to_numpy()
    )

    row_month_positions = (
        feature_rows["month"].to_numpy(dtype="int64") - 1
    )

    target_positions = (
        (feature_rows["year"].to_numpy(dtype="int64")
         - config.START_YEAR) * 12
        + feature_rows["month"].to_numpy(dtype="int64")
        - 1
    )

    target_mm = target_mm_array[
        row_key_positions,
        target_positions,
    ]

    target_mean = mu_w[
        row_key_positions,
        row_month_positions,
    ]

    target_sd = sd_w[
        row_key_positions,
        row_month_positions,
    ]

    labelled = feature_rows.copy()

    labelled["target_mm"] = target_mm
    labelled["target_mean"] = target_mean
    labelled["target_sd"] = target_sd

    labelled["target_z"] = (
        labelled["target_mm"] - labelled["target_mean"]
    ) / labelled["target_sd"]

    labelled["target_anom_mm"] = (
        labelled["target_mm"] - labelled["target_mean"]
    )

    label_columns = [
        "target_mm",
        "target_mean",
        "target_sd",
        "target_z",
        "target_anom_mm",
    ]

    finite_labels = np.isfinite(
        labelled[label_columns].to_numpy(dtype="float64")
    ).all(axis=1)

    finite_features = np.isfinite(
        labelled[inputs].to_numpy(dtype="float64")
    ).all(axis=1)

    labelled = labelled.loc[
        finite_labels & finite_features
    ].copy()

    labelled = labelled[
        [
            "key",
            "state",
            "region",
            "year",
            "month",
            "target_z",
            "target_mm",
            "target_mean",
            "target_sd",
            "target_anom_mm",
        ] + list(inputs)
    ].reset_index(drop=True)

    prediction_rows = prediction_rows[
        [
            "key",
            "state",
            "region",
            "year",
            "month",
        ] + list(inputs)
    ]

    output_dir.mkdir(parents=True, exist_ok=True)

    latest_tag = str(latest_common_period)

    prediction_path = (
        output_dir / f"rain_prediction_features_{latest_tag}.parquet"
    )

    labelled_path = (
        output_dir / f"rain_labelled_retraining_{latest_tag}.parquet"
    )

    prediction_rows.to_parquet(
        prediction_path,
        index=False,
    )

    labelled.to_parquet(
        labelled_path,
        index=False,
    )

    metadata = {
        "historical_dataset": str(config.MONTHLY_CLEAN_PATH),
        "feature_source": "precipitation/src/features/build_features.py",
        "start_year": config.START_YEAR,
        "historical_end_year": config.END_YEAR,
        "training_end_year": config.TRAIN_END,
        "latest_rainfall_period": str(latest_rainfall_period),
        "first_new_period": str(first_new_period),
        "latest_common_feature_period": latest_tag,
        "eligible_grid_points": int(len(keys)),
        "feature_count": int(len(inputs)),
        "features": list(inputs),
        "prediction_rows": int(len(prediction_rows)),
        "labelled_rows": int(len(labelled)),
        "prediction_file": str(prediction_path),
        "labelled_file": str(labelled_path),
        "normals": "recomputed only from the original training years",
    }

    metadata_path = output_dir / f"rain_retraining_metadata_{latest_tag}.json"

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    return prediction_rows, labelled, metadata_path


def main():
    args = parse_args()

    print("Loading historical and incoming rainfall data...")

    combined, historical_keys, first_new, latest_rain = (
        load_and_combine_monthly(args)
    )

    print("Historical eligible grid points:", len(historical_keys))
    print("Incoming rainfall period:", first_new, "to", latest_rain)

    print("Preparing continuous monthly rainfall panel...")

    combined = complete_monthly_panel(
        combined,
        historical_keys,
        latest_rain,
    )

    print("Applying existing rainfall cleaning rules...")

    cleaned, dropped_keys = bf.clean_zero_fill(
        combined,
        config.TRAIN_END,
        config.MIN_VALID_TRAIN_YEARS,
    )

    retained_keys = np.sort(cleaned["key"].unique())

    if not np.array_equal(retained_keys, historical_keys):
        raise ValueError(
            "Eligible grid changed after cleaning. "
            "The new dataset must retain the historical model grid."
        )

    print("Eligible grid retained:", len(retained_keys))

    print("Preparing monthly rainfall matrix...")

    end_year = int(cleaned["year"].max())

    keys, X = bf.monthly_matrix(
        cleaned,
        end_year,
    )

    if not np.array_equal(keys, historical_keys):
        raise ValueError("Monthly matrix grid differs from historical grid.")

    print("Monthly matrix shape:", X.shape)

    print("Loading climate indices...")

    indices = bf.load_indices(args.indices_dir)

    latest_common = get_latest_common_period(
        indices,
        latest_rain,
    )

    print("Latest common feature month:", latest_common)

    nino, dmi = load_index_arrays(
        indices,
        end_year,
        latest_common,
    )

    print("Loading point-region mapping and feature list...")

    points = load_points(
        args.point_region,
        keys,
    )

    inputs = load_feature_list(args.feature_list)

    print("Building prediction and labelled datasets...")

    prediction_rows, labelled_rows, metadata_path = build_outputs(
        X=X,
        keys=keys,
        points=points,
        inputs=inputs,
        nino=nino,
        dmi=dmi,
        first_new_period=first_new,
        latest_common_period=latest_common,
        latest_rainfall_period=latest_rain,
        output_dir=args.output_dir,
    )

    print("\nBuild completed.")
    print("Prediction-ready rows:", len(prediction_rows))
    print("Labelled retraining rows:", len(labelled_rows))
    print("Prediction-ready feature columns:", len(inputs))
    print("Metadata:", metadata_path)


if __name__ == "__main__":
    main()
