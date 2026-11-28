
"""Build a serving package for a trained rainfall candidate.

The package is created at:
    candidate_dir/rain_package/

Forecast lookup rows are loaded from the prediction-feature dataset recorded
in candidate metadata. The latest three complete forecast origins are selected
dynamically, without relying on the historical END_YEAR.
"""

import argparse
import json
import shutil
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lightgbm as lgb
import numpy as np
import pandas as pd

import config
from training import train_lgbm as tl


SEASON_COVERS = {
    "DJF": "origin Dec-Feb, covers Jan-May",
    "MAM": "origin Mar-May, covers Apr-Aug",
    "JJA": "origin Jun-Aug, covers Jul-Nov",
    "SON": "origin Sep-Nov, covers Oct-Feb",
}


def resolve_path(path):
    """Resolve a candidate metadata path relative to the repository root."""

    path = Path(path)

    if not path.is_absolute():
        path = config.REPO_ROOT / path

    return path.resolve()


def cell_id(lat, lon):
    """Return the 1-degree square identifier."""

    return f"{np.floor(lat) + 0.5:.1f}_{np.floor(lon) + 0.5:.1f}"


def load_candidate(candidate_dir):
    candidate_dir = Path(candidate_dir).resolve()

    model_path = candidate_dir / "model.txt"
    feature_path = candidate_dir / "feature_list.json"
    metadata_path = candidate_dir / "metadata.json"

    for path in [model_path, feature_path, metadata_path]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing candidate file: {path}")

    booster = tl.load_booster(model_path)

    with open(feature_path, encoding="utf-8") as f:
        feature_data = json.load(f)

    features = feature_data.get("features")

    if not features:
        raise ValueError("Candidate feature list is empty.")

    with open(metadata_path, encoding="utf-8") as f:
        metadata = json.load(f)

    if metadata.get("features") != features:
        raise ValueError(
            "Candidate metadata features do not match feature_list.json."
        )

    if metadata.get("n_features") != len(features):
        raise ValueError(
            "Candidate metadata n_features does not match feature_list.json."
        )

    if not metadata.get("run_id"):
        raise ValueError("Candidate metadata has no run_id.")

    if metadata.get("registered_name") != config.REGISTERED_MODEL:
        raise ValueError(
            "Candidate registered_name does not match config.REGISTERED_MODEL."
        )

    if metadata.get("registered_version") is not None:
        raise ValueError("Candidate already has a registered version.")

    tl.check_feature_order(booster, features)

    return model_path, booster, features, metadata


def build_normals(keys):
    normals = pd.read_parquet(config.NORMALS_PATH)

    required = [
        "key",
        "origin_month",
        "target_mean_mm",
        "target_sd_mm",
    ]

    missing = set(required) - set(normals.columns)

    if missing:
        raise ValueError(
            f"Normals file is missing required columns: {sorted(missing)}"
        )

    normals = normals[required].copy()
    normals = normals.sort_values(
        ["key", "origin_month"]
    ).reset_index(drop=True)

    normal_keys = np.sort(normals["key"].unique())

    if not np.array_equal(normal_keys, keys):
        raise ValueError(
            "Normals and retained forecast grid have different grid points."
        )

    if len(normals) != len(keys) * 12:
        raise ValueError(
            "Expected exactly 12 target-normal rows per grid point."
        )

    if normals.duplicated(["key", "origin_month"]).any():
        raise ValueError("Normals contain duplicate key-origin_month rows.")

    if not normals.notna().all().all():
        raise ValueError("Normals contain missing values.")

    if not normals["origin_month"].between(1, 12).all():
        raise ValueError("Normals contain invalid origin months.")

    if not (normals["target_sd_mm"] >= config.SD_FLOOR).all():
        raise ValueError(
            "Target normal standard deviation is below the configured floor."
        )

    return normals


def build_points(keys):
    points_path = config.POINT_REGION_PATH

    if not points_path.is_file():
        raise FileNotFoundError(
            f"Point-region file not found: {points_path}"
        )

    point_region = pd.read_csv(points_path)

    required = [
        "key",
        "latitude",
        "longitude",
        "state",
        "region",
    ]

    missing = set(required) - set(point_region.columns)

    if missing:
        raise ValueError(
            f"Point-region file is missing columns: {sorted(missing)}"
        )

    points = point_region[
        point_region["key"].isin(keys)
    ].copy()

    points = points.sort_values("key").reset_index(drop=True)

    if len(points) != len(keys):
        raise ValueError(
            "Point metadata does not contain exactly the retained grid points."
        )

    if points["key"].duplicated().any():
        raise ValueError("Point metadata contains duplicate keys.")

    if not np.array_equal(
        points["key"].to_numpy(),
        keys,
    ):
        raise ValueError(
            "Point metadata keys do not match the expected grid ordering."
        )

    points["cell_id"] = [
        cell_id(lat, lon)
        for lat, lon in zip(
            points["latitude"],
            points["longitude"],
        )
    ]

    return points[
        [
            "key",
            "latitude",
            "longitude",
            "state",
            "region",
            "cell_id",
        ]
    ]


def load_prediction_features(candidate_metadata, keys, features):
    """Load prediction-ready rows created by build_retraining_data.py."""

    prediction_path_value = candidate_metadata.get(
        "prediction_features_path"
    )

    if not prediction_path_value:
        raise ValueError(
            "Candidate metadata is missing prediction_features_path. "
            "The refit workflow must record the prediction-ready Parquet path."
        )

    prediction_path = resolve_path(prediction_path_value)

    if not prediction_path.is_file():
        raise FileNotFoundError(
            f"Prediction-feature dataset not found: {prediction_path}"
        )

    required = ["key", "year", "month"] + list(features)

    available_columns = set(
        pd.read_parquet(prediction_path).columns
    )

    missing = set(required) - available_columns

    if missing:
        raise ValueError(
            "Prediction-feature dataset is missing columns: "
            f"{sorted(missing)}"
        )

    lookup = pd.read_parquet(
        prediction_path,
        columns=required,
    )

    if lookup.empty:
        raise ValueError("Prediction-feature dataset is empty.")

    if lookup[["key", "year", "month"]].isna().any().any():
        raise ValueError(
            "Prediction-feature dataset has missing identity columns."
        )

    if not pd.api.types.is_integer_dtype(lookup["year"]):
        raise ValueError("Prediction-feature year column must be integer.")

    if not pd.api.types.is_integer_dtype(lookup["month"]):
        raise ValueError("Prediction-feature month column must be integer.")

    if not lookup["month"].between(1, 12).all():
        raise ValueError(
            "Prediction-feature dataset contains invalid origin months."
        )

    if lookup.duplicated(["key", "year", "month"]).any():
        raise ValueError(
            "Prediction-feature dataset contains duplicate "
            "key-year-month rows."
        )

    if not np.isfinite(
        lookup[features].to_numpy(dtype="float64")
    ).all():
        raise ValueError(
            "Prediction-feature dataset contains missing or non-finite "
            "feature values."
        )

    prediction_keys = np.sort(lookup["key"].unique())

    if not np.array_equal(prediction_keys, keys):
        raise ValueError(
            "Prediction-feature dataset and serving normals have "
            "different grid points."
        )

    return lookup, prediction_path


def select_latest_complete_origins(lookup, keys):
    """Select the latest three origins containing every retained grid point."""

    expected_points = len(keys)
    complete_origins = []

    grouped = lookup.groupby(
        ["year", "month"],
        sort=True,
    )

    for (year, month), group in grouped:
        group_keys = np.sort(group["key"].to_numpy())

        if (
            len(group) == expected_points
            and np.array_equal(group_keys, keys)
        ):
            complete_origins.append((int(year), int(month)))

    if len(complete_origins) < 3:
        raise ValueError(
            "Fewer than three complete forecast origins were found. "
            f"Found {len(complete_origins)}; need 3."
        )

    return complete_origins[-3:]


def build_lookup(candidate_metadata, keys, features):
    lookup, prediction_path = load_prediction_features(
        candidate_metadata,
        keys,
        features,
    )

    origins = select_latest_complete_origins(
        lookup,
        keys,
    )

    origin_index = pd.MultiIndex.from_frame(
        lookup[["year", "month"]]
    )

    selected_index = pd.MultiIndex.from_tuples(
        origins,
        names=["year", "month"],
    )

    lookup = lookup.loc[
        origin_index.isin(selected_index)
    ].copy()

    lookup = lookup.sort_values(
        ["year", "month", "key"]
    ).reset_index(drop=True)

    expected_rows = len(origins) * len(keys)

    if len(lookup) != expected_rows:
        raise ValueError(
            "Selected lookup origins do not contain the expected "
            f"number of rows: {len(lookup)} instead of {expected_rows}."
        )

    if lookup.duplicated(["key", "year", "month"]).any():
        raise ValueError(
            "Selected lookup contains duplicate key-year-month rows."
        )

    if not lookup[features].notna().all().all():
        raise ValueError("Selected lookup contains missing feature values.")

    if not np.isfinite(
        lookup[features].to_numpy(dtype="float64")
    ).all():
        raise ValueError(
            "Selected lookup contains non-finite feature values."
        )

    lookup_origins = [
        f"{year}-{month:02d}"
        for year, month in origins
    ]

    print("Prediction-feature source:", prediction_path)
    print("Selected lookup origins:", lookup_origins)
    print("Selected lookup rows:", len(lookup))

    return lookup, lookup_origins, prediction_path


def build_skill_table(points):
    """Create the API-compatible table without claiming independent skill."""

    groups = [
        ("overall", "overall", ""),
    ]

    for region in sorted(points["region"].dropna().unique()):
        groups.append(
            ("region", f"region_{region}", "")
        )

    for season in ["DJF", "MAM", "JJA", "SON"]:
        groups.append(
            (
                "season",
                f"season_{season}",
                SEASON_COVERS[season],
            )
        )

    rows = []

    for group_type, group, covers in groups:
        rows.append({
            "group_type": group_type,
            "group": group,
            "val_skill": None,
            "test_skill": None,
            "test_lower_95": None,
            "test_upper_95": None,
            "has_skill": False,
            "covers": covers,
        })

    return pd.DataFrame(rows)


def build_metadata(
    candidate_metadata,
    features,
    points,
    lookup_origins,
    prediction_path,
):
    metadata = dict(candidate_metadata)

    metadata.update({
        "registered_name": config.REGISTERED_MODEL,
        "registered_version": None,
        "lightgbm_version": lgb.__version__,
        "n_features": len(features),
        "features": list(features),
        "target": (
            "3-month rainfall total for months t+1..t+3, "
            "standardized using training-derived target normals"
        ),
        "units": {
            "pred_z": "standard deviations",
            "pred_anom_mm": "mm",
            "pred_total_mm": "mm",
        },
        "normals": (
            "Per grid point and origin month; "
            "computed from training years 1901-2002; "
            "standard deviation floor 5 mm"
        ),
        "season_definition": "By forecast origin month t",
        "grid": (
            "0.25-degree IMD points; "
            "cell_id represents the containing 1-degree square"
        ),
        "prediction_features_path": str(prediction_path),
        "lookup_origins": lookup_origins,
        "n_points": int(len(points)),
        "has_skill": False,
        "val_skill": None,
        "test_skill": None,
        "test_range_95": None,
        "independent_evaluation": "not_performed",
        "evaluation_status": (
            "Full-period refit; in-sample diagnostic only. "
            "No independent candidate-versus-champion evaluation "
            "has been performed."
        ),
        "created": date.today().isoformat(),
    })

    return metadata


def build_package(candidate_dir):
    candidate_dir = Path(candidate_dir).resolve()

    if not candidate_dir.is_dir():
        raise FileNotFoundError(
            f"Candidate directory does not exist: {candidate_dir}"
        )

    package_dir = candidate_dir / "rain_package"

    if package_dir.exists():
        raise FileExistsError(
            f"{package_dir} already exists. "
            "Refusing to overwrite an existing package."
        )

    model_path, booster, features, candidate_metadata = (
        load_candidate(candidate_dir)
    )

    print("Candidate run:", candidate_metadata["run_id"])
    print("Features:", len(features))

    normals_source = pd.read_parquet(
        config.NORMALS_PATH,
        columns=["key"],
    )

    keys = np.sort(normals_source["key"].unique())

    if len(keys) == 0:
        raise ValueError("No grid points were found in the normals file.")

    normals = build_normals(keys)
    points = build_points(keys)

    lookup, lookup_origins, prediction_path = build_lookup(
        candidate_metadata,
        keys,
        features,
    )

    skill_table = build_skill_table(points)

    metadata = build_metadata(
        candidate_metadata,
        features,
        points,
        lookup_origins,
        prediction_path,
    )

    package_dir.mkdir(parents=True)

    shutil.copy2(
        model_path,
        package_dir / "model.txt",
    )

    with open(
        package_dir / "feature_list.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            {
                "features": list(features),
                "n_features": len(features),
                "target": "target_z",
            },
            f,
            indent=2,
        )

    normals.to_csv(
        package_dir / "normals.csv",
        index=False,
        float_format="%.4f",
    )

    points.to_csv(
        package_dir / "points.csv",
        index=False,
    )

    lookup.to_csv(
        package_dir / "lookup_latest.csv",
        index=False,
        float_format="%.9g",
    )

    skill_table.to_csv(
        package_dir / "skill_table.csv",
        index=False,
    )

    with open(
        package_dir / "metadata.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(metadata, f, indent=2)

    # Check that CSV serialization does not change model predictions.
    saved_lookup = pd.read_csv(
        package_dir / "lookup_latest.csv"
    )

    original_predictions = tl.predict_z(
        booster,
        lookup,
        features,
    )

    saved_predictions = tl.predict_z(
        booster,
        saved_lookup,
        features,
    )

    csv_diff = float(
        np.max(
            np.abs(
                original_predictions - saved_predictions
            )
        )
    )

    print("Lookup origins:", lookup_origins)
    print("Lookup rows:", len(lookup))
    print("Prediction difference after CSV round trip:", csv_diff)

    if csv_diff >= 1e-6:
        raise ValueError(
            "Lookup CSV round trip changed model predictions."
        )

    expected_files = {
        "model.txt",
        "feature_list.json",
        "metadata.json",
        "normals.csv",
        "points.csv",
        "lookup_latest.csv",
        "skill_table.csv",
    }

    actual_files = {
        path.name
        for path in package_dir.iterdir()
        if path.is_file()
    }

    if actual_files != expected_files:
        raise ValueError(
            f"Unexpected package contents: {actual_files}"
        )

    total_size = 0.0

    for path in sorted(package_dir.iterdir()):
        size_mb = path.stat().st_size / 1e6
        total_size += size_mb
        print(f"{path.name:22s} {size_mb:6.2f} MB")

    print(f"Total package size: {total_size:.2f} MB")

    if total_size >= 20:
        raise ValueError("Serving package exceeds 20 MB.")

    print("Package created:", package_dir)

    return package_dir


def main():
    parser = argparse.ArgumentParser(
        description="Build the serving package for a rainfall candidate."
    )

    parser.add_argument(
        "--candidate-dir",
        required=True,
        help="Path to the candidate directory.",
    )

    args = parser.parse_args()

    build_package(args.candidate_dir)


if __name__ == "__main__":
    main()