
"""Build a serving package for a trained rainfall candidate.

The package is created at:
    candidate_dir/rain_package/

Run from the repository root:
    python3 precipitation/src/training/package_model.py --candidate-dir <candidate_dir>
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
from evaluation.metrics import get_season
from features import build_features as bf
from training import train_lgbm as tl


SEASON_COVERS = {
    "DJF": "origin Dec-Feb, covers Jan-May",
    "MAM": "origin Mar-May, covers Apr-Aug",
    "JJA": "origin Jun-Aug, covers Jul-Nov",
    "SON": "origin Sep-Nov, covers Oct-Feb",
}


def cell_id(lat, lon):
    """Return the 1-degree square identifier."""
    return f"{np.floor(lat) + 0.5:.1f}_{np.floor(lon) + 0.5:.1f}"


def load_candidate(candidate_dir):
    candidate_dir = Path(candidate_dir)

    model_path = candidate_dir / "model.txt"
    feature_path = candidate_dir / "feature_list.json"
    metadata_path = candidate_dir / "metadata.json"

    for path in [model_path, feature_path, metadata_path]:
        assert path.is_file(), f"Missing candidate file: {path}"

    booster = tl.load_booster(model_path)

    with open(feature_path) as f:
        features = json.load(f)["features"]

    with open(metadata_path) as f:
        metadata = json.load(f)

    assert metadata.get("features") == features, (
        "Candidate metadata features do not match feature_list.json."
    )
    assert metadata.get("n_features") == len(features), (
        "Candidate metadata n_features does not match feature_list.json."
    )
    assert metadata.get("run_id"), "Candidate metadata has no run_id."
    assert metadata.get("registered_name") == config.REGISTERED_MODEL, (
        "Candidate registered_name does not match config.REGISTERED_MODEL."
    )
    assert metadata.get("registered_version") is None, (
        "Candidate already has a registered version."
    )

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

    assert set(required).issubset(normals.columns), (
        "Normals file is missing required columns."
    )

    normals = normals[required].copy()
    normals = normals.sort_values(
        ["key", "origin_month"]
    ).reset_index(drop=True)

    assert np.array_equal(
        np.sort(normals["key"].unique()),
        keys,
    ), "Normals and monthly data have different grid points."

    assert len(normals) == len(keys) * 12, (
        "Expected exactly 12 target-normal rows per grid point."
    )

    assert normals.notna().all().all(), (
        "Normals contain missing values."
    )

    assert (normals["target_sd_mm"] >= config.SD_FLOOR).all(), (
        "Target normal standard deviation is below the configured floor."
    )

    return normals


def build_points(keys):
    points = bf.get_points(
        config.RAIN_2025_PATH,
        config.POINT_REGION_PATH,
    )

    points = points[points["key"].isin(keys)].copy()

    points = points.sort_values("key").reset_index(drop=True)

    assert len(points) == len(keys), (
        "Point metadata does not contain exactly the retained grid points."
    )

    assert points["key"].is_unique, (
        "Point metadata contains duplicate keys."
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


def find_latest_complete_origins(arrays, features):
    """Find the latest three origins with complete feature values."""

    complete_origins = []

    for year in range(config.START_YEAR, config.END_YEAR + 1):
        for month in range(1, 13):
            position = bf.position(year, month)

            if position >= next(iter(arrays.values())).shape[1]:
                continue

            complete = all(
                np.isfinite(arrays[feature][:, position]).all()
                for feature in features
            )

            if complete:
                complete_origins.append((year, month, position))

    assert len(complete_origins) >= 1, (
        "No complete forecast origins were found."
    )

    return complete_origins[-3:]


def build_lookup(keys, points, features):
    monthly = pd.read_parquet(config.MONTHLY_CLEAN_PATH)

    monthly_keys, X = bf.monthly_matrix(
        monthly,
        config.END_YEAR,
    )

    keys = np.asarray(keys)
    monthly_keys = np.asarray(monthly_keys)

    assert np.array_equal(monthly_keys, keys), (
        "Monthly data and normals have different point ordering."
    )

    mu_m, sd_m = bf.monthly_normals(
        X,
        config.TRAIN_END,
        config.SD_FLOOR,
    )

    indices = bf.load_indices(config.RAW)

    nino = bf.idx_series(
        indices,
        "nino34",
        config.END_YEAR,
    )

    dmi = bf.idx_series(
        indices,
        "dmi",
        config.END_YEAR,
    )

    arrays = bf.feature_arrays(
        X,
        mu_m,
        sd_m,
        nino,
        dmi,
    )

    derived_features = {
        "lat",
        "lon",
        "month_sin",
        "month_cos",
        "region_northwest",
        "region_central",
        "region_south_peninsula",
        "region_east_northeast",
    }

    temporal_features = [
        feature for feature in features
        if feature not in derived_features
    ]

    missing = set(temporal_features) - set(arrays)

    assert not missing, (
        f"Temporal feature arrays are missing: {sorted(missing)}"
    )

    origins = find_latest_complete_origins(
        arrays,
        temporal_features,
    )

    positions = [item[2] for item in origins]

    points_index = points.set_index("key")

    lookup = bf.rows_at(
        arrays,
        keys,
        points_index,
        positions,
        features,
    )

    lookup = lookup[
        ["key", "year", "month"] + list(features)
    ].copy()

    lookup = lookup.sort_values(
        ["year", "month", "key"]
    ).reset_index(drop=True)

    assert not lookup.empty, "Lookup table is empty."

    assert lookup[features].notna().all().all(), (
        "Lookup table contains missing feature values."
    )

    assert np.isfinite(
        lookup[features].to_numpy(dtype="float64")
    ).all(), "Lookup table contains non-finite feature values."

    return lookup, [
        f"{year}-{month:02d}"
        for year, month, _ in origins
    ]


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


def build_metadata(candidate_metadata, features, points, lookup_origins):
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

    assert candidate_dir.is_dir(), (
        f"Candidate directory does not exist: {candidate_dir}"
    )

    package_dir = candidate_dir / "rain_package"

    assert not package_dir.exists(), (
        f"{package_dir} already exists. "
        "Refusing to overwrite an existing package."
    )

    model_path, booster, features, candidate_metadata = (
        load_candidate(candidate_dir)
    )

    print("Candidate run:", candidate_metadata["run_id"])
    print("Features:", len(features))

    normals = build_normals(
        np.sort(
            pd.read_parquet(
                config.NORMALS_PATH,
                columns=["key"],
            )["key"].unique()
        )
    )

    keys = np.sort(normals["key"].unique())

    points = build_points(keys)

    lookup, lookup_origins = build_lookup(
        keys,
        points,
        features,
    )

    skill_table = build_skill_table(points)

    metadata = build_metadata(
        candidate_metadata,
        features,
        points,
        lookup_origins,
    )

    package_dir.mkdir(parents=True)

    shutil.copy2(
        model_path,
        package_dir / "model.txt",
    )

    with open(package_dir / "feature_list.json", "w") as f:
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

    with open(package_dir / "metadata.json", "w") as f:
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

    assert csv_diff < 1e-6, (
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

    assert actual_files == expected_files, (
        f"Unexpected package contents: {actual_files}"
    )

    total_size = 0.0

    for path in sorted(package_dir.iterdir()):
        size_mb = path.stat().st_size / 1e6
        total_size += size_mb
        print(f"{path.name:22s} {size_mb:6.2f} MB")

    print(f"Total package size: {total_size:.2f} MB")
    assert total_size < 20, "Serving package exceeds 20 MB."

    print("Package created:", package_dir)

    return package_dir


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--candidate-dir",
        required=True,
        help="Path to the candidate directory containing model.txt.",
    )

    args = parser.parse_args()

    build_package(args.candidate_dir)


if __name__ == "__main__":
    main()