"""
monitoring/models/rain.py

Monitoring contract for the rainfall forecasting model (key: "rain",
registered as rain_v2_3month_lgbm).

Exposes the shared monitoring interface used by drift_check.py, simulate.py,
and retrain_trigger.py:
  - MONITORED_COLUMNS     8 rainfall and climate-index features
  - GROUP_COLUMNS         ["region", "season"] for matched-reference drift checks
  - load_reference()      5,000-row historical reference table (with region & season)
  - prepare_current(df)   adds region and season to prediction-log rows from lat/lon/month
  - scenario_requests()   generates valid POST /rain/predict payloads for normal & drift
  - RETRAIN_COMMAND       invokes precipitation/src/training/run_retraining.py
"""
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import re
import hashlib
import json

KEY = "rain"
MAX_REFERENCE_ROWS = 5000
MIN_ROWS = 1000
DATASET_DVC_PATH = Path("precipitation/data/processed/rain_v2_3month_dataset_02.parquet.dvc")
RETRAINING_DVC_DIR = Path("precipitation/data/processed/retraining")

def _read_dvc_md5(path: Path):
    text = path.read_text(encoding="utf-8")
    match = re.search(r"md5:\s*([0-9a-fA-F]{32})", text)
    return match.group(1) if match else None


def current_data_fingerprint():
    """Return rain's training data fingerprint from git-tracked .dvc files.

    - With only the base 1901-2025 dataset tracked, returns its exact md5
      (matching v2's `dataset_md5` tag -> `new data? no`).
    - Once a 2026 retraining `.dvc` file is added under `retraining/`, returns a
      deterministic combined md5 -> `new data? YES` on both laptop and GitHub Actions.
    - Never raises; returns None if the base `.dvc` file is missing.
    """
    try:
        base_md5 = _read_dvc_md5(DATASET_DVC_PATH)
        if not base_md5:
            return None

        extra_hashes = {}
        if RETRAINING_DVC_DIR.is_dir():
            for dvc_file in sorted(RETRAINING_DVC_DIR.glob("*.dvc")):
                md5 = _read_dvc_md5(dvc_file)
                if md5:
                    extra_hashes[dvc_file.name] = md5

        if not extra_hashes:
            return base_md5

        payload = {"base": base_md5, **extra_hashes}
        return hashlib.md5(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()
    except Exception:
        return None
    
MAX_SNAP_DEG = 0.25
SEED = 42

MONITORED_COLUMNS = [
    "rain_z_t",
    "rain_z_roll3",
    "rain_z_roll6",
    "nino34_t",
    "nino34_mean3",
    "nino34_chg3",
    "dmi_t",
    "dmi_mean3",
]
GROUP_COLUMNS = ["region", "season"]

# Standard IMD meteorological seasons by origin month.
# If your reference dataset assigns December (12) to "winter" instead of "post_monsoon",
# change 12: "post_monsoon" to 12: "winter" below.
MONTH_TO_SEASON = {
    1: "winter",
    2: "winter",
    3: "pre_monsoon",
    4: "pre_monsoon",
    5: "pre_monsoon",
    6: "monsoon",
    7: "monsoon",
    8: "monsoon",
    9: "monsoon",
    10: "post_monsoon",
    11: "post_monsoon",
    12: "winter",
}
SEASON_TO_MONTHS = {}
for _m, _s in MONTH_TO_SEASON.items():
    SEASON_TO_MONTHS.setdefault(_s, []).append(_m)

DEFAULT_REFERENCE_PATH = Path("reports/monitoring/rain/reference_dataset.parquet")
DEFAULT_DRIFT_PATH = Path("precipitation/data/processed/2026_drift_dataset.parquet")
DEFAULT_INCOMING_MONTHLY = (
    "precipitation/data/processed/retraining/monthly_rainfall_extension.parquet"
)

# Matches RainPredictRequest bounds in src/api/rain_router.py
_BOUNDS = {
    "rain_z_t": (-5.0, 80.0),
    "rain_z_lag1": (-5.0, 80.0),
    "rain_z_roll3": (-4.0, 30.0),
    "rain_z_roll6": (-4.0, 15.0),
    "nino34_t": (-3.5, 3.5),
    "nino34_lag1": (-3.5, 3.5),
    "nino34_lag2": (-3.5, 3.5),
    "nino34_lag3": (-3.5, 3.5),
    "nino34_mean3": (-3.5, 3.5),
    "nino34_chg3": (-3.0, 3.0),
    "dmi_t": (-2.5, 2.5),
    "dmi_lag1": (-2.5, 2.5),
    "dmi_lag2": (-2.5, 2.5),
    "dmi_lag3": (-2.5, 2.5),
    "dmi_mean3": (-2.5, 2.5),
}


def reference_path() -> Path:
    return Path(os.getenv("MONITORING_RAIN_REF_PATH", str(DEFAULT_REFERENCE_PATH)))


def drift_dataset_path() -> Path:
    return Path(os.getenv("MONITORING_RAIN_DRIFT_PATH", str(DEFAULT_DRIFT_PATH)))


def points_path() -> Path:
    """Locate points.csv from RAIN_MODEL_DIR if available, else root rain_package/."""
    env_dir = os.getenv("RAIN_MODEL_DIR")
    if env_dir:
        candidate = Path(env_dir) / "points.csv"
        if candidate.exists():
            return candidate
    for candidate in (Path("model_store/rain/points.csv"), Path("rain_package/points.csv")):
        if candidate.exists():
            return candidate
    raise SystemExit(
        "points.csv not found in RAIN_MODEL_DIR, model_store/rain/, or rain_package/."
    )


@lru_cache(maxsize=4)
def _load_points(path_str: str) -> pd.DataFrame:
    df = pd.read_csv(path_str)[["latitude", "longitude", "region"]].dropna()
    df["latitude"] = df["latitude"].astype(float)
    df["longitude"] = df["longitude"].astype(float)
    df["region"] = df["region"].astype(str)
    return df.reset_index(drop=True)


def _read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(
            f"{path} not found. Run `dvc pull` first (or set MONITORING_RAIN_REF_PATH)."
        )
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


@lru_cache(maxsize=4)
def _reference_table(path_str: str) -> pd.DataFrame:
    cols = MONITORED_COLUMNS + GROUP_COLUMNS
    df = _read_table(Path(path_str))
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SystemExit(f"rain reference table {path_str} is missing column(s): {missing}")
    df = df[cols].dropna().copy()
    for c in MONITORED_COLUMNS:
        df[c] = df[c].astype(float)
    for c in GROUP_COLUMNS:
        df[c] = df[c].astype(str)
    if len(df) > MAX_REFERENCE_ROWS:
        df = df.sample(MAX_REFERENCE_ROWS, random_state=SEED)
    return df.reset_index(drop=True)


def load_reference() -> pd.DataFrame:
    """Return the reference dataset containing MONITORED_COLUMNS + GROUP_COLUMNS."""
    return _reference_table(str(reference_path())).copy()


def _snap_regions(lats: np.ndarray, lons: np.ndarray, pts: pd.DataFrame) -> list:
    plat = pts["latitude"].to_numpy(float)
    plon = pts["longitude"].to_numpy(float)
    regions = pts["region"].to_numpy()
    out = []
    for lat, lon in zip(lats, lons):
        if not (np.isfinite(lat) and np.isfinite(lon)):
            out.append(np.nan)
            continue
        dist2 = (plat - lat) ** 2 + (plon - lon) ** 2
        i = int(np.argmin(dist2))
        if np.sqrt(dist2[i]) > MAX_SNAP_DEG:
            out.append(np.nan)
        else:
            out.append(str(regions[i]))
    return out


def prepare_current(df: pd.DataFrame) -> pd.DataFrame:
    """Add `region` (from lat/lon via points.csv) and `season` (from month) to log rows."""
    out = df.copy()
    if "region" not in out.columns or out["region"].isna().any():
        if "lat" not in out.columns or "lon" not in out.columns:
            raise SystemExit("rain prediction log must include 'lat' and 'lon' to derive region")
        pts = _load_points(str(points_path()))
        lats = pd.to_numeric(out["lat"], errors="coerce").to_numpy(float)
        lons = pd.to_numeric(out["lon"], errors="coerce").to_numpy(float)
        derived_regions = _snap_regions(lats, lons, pts)
        if "region" not in out.columns:
            out["region"] = derived_regions
        else:
            out["region"] = out["region"].fillna(pd.Series(derived_regions, index=out.index))

    if "season" not in out.columns or out["season"].isna().any():
        if "month" not in out.columns:
            raise SystemExit("rain prediction log must include 'month' to derive season")
        months = pd.to_numeric(out["month"], errors="coerce")
        derived_seasons = months.map(
            lambda m: MONTH_TO_SEASON.get(int(m)) if pd.notna(m) else np.nan
        )
        if "season" not in out.columns:
            out["season"] = derived_seasons
        else:
            out["season"] = out["season"].fillna(derived_seasons)

    return out


def _clip(name: str, value: float) -> float:
    lo, hi = _BOUNDS[name]
    return round(float(np.clip(float(value), lo, hi)), 4)


def _load_drift_source() -> pd.DataFrame:
    path = drift_dataset_path()
    if path.exists():
        cols = MONITORED_COLUMNS + GROUP_COLUMNS
        df = _read_table(path)
        if all(c in df.columns for c in cols):
            return df[cols].dropna().reset_index(drop=True)
    return pd.DataFrame()


def scenario_requests(scenario: str, n: int, seed=None):
    """Generate `n` valid POST /rain/predict requests for 'normal' or 'drift'."""
    if scenario not in ("normal", "drift"):
        raise ValueError(f"scenario must be 'normal' or 'drift', not '{scenario}'")

    n = int(n)
    rng = np.random.default_rng(seed)
    pts = _load_points(str(points_path()))
    pts_by_region = {
        reg: grp[["latitude", "longitude"]].to_numpy(float)
        for reg, grp in pts.groupby("region")
    }
    all_pts = pts[["latitude", "longitude"]].to_numpy(float)

    use_synthetic_shift = False
    if scenario == "normal":
        source = load_reference()
    else:
        source = _load_drift_source()
        if source.empty:
            source = load_reference()
            use_synthetic_shift = True

    idx = rng.integers(0, len(source), size=n)
    sampled = source.iloc[idx].reset_index(drop=True)

    requests = []
    for _, row in sampled.iterrows():
        reg = str(row["region"])
        sea = str(row["season"])
        coords = pts_by_region.get(reg, all_pts)
        lat, lon = coords[int(rng.integers(0, len(coords)))]
        months = SEASON_TO_MONTHS.get(sea, [6])
        month = int(months[int(rng.integers(0, len(months)))])

        rain_z_t = float(row["rain_z_t"])
        rain_z_roll3 = float(row["rain_z_roll3"])
        rain_z_roll6 = float(row["rain_z_roll6"])
        nino34_t = float(row["nino34_t"])
        nino34_mean3 = float(row["nino34_mean3"])
        nino34_chg3 = float(row["nino34_chg3"])
        dmi_t = float(row["dmi_t"])
        dmi_mean3 = float(row["dmi_mean3"])

        if use_synthetic_shift:
            rain_z_t += float(rng.uniform(2.5, 5.0))
            rain_z_roll3 += float(rng.uniform(2.0, 4.0))
            rain_z_roll6 += float(rng.uniform(1.5, 3.0))
            nino34_t = float(rng.uniform(1.8, 2.8))
            nino34_mean3 = float(rng.uniform(1.6, 2.6))
            nino34_chg3 = float(rng.uniform(0.8, 1.8))
            dmi_t = float(rng.uniform(0.9, 1.8))
            dmi_mean3 = float(rng.uniform(0.8, 1.6))

        body = {
            "lat": round(float(lat), 4),
            "lon": round(float(lon), 4),
            "month": month,
            "rain_z_t": _clip("rain_z_t", rain_z_t),
            "rain_z_lag1": _clip("rain_z_lag1", rain_z_roll3),
            "rain_z_roll3": _clip("rain_z_roll3", rain_z_roll3),
            "rain_z_roll6": _clip("rain_z_roll6", rain_z_roll6),
            "nino34_t": _clip("nino34_t", nino34_t),
            "nino34_lag1": _clip("nino34_lag1", nino34_mean3),
            "nino34_lag2": _clip("nino34_lag2", nino34_mean3),
            "nino34_lag3": _clip("nino34_lag3", nino34_mean3),
            "nino34_mean3": _clip("nino34_mean3", nino34_mean3),
            "nino34_chg3": _clip("nino34_chg3", nino34_chg3),
            "dmi_t": _clip("dmi_t", dmi_t),
            "dmi_lag1": _clip("dmi_lag1", dmi_mean3),
            "dmi_lag2": _clip("dmi_lag2", dmi_mean3),
            "dmi_lag3": _clip("dmi_lag3", dmi_mean3),
            "dmi_mean3": _clip("dmi_mean3", dmi_mean3),
        }
        requests.append(("POST", "/rain/predict", body))
    return requests

def scenario_table(scenario: str, n: int, seed=None) -> pd.DataFrame:
    """Return one simulated batch with MONITORED_COLUMNS + lat/lon/month for B7 (threshold_table.py)."""
    reqs = scenario_requests(scenario, n, seed=seed)
    cols = MONITORED_COLUMNS + ["lat", "lon", "month"]
    return pd.DataFrame([body for _, _, body in reqs])[cols]


# Runs data build -> candidate refit -> quality gates -> serving package validation.
# Does not auto-register or move the champion alias.
RETRAIN_COMMAND = [
    [
        "python",
        "precipitation/src/training/retrain_and_register.py",
        "--incoming-monthly",
        "precipitation/data/processed/monthly_rainfall_extension.parquet",
    ],
]