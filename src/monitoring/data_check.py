"""
monitoring/data_check.py

Step 2 of the retraining loop: has NEW DATA arrived since the champion was trained?

    python src/monitoring/data_check.py              # all models
    python src/monitoring/data_check.py --models m3

How it knows, without downloading anything
  A fingerprint (md5) is a short code worked out from a whole file: same file, same
  code; change one row and the code is different.
    trained on : the fingerprint of the data file the champion learned from. The
                 registration script stores it as a tag on the model version
                 ("data_md5"; rain calls it "dataset_md5").
    data now   : the fingerprint of the data file as it is today, which DVC keeps
                 in dvc.lock (in git).
  Different codes = the data changed after the champion was trained = new data.

Three possible answers per model
    True    the data changed: retraining would give a different model
    False   same data: retraining would rebuild the same model, so there is no point
    None    cannot tell (registry unreachable, or the model has no fingerprint hook).
            The loop treats this as "no new data" and says so; it never guesses yes.

Limit: this sees that the file CHANGED, not that it got better. A corrected value in
an old year also counts. That is fine: whatever retraining produces must still pass
the exams, the gates and the comparison with the champion.

A model file may define current_data_fingerprint() to say what its data is now
(rain's data is built differently from m1-m3; that hook is the rain owner's).
Reads only. Needs MLflow settings (MLFLOW_TRACKING_URI ...) from .env or the environment.
"""
import argparse
import hashlib
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

if str(SRC / "models") not in sys.path:
    sys.path.insert(0, str(SRC / "models"))

from monitoring import models as model_specs     # noqa: E402
import promotion                                 # noqa: E402  (src/models/promotion.py: aliases and tags)

ALIAS = "champion"
REGISTERED = {"m1": "m1_country_emissions", "m2": "m2_co2_growth",
              "m3": "m3_india_temperature", "rain": "rain_v2_3month_lgbm"}
DATA_FILES = {"m1": "data/model_ready/m1_emissions.csv", "m2": "data/model_ready/m2_co2_growth.csv",
              "m3": "data/model_ready/m3_india_temp.csv"}
FINGERPRINT_TAGS = ("data_md5", "dataset_md5")
LOCK = Path("dvc.lock")


def _client():
    """The MLflow registry. Kept in one small function so tests can replace it."""
    try:
        from dotenv import load_dotenv
        load_dotenv(dotenv_path=Path(".env"))
    except ImportError:
        pass
    import mlflow
    return mlflow.MlflowClient()


def lock_fingerprints(lock_path=LOCK):
    """{file path: md5} for every output DVC tracks through dvc.lock."""
    import yaml
    lock = yaml.safe_load(Path(lock_path).read_text()) or {}
    return {o["path"]: o.get("md5") for stage in (lock.get("stages") or {}).values()
            for o in stage.get("outs", []) if o.get("md5")}


def current_fingerprint(key, lock_path=LOCK):
    """(md5 or None, where it came from) for the model's data as it is now."""
    try:
        hook = getattr(model_specs.get(key), "current_data_fingerprint", None)
    except (SystemExit, Exception):
        hook = None
    if hook is not None:
        return hook(), "the model's own current_data_fingerprint()"
    path = DATA_FILES.get(key)
    if path is None:
        return None, f"{key} has no current_data_fingerprint() in its monitoring file yet"
    if Path(lock_path).exists():
        md5 = lock_fingerprints(lock_path).get(path)
        if md5:
            return md5, f"{lock_path} ({path})"
    if Path(path).exists():                       # not in dvc.lock: fingerprint the file itself
        return hashlib.md5(Path(path).read_bytes()).hexdigest(), f"the file {path}"
    return None, f"{path} is neither in {lock_path} nor on disk"


def champion_fingerprint(key, client=None):
    """(version, md5 or None) of the data the current champion was trained on."""
    client = client or _client()
    version = client.get_model_version_by_alias(REGISTERED[key], ALIAS)
    tags = dict(client.get_model_version(REGISTERED[key], version.version).tags or {})
    return str(version.version), next((tags[t] for t in FINGERPRINT_TAGS if tags.get(t)), None)


def already_tried(key, data_now, champion_version, client=None):
    """Has a version OTHER than the champion already been built from exactly this data?
    Returns {"version", "status"} or None.

    Without this, the loop would retrain again every week while a challenger waits for
    approval (the champion's data is still the old one), and would re-propose a model
    that a person has just rejected or rolled back. One build per data version is enough;
    trying again is a person's decision (--force)."""
    client = client or _client()
    name = REGISTERED[key]
    versions = set()
    challenger = promotion.version_with_alias(client, name, promotion.CHALLENGER)
    if challenger:
        versions.add(challenger)
    try:                                          # every version, where the server can list them
        versions.update(str(v.version) for v in client.search_model_versions(f"name='{name}'"))
    except Exception:
        pass                                      # then only the waiting challenger is checked
    for version in sorted(versions, key=int, reverse=True):
        if version == str(champion_version):
            continue
        tags = promotion.tags_of(client, name, version)
        if tags.get("promotion_status") == promotion.REJECTED and tags.get("rebuild_allowed") == "true":
            continue                              # rejected for HOW it was built: building again is allowed
        if any(tags.get(t) == data_now for t in FINGERPRINT_TAGS):
            return {"version": version, "status": tags.get("promotion_status") or "unknown"}
    return None


def new_data(key, client=None, lock_path=LOCK):
    out = {"model": key, "new_data": None, "champion_version": None, "trained_on": None,
           "data_now": None, "already_tried": None, "note": ""}
    try:
        out["champion_version"], out["trained_on"] = champion_fingerprint(key, client)
    except Exception as e:
        out["note"] = f"could not read the champion from the registry ({e.__class__.__name__}: {e})"
        return out
    try:
        out["data_now"], where = current_fingerprint(key, lock_path)
    except Exception as e:
        out["note"] = f"could not read the current data fingerprint ({e.__class__.__name__}: {e})"
        return out
    if not out["trained_on"]:
        out["note"] = f"champion version {out['champion_version']} has no data fingerprint tag"
    elif not out["data_now"]:
        out["note"] = where
    else:
        out["new_data"] = out["data_now"] != out["trained_on"]
        out["note"] = ("data changed since the champion was trained" if out["new_data"]
                       else "champion was trained on the current data") + f"; current from {where}"
        if out["new_data"]:
            try:
                out["already_tried"] = already_tried(key, out["data_now"], out["champion_version"], client)
            except Exception as e:
                out["note"] += f"; could not check earlier versions ({e.__class__.__name__})"
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="Has new data arrived since the champion was trained?")
    p.add_argument("--models", default="all", help="all, or a comma list such as m1,m3")
    a = p.parse_args(argv)
    keys = model_specs.KEYS if a.models.strip() == "all" else [k.strip() for k in a.models.split(",") if k.strip()]
    words = {True: "YES", False: "no", None: "unknown"}
    for key in keys:
        r = new_data(key)
        print(f"{key}: new data? {words[r['new_data']]}   (champion v{r['champion_version']})")
        print(f"   trained on: {r['trained_on']}\n   data now  : {r['data_now']}\n   {r['note']}")
        if r.get("already_tried"):
            t = r["already_tried"]
            print(f"   already built from this data: version {t['version']} ({t['status']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
