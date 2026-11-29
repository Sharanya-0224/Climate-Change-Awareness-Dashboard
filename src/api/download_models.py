"""
api/download_models.py

Downloads the four champion models from the MLflow Model Registry into a local
folder (default ./model_store), and records which version of each was downloaded.

m1, m2, m3: the registered model is the whole thing (one pickled model), so
models:/<name>@champion is downloaded directly.
rain: the registered model is only the LightGBM file; the API also needs the
normals, lookup and point files. register_rain.py uploaded the full package to the
same run as the model, so the champion version's run is where the package comes from.
Either way the registry decides which version is served.

Why: the Docker image gets the models baked in at build time, so the running
container needs no DagsHub password and starts quickly. CI/CD runs this script
before building the image.

Run from the repo root (needs the MLFLOW_* variables, from .env or the environment):
    python3 src/api/download_models.py
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import mlflow

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api.model_store import ALIAS, REGISTERED

try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=Path(".env"))
except ImportError:
    pass


# register_champions.py writes this tag on a model version only when every gate passed
GATES_TAG, GATES_PASSED = "gates", "all passed"
RAIN_NAME = "rain_v2_3month_lgbm"
RAIN_GATES_TAG = "gates_passed"        # register_rain.py writes "<passed>/<total>", e.g. "9/9"
RAIN_ARTIFACT = "rain_package"         # where register_rain.py uploaded the package in the run
RAIN_FILES = ["model.txt", "metadata.json", "feature_list.json", "normals.csv",
              "lookup_latest.csv", "points.csv", "skill_table.csv"]   # what rain_router.py loads
REPO_RAIN_METADATA = Path("rain_package/metadata.json")


def rain_gates_ok(value):
    """True only for "N/N" with N > 0: every rain gate passed."""
    try:
        passed, total = (int(x) for x in str(value).split("/"))
    except ValueError:
        return False
    return total > 0 and passed == total


def fetch_rain_package(client, out):
    """Download the rain champion's package into out/rain.
    Returns (info for versions.json, None) or (None, problem message)."""
    name = RAIN_NAME
    try:
        mv = client.get_model_version_by_alias(name, ALIAS)
    except Exception as e:
        return None, f"{name}: no '{ALIAS}' version found in the registry ({e.__class__.__name__})"
    tags = dict(client.get_model_version(name, mv.version).tags or {})
    if not rain_gates_ok(tags.get(RAIN_GATES_TAG)):
        return None, (f"{name} version {mv.version}: tag {RAIN_GATES_TAG}="
                      f"{tags.get(RAIN_GATES_TAG)!r}, expected every gate passed (like '9/9')")
    print(f"registry check passed: {name} version {mv.version} has {RAIN_GATES_TAG} = "
          f"{tags[RAIN_GATES_TAG]}")

    # the package sits next to the model, in the run the champion version was registered from
    target = out / "rain"
    if target.exists():
        shutil.rmtree(target)
    with tempfile.TemporaryDirectory() as tmp:
        mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path=RAIN_ARTIFACT, dst_path=tmp)
        shutil.copytree(Path(tmp) / RAIN_ARTIFACT, target)

    missing = [f for f in RAIN_FILES if not (target / f).exists()]
    if missing:
        return None, f"{name} version {mv.version}: package in run {mv.run_id} is missing {missing}"
    meta_path = target / "metadata.json"
    meta = json.loads(meta_path.read_text())
    if meta.get("registered_name") != name:
        return None, (f"{name} version {mv.version}: package metadata names "
                      f"{meta.get('registered_name')!r}, not {name!r}")
    if meta.get("registered_version") not in (None, int(mv.version)):
        return None, (f"{name}: package says version {meta.get('registered_version')} "
                      f"but it was downloaded for version {mv.version}")

    # register_rain.py uploads the package BEFORE the registry gives it a version number,
    # so the uploaded metadata.json says registered_version: null. Write in the registry's
    # answer, so /health and /rain/model-info show the version actually being served.
    meta.update(registered_version=int(mv.version), registered_alias=ALIAS,
                registration_run_id=mv.run_id)
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"downloaded {name} version {mv.version} package (run {mv.run_id}) -> {target}")

    if REPO_RAIN_METADATA.exists():       # only a reminder: tests use the repo copy
        repo_version = json.loads(REPO_RAIN_METADATA.read_text()).get("registered_version")
        if str(repo_version) != str(mv.version):
            print(f"note: the repo's rain_package/ is version {repo_version}, the champion is "
                  f"{mv.version}; the image uses the champion, the tests use the repo copy")
    return {"version": str(mv.version), "run_id": mv.run_id, "alias": ALIAS,
            "gates": tags.get(RAIN_GATES_TAG), "git_commit": tags.get("git_commit")}, None


def quality_from_run(client, run_id):
    """What the registration run recorded about this version: how many quality gates
    passed, the final exam's skill against the baseline, which model type won and the
    years it was trained on. For the dashboard only: if it cannot be read, the download
    still succeeds and the dashboard shows no quality numbers for that model."""
    try:
        run = client.get_run(run_id)
        metrics, params = dict(run.data.metrics), dict(run.data.params)
    except Exception as e:
        print(f"note: could not read the quality numbers of run {run_id} ({e.__class__.__name__})")
        return {}
    gates = {k[len("gate_"):]: bool(v) for k, v in metrics.items() if k.startswith("gate_")}
    quality = {"gates_passed": sum(gates.values()), "gates_total": len(gates),
               "champion": params.get("champion"), "years": params.get("years")}
    for name in ("final_exam_skill_pct", "final_exam_mae"):
        if name in metrics:
            quality[name] = float(metrics[name])
    return quality


def main():
    out = Path(os.getenv("MODEL_DIR", "model_store"))
    out.mkdir(parents=True, exist_ok=True)
    client = mlflow.MlflowClient()
    versions, problems = {}, []
    for name in REGISTERED.values():
        mv = client.get_model_version_by_alias(name, ALIAS)
        tags = dict(client.get_model_version(name, mv.version).tags or {})
        if tags.get(GATES_TAG) != GATES_PASSED:
            problems.append(f"{name} version {mv.version}: tag {GATES_TAG}={tags.get(GATES_TAG)!r}, "
                            f"expected {GATES_PASSED!r}")
            continue
        print(f"registry check passed: {name} version {mv.version} has {GATES_TAG} = {GATES_PASSED}")
        target = out / name
        if target.exists():
            shutil.rmtree(target)
        mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{name}@{ALIAS}", dst_path=str(target))
        versions[name] = {"version": str(mv.version), "run_id": mv.run_id, "alias": ALIAS,
                          "gates": tags.get(GATES_TAG), "git_commit": tags.get("git_commit")}
        print(f"downloaded {name} version {mv.version} -> {target}")
    rain_info, rain_problem = fetch_rain_package(client, out)
    if rain_problem:
        problems.append(rain_problem)
    else:
        versions[RAIN_NAME] = rain_info
    for entry in versions.values():       # exam results and gate counts, for the dashboard
        entry["quality"] = quality_from_run(client, entry["run_id"])
    (out / "versions.json").write_text(json.dumps(versions, indent=2))
    print(f"wrote {out / 'versions.json'}")
    if problems:
        print("\nREGISTRY CHECK FAILED: the image must not be built")
        for p in problems:
            print("  -", p)
        sys.exit(1)


if __name__ == "__main__":
    main()
