"""
champion_compare.py  (src/models/champion_compare.py)

Step 3 of the retraining loop: before a retrained model may replace the champion,
compare it with the champion that is serving today.

    python3 src/models/champion_compare.py m3        # read-only: prints and saves the comparison

The problem this solves
  The model we serve is refitted on ALL years, so no unseen years are left to test it
  on, and the same will be true of any retrained model. A head-to-head "new model vs
  old model on a test set" is therefore not possible without cheating. Instead there
  are two honest measurements:

  1. REPORT CARD of the serving champion on the NEW years.
     The champion was trained up to some year (say 2024). Data that arrived later
     (2025) is the one truly unseen test it will ever get: how well did the model in
     production predict the real future? Reported, never used to tune anything.
     (Model 3 only for now; with one new year it is indicative, not precise.)

  2. RECIPE COMPARISON on the re-run exams.
     The training script re-runs the walk-forward exams on the updated data. Every
     recipe sits the same exams, including the recipe of the serving champion. The
     recipe about to be registered must score at least as well as the serving one
     (gate not_worse_than_champion). If it is the same recipe, the scores are equal:
     "same proven recipe, newer data", and the degradation experiment
     (monitoring/degradation.py) is the evidence that newer data helps.

Writes reports/registry/<name>_comparison.json. register_champions.py reads the same
functions when it registers a challenger, and stores the result as tags on the version.
Changes nothing in the registry.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from quality import gates as G     # noqa: E402

ALIAS = "champion"
REGISTERED = {"m1": "m1_country_emissions", "m2": "m2_co2_growth", "m3": "m3_india_temperature"}
REPORT_DIR = Path("reports/models")
REGISTRY_DIR = Path("reports/registry")
# where each training script writes its exam results, and the column holding the skill
EXAM_TABLES = {
    "m1": ("comparison.csv", "skill_vs_stays_same_pct", 1.0),
    "m2": ("comparison_long.csv", "skill", 100.0),          # stored as a share: x100 for per cent
    "m3": ("comparison.csv", "skill_vs_zero_pct", 1.0),
}


def _client():
    """The MLflow registry, in one small function so tests can replace it."""
    try:
        from dotenv import load_dotenv
        load_dotenv(dotenv_path=Path(".env"))
    except ImportError:
        pass
    import mlflow
    return mlflow.MlflowClient()


def serving_champion(key, client=None):
    """What the registry says about the model serving today."""
    client = client or _client()
    name = REGISTERED[key]
    version = client.get_model_version_by_alias(name, ALIAS)
    tags = dict(client.get_model_version(name, version.version).tags or {})
    try:
        years = dict(client.get_run(version.run_id).data.params).get("years")
    except Exception:
        years = None
    skill = tags.get("final_exam_skill_pct")
    return {"name": name, "version": str(version.version), "recipe": tags.get("champion_model"),
            "final_exam_skill_pct": None if skill is None else float(skill),
            "years": years, "trained_through": int(str(years).split("-")[-1]) if years else None,
            "data_md5": tags.get("data_md5")}


def exam_skills(key, report_dir=REPORT_DIR):
    """{recipe: average skill in % over the walk-forward exams} from the latest training run."""
    file, column, scale = EXAM_TABLES[key]
    table = pd.read_csv(Path(report_dir) / key / file)
    return (table.groupby("model")[column].mean() * scale).to_dict()


def recipe_comparison(key, serving_recipe, report_dir=REPORT_DIR):
    """The gate: the recipe the champion rule chose now vs the recipe serving today."""
    candidate = json.loads((Path(report_dir) / key / "summary.json").read_text())["champion"]
    skills = exam_skills(key, report_dir)
    gate = G.not_worse_than_champion(candidate, float(skills[candidate]), serving_recipe,
                                     None if serving_recipe not in skills else float(skills[serving_recipe]))
    return {"candidate_recipe": candidate, "candidate_avg_exam_skill_pct": float(skills[candidate]),
            "serving_recipe": serving_recipe,
            "serving_avg_exam_skill_pct": None if serving_recipe not in skills else float(skills[serving_recipe]),
            "same_recipe": candidate == serving_recipe, "gate": gate}


# ---------------------------------------------------------------- report card (Model 3)
def m3_report_card(model, df, trained_through):
    """Score a model on the years after its training ended. Same definitions as the
    training script: skill = % smaller RMSE than 'every month is normal'."""
    from climate_models.m3_model import INPUT_COLS, TARGET
    new = df[df["year"] > trained_through]
    if new.empty:
        return {"available": False,
                "note": f"the data has no years after {trained_through}: nothing unseen to score"}
    actual = new[TARGET].to_numpy(float)
    pred = np.asarray(model.predict(new[INPUT_COLS]), float)
    rmse = float(np.sqrt(np.mean((actual - pred) ** 2)))
    rmse_zero = float(np.sqrt(np.mean(actual ** 2)))
    yearly = pd.DataFrame({"year": new["year"].to_numpy(), "actual": actual, "pred": pred}).groupby("year").mean()
    miss = (yearly["pred"] - yearly["actual"])
    years = sorted(int(y) for y in yearly.index)
    return {"available": True, "years": years, "rows": int(len(new)),
            "rmse_degC": rmse, "rmse_zero_degC": rmse_zero,
            "skill_vs_zero_pct": (1 - rmse / rmse_zero) * 100,
            "india_yearly_mae_degC": float(miss.abs().mean()),
            "bias_degC": float(np.mean(pred - actual)),        # negative = predicted too cool
            "india_yearly": {int(y): {"actual": float(r.actual), "predicted": float(r.pred)}
                             for y, r in yearly.iterrows()},
            "years_within_0.2degC": int((miss.abs() <= G.TOLERANCE_M3_DEGC).sum()),
            "note": (f"{len(years)} new year(s): an honest but small test, read it as indicative"
                     if len(years) < 5 else "")}


def report_card(key, champion, load_model=None):
    """The serving champion scored on data newer than its training. Model 3 only for now."""
    if key != "m3":
        return {"available": False, "note": f"no report card for {key} yet (Model 3 only for now)"}
    if champion.get("trained_through") is None:
        return {"available": False, "note": "the registry does not say which years the champion was trained on"}
    from climate_models.m3_model import INPUT_COLS, TARGET
    df = pd.read_csv("data/model_ready/m3_india_temp.csv", usecols=INPUT_COLS + [TARGET])
    if int(df["year"].max()) <= champion["trained_through"]:
        return m3_report_card(None, df, champion["trained_through"])     # no new years: model not needed
    if load_model is None:
        import mlflow.sklearn
        load_model = lambda: mlflow.sklearn.load_model(f"models:/{champion['name']}/{champion['version']}")  # noqa: E731
    return m3_report_card(load_model(), df, champion["trained_through"])


def compare(key, client=None, report_dir=REPORT_DIR, load_model=None, with_report_card=True):
    champion = serving_champion(key, client)
    out = {"model": key, "serving_champion": champion,
           "recipe_comparison": recipe_comparison(key, champion["recipe"], report_dir),
           "report_card": report_card(key, champion, load_model) if with_report_card
           else {"available": False, "note": "not requested"}}
    rc, cmp_ = out["report_card"], out["recipe_comparison"]
    note = f"vs v{champion['version']}: {cmp_['gate']['detail']}"
    if rc.get("available"):
        span = str(rc["years"][0]) if len(rc["years"]) == 1 else f"{rc['years'][0]}-{rc['years'][-1]}"
        note += (f"; v{champion['version']} on unseen {span}: "
                 f"skill {rc['skill_vs_zero_pct']:+.1f}%, yearly miss {rc['india_yearly_mae_degC']:.2f} degC")
    out["comparison_note"] = note
    return out


def main():
    key = sys.argv[1] if len(sys.argv) > 1 else "m3"
    if key not in REGISTERED:
        raise SystemExit(f"use one of {list(REGISTERED)}")
    result = compare(key)
    champion, cmp_, rc = result["serving_champion"], result["recipe_comparison"], result["report_card"]
    print(f"Serving today: {champion['name']} version {champion['version']}, recipe '{champion['recipe']}', "
          f"trained on {champion['years']}")
    print("\n1. Report card of the serving champion on years it never saw")
    if rc.get("available"):
        print(f"   years {rc['years']}, {rc['rows']:,} rows")
        print(f"   skill vs 'every month is normal': {rc['skill_vs_zero_pct']:+.2f}%")
        print(f"   all-India yearly miss: {rc['india_yearly_mae_degC']:.3f} degC   bias: {rc['bias_degC']:+.3f} degC")
        for y, v in rc["india_yearly"].items():
            print(f"   {y}: actual {v['actual']:+.3f}, predicted {v['predicted']:+.3f} degC")
        if rc["note"]:
            print(f"   ({rc['note']})")
    else:
        print(f"   not available: {rc['note']}")
    print("\n2. Recipe comparison on the latest exam results (reports/models)")
    print(f"   chosen now: '{cmp_['candidate_recipe']}' {cmp_['candidate_avg_exam_skill_pct']:+.2f}%   "
          f"serving: '{cmp_['serving_recipe']}' "
          + ("not in the exams" if cmp_["serving_avg_exam_skill_pct"] is None
             else f"{cmp_['serving_avg_exam_skill_pct']:+.2f}%"))
    print(f"   gate not_worse_than_champion: {'PASS' if cmp_['gate']['passed'] else 'FAIL'}  ({cmp_['gate']['detail']})")
    REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
    path = REGISTRY_DIR / f"{champion['name']}_comparison.json"
    path.write_text(json.dumps(result, indent=2, default=str))
    print(f"\nsaved: {path}")


if __name__ == "__main__":
    main()
