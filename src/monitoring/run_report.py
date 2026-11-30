"""
monitoring/run_report.py

The readable account of one pipeline run: WHY it decided what it decided and WHAT
the retraining produced. It is the last step of the Weekly monitoring workflow
(shown on the run's page) and can be run on a laptop too:

    python3 src/monitoring/run_report.py                       # after a run, same folder
    python3 src/monitoring/run_report.py --retrained m3        # show the retraining section for m3

The earlier steps already print the drift table and the decision table. This adds
the three things a reader still needs:

  1. New-data check, with the fingerprints: which data version each champion was
     trained on, what the data is now, and whether a version was already built from it.
  2. For every model retrained in this run: the recipes that were tried and their
     exam scores, which one the champion rule chose (and whether it is the recipe
     already serving), the quality gates, the report card of the serving champion on
     the years it never saw, and what was registered.
  3. Version history of every model: each version, its role (champion / challenger),
     what happened to it, who decided and when. This is the audit trail.

Reads only: the files the run wrote, and the registry. Changes nothing.
Each section is independent: if one cannot be produced (say the registry is
unreachable), it says so and the others still appear.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
for extra in (SRC, SRC / "models"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from monitoring import data_check                     # noqa: E402
from monitoring import models as model_specs          # noqa: E402
import promotion                                      # noqa: E402

REPORT_DIR = Path("reports/models")
REGISTRY_DIR = Path("reports/registry")
NAMES = data_check.REGISTERED
# the exam tables each training script writes: (file, skill column, x100 to get per cent)
EXAM_TABLES = {"m1": ("comparison.csv", "skill_vs_stays_same_pct", 1.0),
               "m2": ("comparison_long.csv", "skill", 100.0),
               "m3": ("comparison.csv", "skill_vs_zero_pct", 1.0)}


def short(fingerprint):
    return "" if not fingerprint else str(fingerprint)[:10]


def cell(text):
    """Text that is safe inside a Markdown table cell."""
    return str("" if text is None else text).replace("|", "/").replace("\n", " ")


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + \
           ["| " + " | ".join(cell(c) for c in r) + " |" for r in rows]


# ---------------------------------------------------------------- 1. fingerprints
def data_section(keys, client=None):
    words = {True: "**yes**", False: "no", None: "unknown"}
    rows = []
    for key in keys:
        r = data_check.new_data(key, client)
        tried = r.get("already_tried")
        rows.append([key, r["champion_version"] or "", short(r["trained_on"]), short(r["data_now"]),
                     words[r["new_data"]],
                     f"version {tried['version']} ({tried['status'].replace('_', ' ')})" if tried else "",
                     "" if r["new_data"] is not None else r["note"]])
    return ["### Why 'new data' is yes or no: the data fingerprints", "",
            "A fingerprint is a short code computed from the whole data file: same file, same code. "
            "Each champion carries the fingerprint of the data it was trained on. If the data file now has "
            "a different fingerprint, data has arrived that the champion never saw. (First 10 characters shown.)", ""] + \
        table(["Model", "Champion version", "Champion trained on", "Data now", "New data?",
               "Already built from this data", "Note"], rows) + [""]


# ---------------------------------------------------------------- 2. what retraining did
def recipes_table(key, report_dir=REPORT_DIR):
    """Every recipe that sat the exams, with its score per exam and on average."""
    import pandas as pd
    file, column, scale = EXAM_TABLES[key]
    t = pd.read_csv(Path(report_dir) / key / file)
    summary = json.loads((Path(report_dir) / key / "summary.json").read_text())
    describe = summary.get("descriptions") or {}
    chosen = summary["champion"]
    exam_col = "test_years" if "test_years" in t.columns else next(
        (c for c in ("exam", "fold", "split") if c in t.columns), None)
    exams = list(dict.fromkeys(t[exam_col])) if exam_col else []
    rows = []
    for name in dict.fromkeys(t["model"]):
        part = t[t["model"] == name]
        scores = [f"{float(part[part[exam_col] == e][column].mean()) * scale:+.1f}%" for e in exams]
        rows.append([f"**{name}** (chosen)" if name == chosen else name, describe.get(name, ""),
                     *scores, f"{float(part[column].mean()) * scale:+.2f}%"])
    header = ["Recipe", "What it is"] + [f"exam {e}" for e in exams] + ["average"]
    return table(header, rows), chosen, summary


def retrain_section(key, client=None, report_dir=REPORT_DIR, registry_dir=REGISTRY_DIR):
    name = NAMES[key]
    lines = [f"### What retraining did for {key} ({name})", ""]
    comparison = None
    path = Path(registry_dir) / f"{name}_comparison.json"
    if path.exists():
        comparison = json.loads(path.read_text())

    # recipes
    try:
        rows, chosen, summary = recipes_table(key, report_dir)
        lines += ["**Recipes tried.** Every recipe sat the same walk-forward exams "
                  "(train on early years, test on later years it never saw). "
                  "Score = % better than the simple baseline; higher is better.", ""] + rows + [""]
        serving = (comparison or {}).get("serving_champion", {})
        if serving.get("recipe"):
            if serving["recipe"] == chosen:
                lines += [f"**Result of the champion rule: `{chosen}` again**, the recipe already serving as "
                          f"version {serving['version']}. So the new version is the *same recipe trained on "
                          f"newer data*; nothing about the method changed. "
                          f"(Rule: {summary.get('rule', 'see the training script')})", ""]
            else:
                lines += [f"**Result of the champion rule: `{chosen}`**, replacing `{serving['recipe']}` "
                          f"(serving as version {serving['version']}). The method changed, not only the data: "
                          f"look at this closely before approving. (Rule: {summary.get('rule', '')})", ""]
        if summary.get("reason"):
            lines += [f"Why: {summary['reason']}", ""]
    except Exception as e:
        lines += [f"Recipes table not available ({e.__class__.__name__}: {e})", ""]

    # report card
    card = (comparison or {}).get("report_card") or {}
    if card.get("available"):
        years = card["years"]
        span = str(years[0]) if len(years) == 1 else f"{years[0]}-{years[-1]}"
        serving = comparison["serving_champion"]
        lines += [f"**Report card of the serving champion (version {serving['version']}) on {span}**, "
                  f"data it had never seen ({card['rows']:,} rows):", ""] + table(
            ["Measure", "Value"],
            [["Skill vs 'every month is normal'", f"{card['skill_vs_zero_pct']:+.1f}%"],
             ["All-India yearly miss", f"{card['india_yearly_mae_degC']:.2f} degC"],
             ["Bias (negative = predicted too cool)", f"{card['bias_degC']:+.2f} degC"]]) + [
            "", (card.get("note") or "").capitalize() + ".", ""]
    elif comparison is not None:
        lines += [f"Report card of the serving champion: not available ({card.get('note', '')}).", ""]

    # gates
    gates_file = Path(registry_dir) / f"{name}_gates.csv"
    if gates_file.exists():
        with open(gates_file, newline="", encoding="utf-8") as f:
            gates = list(csv.DictReader(f))
        passed = sum(g["passed"] == "True" for g in gates)
        lines += [f"**Quality gates: {passed} of {len(gates)} passed.** "
                  "A model is registered only if every one passes.", ""] + table(
            ["Gate", "Passed", "Must be", "Measured"],
            [[g["gate"], "yes" if g["passed"] == "True" else "**NO**", g["threshold"], g["detail"]]
             for g in gates]) + [""]

    # what is in the registry now
    try:
        s = promotion.status(client or promotion._client(), key)
        champion, challenger = s["champion"], s["challenger"]
        if challenger:
            t = challenger["tags"]
            lines += [f"**Registered: version {challenger['version']} as CHALLENGER.** "
                      f"The champion is still version {champion['version'] if champion else '?'}: the live API "
                      f"has not changed. Compared with version {t.get('compared_with_version', '?')}: "
                      f"{t.get('comparison_note', '')}", "",
                      f"To make it the champion a person approves it "
                      f"(`python3 src/models/promotion.py approve {key} --by <name>`), and the registry "
                      f"records who and when.", ""]
        else:
            lines += [f"**No challenger is waiting.** Champion: version "
                      f"{champion['version'] if champion else '?'}. "
                      "If a gate failed above, nothing was registered.", ""]
    except Exception as e:
        lines += [f"Registry state not available ({e.__class__.__name__}: {e})", ""]
    return lines


# ---------------------------------------------------------------- 3. version history
def history_section(keys, client=None):
    lines = ["### Version history (the audit trail)", "",
             "Every version ever registered, newest first. Nothing is deleted: a rejected or rolled-back "
             "version stays, with who decided, when and why.", ""]
    for key in keys:
        try:
            rows = promotion.history(client or promotion._client(), key)
        except Exception as e:
            lines += [f"**{key}**: not available ({e.__class__.__name__}: {e})", ""]
            continue
        out = []
        for r in rows:
            t = r["tags"]
            who = t.get("approved_by") or t.get("rejected_by") or t.get("rolled_back_by") or ""
            when = t.get("rolled_back_at") or t.get("rejected_at") or t.get("approved_at") or ""
            why = t.get("rollback_reason") or t.get("rejection_reason") or ""
            out.append([r["version"], f"**{r['role']}**" if r["role"] else "",
                        (t.get("promotion_status") or "").replace("_", " "),
                        t.get("champion_model", ""), t.get("training_years", ""),
                        t.get("final_exam_skill_pct", ""),
                        short(t.get("data_md5") or t.get("dataset_md5")), who, when[:16].replace("T", " "), why])
        lines += [f"**{key}** ({NAMES[key]})", ""] + table(
            ["Version", "Role", "Status", "Recipe", "Trained on", "Exam skill %", "Data fingerprint",
             "Decided by", "When (UTC)", "Why"], out) + [""]
    return lines


# ---------------------------------------------------------------- putting it together
def retrained_in_this_run(out_dir):
    """Models whose retraining ran (or failed) in this run, from the run's own log."""
    path = Path(out_dir) / "retraining_log.csv"
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(dict.fromkeys(r["model"] for r in csv.DictReader(f)
                                  if r.get("action") in ("retrained", "failed")))


def build(keys, retrained, client=None):
    lines = ["## Pipeline run report", ""]
    for section in (lambda: data_section(keys, client),
                    *[(lambda k=k: retrain_section(k, client)) for k in retrained if k in EXAM_TABLES],
                    lambda: history_section(keys, client)):
        try:
            lines += section()
        except Exception as e:                       # one broken section must not hide the others
            lines += [f"(a section could not be produced: {e.__class__.__name__}: {e})", ""]
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description="Readable report of one pipeline run")
    p.add_argument("--out-dir", default="reports/monitoring")
    p.add_argument("--models", default="all")
    p.add_argument("--retrained", default=None,
                   help="models to show the retraining section for (default: those retrained in this run)")
    a = p.parse_args(argv)
    keys = model_specs.KEYS if a.models.strip() == "all" else [k.strip() for k in a.models.split(",") if k.strip()]
    retrained = retrained_in_this_run(a.out_dir) if a.retrained is None else \
        [k.strip() for k in a.retrained.split(",") if k.strip()]
    text = build(keys, retrained)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_report.md").write_text(text, encoding="utf-8")
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
