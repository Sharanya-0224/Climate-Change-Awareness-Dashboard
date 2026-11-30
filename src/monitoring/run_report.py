"""
monitoring/run_report.py

The step-by-step account of one pipeline run, written onto the run's page on GitHub
(Actions -> Weekly monitoring -> a run -> Summary). It is the last step of the
workflow, and can be run on a laptop too:

    python3 src/monitoring/run_report.py                       # after a run, same folder
    python3 src/monitoring/run_report.py --retrained m3        # show the retraining steps for m3

The page follows the order in which the pipeline works, so a reader can follow the
reasoning from the first check to the result:

  Step 1  Drift check: do the live inputs still look like the training data?
  Step 2  New data: the fingerprint each champion was trained on vs the data now.
  Step 3  Decision: the table that turns drift + new data into an action.
  Step 4  Retraining (only for models the decision selected):
            4.1 the recipes that sat the exams   4.2 which one the champion rule chose
            4.3 report card of the serving champion on years it never saw
            4.4 the quality gates                4.5 what was registered
  Step 5  What happens next: a person approves, rejects, or rolls back.
  Version history: every version, what happened to it, who decided and when.

Reads only: the files the run wrote, and the registry. Changes nothing.
Each step is independent: if one cannot be produced (say the registry is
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


# ---------------------------------------------------------------- step 1: drift
VERDICT = {"no_drift": "no drift", "drift": "**DRIFT**", "not_checked": "not checked", "error": "**ERROR**"}


def drift_step(out_dir):
    lines = ["## Step 1 · Do the live inputs still look like the training data? (drift check)", ""]
    path = Path(out_dir) / "weekly_summary.json"
    if not path.exists():
        return lines + ["The drift check did not produce a result in this run.", ""]
    summary = json.loads(path.read_text())
    lines += [f"For each model, the last 1,000 predictions made by the deployed API ({summary['env']}) in the "
              f"last {summary['hours']:g} hours are compared with the training data, one input at a time "
              "(Evidently). **Rule: DRIFT when at least 30% of a model's watched inputs drifted.**", ""]
    rows = []
    for r in summary["results"]:
        share = "" if r["drift_share"] is None else \
            f"{r['drifted_columns']} of {r['monitored_columns']} ({r['drift_share']:.1%})"
        rows.append([r["model"], "" if r["rows_checked"] is None else r["rows_checked"], share,
                     VERDICT[r["result"]], r["note"]])
    lines += table(["Model", "Predictions checked", "Inputs drifted", "Verdict", "Which inputs / note"], rows)
    lines += ["", "'not checked' = too few predictions arrived to judge (not an error). "
              + ("Each verdict was sent to Grafana Cloud: the dashboard shows it, and DRIFT e-mails the team."
                 if summary.get("published") else "Results were not published in this run."), ""]
    return lines


# ---------------------------------------------------------------- step 3: decision
def log_rows(out_dir):
    path = Path(out_dir) / "retraining_log.csv"
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def decision_step(out_dir, keys):
    lines = ["## Step 3 · Decision: what follows from drift and new data", "",
             "The same fixed table is applied to every model:", ""] + table(
        ["Drift?", "New data?", "Decision", "Why"],
        [["no", "no", "nothing", "nothing changed"],
         ["no", "yes", "retrain routine", "there is something new to learn"],
         ["yes", "yes", "retrain urgent", "needed and possible"],
         ["yes", "no", "alert only", "live traffic has no true answers: there is nothing to learn from, "
                                     "so the team is e-mailed and out-of-range answers stay flagged"]]) + [
        "", "One more rule, **one build per data version**: if a version was already built from the current "
            "data, it is not built again (*awaiting approval* if it waits for a person, *already tried* if a "
            "person rejected it or rolled it back).", ""]
    decided = {}
    for r in log_rows(out_dir):                       # the decision is the row before any retraining
        if r.get("action") in ("no_action", "dry_run") and r.get("model") in keys:
            decided[r["model"]] = r
    if not decided:
        return lines + ["No decision was recorded in this run.", ""]
    words = {"True": "yes", "False": "no"}
    lines += ["**In this run:**", ""] + table(
        ["Model", "Drift", "New data", "Decision", "Why"],
        [[k, words.get(str(r.get("drift_detected")), "not checked"), r.get("new_data", ""),
          f"**{r.get('decision', '').replace('_', ' ')}**",
          r.get("note", "").replace("; would retrain, nothing was run", "")]
         for k, r in decided.items()]) + [""]
    return lines


# ---------------------------------------------------------------- step 2: fingerprints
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
    return ["## Step 2 · Has new data arrived since each champion was trained?", "",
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


def retrain_section(key, client=None, report_dir=REPORT_DIR, registry_dir=REGISTRY_DIR, label=""):
    name = NAMES[key]
    lines = [f"### Retraining of {key} ({name})" + (f": {label}" if label else ""), ""]
    comparison = None
    path = Path(registry_dir) / f"{name}_comparison.json"
    if path.exists():
        comparison = json.loads(path.read_text())

    # recipes
    try:
        rows, chosen, summary = recipes_table(key, report_dir)
        lines += ["**4.1 The recipes that sat the exams.** Every recipe sat the same walk-forward exams "
                  "(train on early years, test on later years it never saw). "
                  "Score = % better than the simple baseline; higher is better.", ""] + rows + [""]
        serving = (comparison or {}).get("serving_champion", {})
        if serving.get("recipe"):
            if serving["recipe"] == chosen:
                lines += [f"**4.2 The champion rule chose `{chosen}` again**, the recipe already serving as "
                          f"version {serving['version']}. So the new version is the *same recipe trained on "
                          f"newer data*; nothing about the method changed. "
                          f"(Rule: {summary.get('rule', 'see the training script')})", ""]
            else:
                lines += [f"**4.2 The champion rule chose `{chosen}`**, replacing `{serving['recipe']}` "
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
        lines += [f"**4.3 Report card of the serving champion (version {serving['version']}) on {span}**, "
                  f"data it had never seen ({card['rows']:,} rows):", ""] + table(
            ["Measure", "Value"],
            [["Skill vs 'every month is normal'", f"{card['skill_vs_zero_pct']:+.1f}%"],
             ["All-India yearly miss", f"{card['india_yearly_mae_degC']:.2f} degC"],
             ["Bias (negative = predicted too cool)", f"{card['bias_degC']:+.2f} degC"]]) + [
            "", (card.get("note") or "").capitalize() + ".", ""]
    elif comparison is not None:
        lines += [f"**4.3 Report card of the serving champion:** not available ({card.get('note', '')}).", ""]

    # gates
    gates_file = Path(registry_dir) / f"{name}_gates.csv"
    if gates_file.exists():
        with open(gates_file, newline="", encoding="utf-8") as f:
            gates = list(csv.DictReader(f))
        passed = sum(g["passed"] == "True" for g in gates)
        lines += [f"**4.4 Quality gates: {passed} of {len(gates)} passed.** "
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
            lines += [f"**4.5 Registered: version {challenger['version']} as CHALLENGER.** "
                      f"The champion is still version {champion['version'] if champion else '?'}: the live API "
                      f"has not changed. Compared with version {t.get('compared_with_version', '?')}: "
                      f"{t.get('comparison_note', '')}", "",
                      "It now waits for a person (Step 5).", ""]
        else:
            lines += [f"**4.5 No challenger is waiting.** Champion: version "
                      f"{champion['version'] if champion else '?'}. "
                      "If a gate failed above, nothing was registered.", ""]
    except Exception as e:
        lines += [f"Registry state not available ({e.__class__.__name__}: {e})", ""]
    return lines


# ---------------------------------------------------------------- 3. version history
def history_section(keys, client=None):
    lines = ["## Version history (the audit trail)", "",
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
            who = promotion.shown_name(t.get("approved_by") or t.get("rejected_by") or t.get("rolled_back_by") or "")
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


# ---------------------------------------------------------------- steps 4 and 5
def waiting_challengers(keys, client=None):
    """{model: (challenger version, champion version)} for models with a challenger waiting."""
    out = {}
    for key in keys:
        try:
            st = promotion.status(client or promotion._client(), key)
        except Exception:
            continue
        if st["challenger"]:
            out[key] = (st["challenger"]["version"], st["champion"]["version"] if st["champion"] else "?")
    return out


def retraining_step(keys, retrained, waiting, client=None):
    lines = ["## Step 4 · Retraining", ""]
    done = [k for k in retrained if k in EXAM_TABLES]
    if done:
        lines += ["Retrained in this run: " + ", ".join(f"**{k}**" for k in done) + ". For each: the training "
                  "script re-ran every exam on the new data, the winner was refitted on all years, and it had "
                  "to pass every quality gate and the comparison with the serving champion.", ""]
        for k in done:
            lines += retrain_section(k, client)
        return lines
    lines += ["No model was retrained in this run (see the decisions in Step 3).", ""]
    for k, (version, _) in waiting.items():           # show what produced the challenger that is waiting
        if k in EXAM_TABLES and (REGISTRY_DIR / f"{NAMES[k]}_gates.csv").exists():
            lines += retrain_section(k, client, label=f"the retraining behind waiting version {version} "
                                                      "(results saved in the repository)")
    return lines


def next_step(keys, waiting):
    lines = ["## Step 5 · What happens next: a person decides", "",
             "The pipeline never changes what the live API serves. A retrained model waits as a challenger "
             "until a person approves it; the registry records who and when.", ""]
    if not waiting:
        return lines + ["No challenger is waiting for a decision.", ""]
    for k, (version, champion) in waiting.items():
        lines.append(f"- **{k}: version {version} is waiting.** Nothing has been deployed: the live API still "
                     f"serves version {champion}.")
    return lines + ["", "To approve, reject or roll back: **Actions -> Promote a model -> Run workflow**. "
                        "Approve and roll back redeploy the API; every action is written on that run's page.", ""]


# ---------------------------------------------------------------- putting it together
def retrained_in_this_run(out_dir):
    """Models whose LAST entry in the run's log is a retraining (done or failed)."""
    last = {}
    for r in log_rows(out_dir):
        last[r.get("model")] = r.get("action")
    return [k for k, action in last.items() if action in ("retrained", "failed")]


def build(keys, retrained, client=None, out_dir="reports/monitoring"):
    lines = ["# Pipeline run, step by step", ""]
    waiting = waiting_challengers(keys, client)
    for section in (lambda: drift_step(out_dir),
                    lambda: data_section(keys, client),
                    lambda: decision_step(out_dir, keys),
                    lambda: retraining_step(keys, retrained, waiting, client),
                    lambda: next_step(keys, waiting),
                    lambda: history_section(keys, client)):
        try:
            lines += section()
        except Exception as e:                       # one broken step must not hide the others
            lines += [f"(this part could not be produced: {e.__class__.__name__}: {e})", ""]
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
    text = build(keys, retrained, out_dir=a.out_dir)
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
