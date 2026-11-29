"""
monitoring/threshold_table.py

Evidence for the 30% drift rule: would the verdict change with another threshold?

    python src/monitoring/threshold_table.py
    python src/monitoring/threshold_table.py --seeds 10 --n 200
    python src/monitoring/threshold_table.py --models rain      # once models/rain.py exists

For each climate model (m1, m2, m3) and each scenario (normal, drift) it draws
several batches of simulated requests (a different random seed each time), runs
Evidently on each batch against the training data, and records the drift share
(share of watched input columns that drifted). Then it shows what the verdict would
be at thresholds of 20%, 30%, 40% and 50%.

How to read the result: if "normal" stays "no drift" and "drift" stays "DRIFT" at
every threshold, the choice of 30% is not what decides the outcome: any value in
that range gives the same answer.

What this does NOT show: that 30% is right for drift we did not simulate. The
scenarios are our own (see monitoring/models/climate.py), so this is a check that
the rule separates clearly normal traffic from clearly unusual traffic, measured,
not a proof for every case.

Writes reports/monitoring/threshold_sensitivity.csv (one row per batch) and
reports/monitoring/threshold_sensitivity.md (the summary table).
Needs Evidently and the training tables (dvc pull), like drift_check.py.
"""
import argparse
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pandas as pd                                          # noqa: E402

from monitoring import drift_check                           # noqa: E402
from monitoring import models as model_specs                 # noqa: E402

THRESHOLDS = [0.20, 0.30, 0.40, 0.50]
CLIMATE = ["m1", "m2", "m3"]
OUT_DIR = Path("reports/monitoring")


def batches(key, scenario, n, seeds):
    """Drift share of each simulated batch: a list of dicts, one per seed."""
    spec = model_specs.get(key)
    columns = list(spec.MONITORED_COLUMNS)
    group_cols = list(getattr(spec, "GROUP_COLUMNS", None) or [])
    full_reference = spec.load_reference()
    rows = []
    for seed in seeds:
        current = simulated_inputs(spec, scenario, n, seed)
        reference = full_reference
        if group_cols:        # e.g. rain: compare within the same regions and seasons
            reference, _, unseen = drift_check.matched_reference(full_reference, current, group_cols)
            current = current[~drift_check._group_key(current, group_cols).isin(unseen)]
        reference, current = reference[columns].astype(float), current[columns].astype(float)
        s = drift_check.summarise(drift_check.run_evidently(reference, current), columns)
        rows.append({"model": key, "scenario": scenario, "seed": seed, "requests": n,
                     "watched_columns": len(columns), "drifted_columns": s["drifted_columns"],
                     "drift_share": round(s["drift_share"], 4)})
    return rows


def simulated_inputs(spec, scenario, n, seed):
    """One batch of simulated inputs as a table with the model's watched columns.

    Climate models: the watched columns ARE the request fields, so the table is built
    from scenario_requests(). A model whose watched columns are worked out inside the
    API (rain: the request is only a place and a month) provides
        scenario_table(scenario, n, seed)
    which returns the table directly. prepare_current(), if the model has one, then adds
    its group columns (region, season)."""
    if hasattr(spec, "scenario_table"):
        table = spec.scenario_table(scenario, n, seed)
    else:
        table = pd.DataFrame([body for _, _, body in spec.scenario_requests(scenario, n, seed=seed)])
    if hasattr(spec, "prepare_current"):
        table = spec.prepare_current(table)
    return table


def summary(df):
    """One row per model and scenario: the range of drift shares and, per threshold,
    in how many batches the verdict was DRIFT."""
    out = []
    for (model, scenario), g in df.groupby(["model", "scenario"], sort=False):
        row = {"model": model, "scenario": scenario, "batches": len(g),
               "watched columns": int(g.watched_columns.iloc[0]),
               "drift share (lowest to highest)": f"{g.drift_share.min():.0%} to {g.drift_share.max():.0%}"}
        for t in THRESHOLDS:
            hits = int((g.drift_share >= t).sum())
            row[f"DRIFT at {t:.0%}"] = f"{hits} of {len(g)}"
        out.append(row)
    return pd.DataFrame(out)


def verdict_is_stable(df):
    """True when every normal batch is 'no drift' and every drift batch is 'DRIFT' at
    every threshold in THRESHOLDS."""
    normal, drift = df[df.scenario == "normal"], df[df.scenario == "drift"]
    return bool((normal.drift_share < min(THRESHOLDS)).all() and (drift.drift_share >= max(THRESHOLDS)).all())


def errors_by_threshold(df):
    """Per threshold, over all models: how many normal batches were called DRIFT (false
    alarms) and how many drifted batches were called no drift (misses)."""
    normal, drift = df[df.scenario == "normal"], df[df.scenario == "drift"]
    return pd.DataFrame([{
        "threshold": f"{t:.0%}",
        "false alarms (normal called DRIFT)": f"{int((normal.drift_share >= t).sum())} of {len(normal)}",
        "missed (drift called no drift)": f"{int((drift.drift_share < t).sum())} of {len(drift)}"}
        for t in THRESHOLDS])


def lowest_clean_threshold(df):
    """The lowest threshold with no false alarm and no miss in these batches, or None."""
    normal, drift = df[df.scenario == "normal"], df[df.scenario == "drift"]
    for t in THRESHOLDS:
        if not (normal.drift_share >= t).any() and not (drift.drift_share < t).any():
            return t
    return None


def to_markdown(table):
    cols = list(table.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in table.iterrows()]
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description="Would the drift verdict change with another threshold?")
    p.add_argument("--n", type=int, default=200, help="requests per batch (the drift check's window)")
    p.add_argument("--seeds", type=int, default=5, help="batches per model and scenario")
    p.add_argument("--models", nargs="+", default=CLIMATE, choices=model_specs.KEYS,
                   help="which models (default: m1 m2 m3; add rain once its monitoring file exists)")
    p.add_argument("--out-dir", default=str(OUT_DIR))
    a = p.parse_args(argv)
    suffix = "" if a.models == CLIMATE else "_" + "_".join(a.models)

    rows = []
    for key in a.models:
        for scenario in ("normal", "drift"):
            print(f"{key} {scenario}: {a.seeds} batches of {a.n} requests ...", flush=True)
            rows += batches(key, scenario, a.n, range(1, a.seeds + 1))
    df = pd.DataFrame(rows)
    table = summary(df)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"threshold_sensitivity{suffix}.csv", index=False)
    errors = errors_by_threshold(df)
    clean = lowest_clean_threshold(df)
    if verdict_is_stable(df):
        note = ("Every normal batch is 'no drift' and every drifted batch is 'DRIFT' at all four "
                "thresholds: with this batch size the verdict does not depend on the threshold.")
    elif clean is not None:
        note = (f"The lowest threshold with no false alarm and no miss in these batches is {clean:.0%}. "
                "Lower thresholds call some normal batches DRIFT (see the table above). Choosing the "
                "lowest clean threshold keeps the detector as sensitive as it can be without false "
                "alarms on this traffic.")
    else:
        note = ("No threshold separates normal from drifted batches without mistakes at this batch "
                "size: use a larger batch (--n) and look at which model fails.")
    note += (f" With {a.seeds} batches per row, 'none seen' means rare, not impossible.")
    (out / f"threshold_sensitivity{suffix}.md").write_text(
        f"# Drift threshold sensitivity\n\n{a.seeds} batches of {a.n} simulated requests per model and "
        f"scenario, each compared with the training data by Evidently's DataDriftPreset.\n\n"
        f"{to_markdown(table)}\n\n## Mistakes per threshold, all models together\n\n"
        f"{to_markdown(errors)}\n\n{note}\n\nThe scenarios are our own simulations "
        f"(src/monitoring/models/); this measures them, not every possible drift.\n")

    print("\n" + table.to_string(index=False))
    print("\n" + errors.to_string(index=False))
    print("\n" + note)
    print(f"\nwrote threshold_sensitivity{suffix}.csv and threshold_sensitivity{suffix}.md in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
