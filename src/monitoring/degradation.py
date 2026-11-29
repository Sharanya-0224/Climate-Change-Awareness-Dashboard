"""
monitoring/degradation.py

The degradation experiment for Model 3 (India temperature):
what happens to a model that is NOT retrained?

    python src/monitoring/degradation.py

The idea
  We pretend we stopped retraining in 1970, 1980, 1990, 2000 or 2010. For each of
  those "last training years" we fit the champion on the years up to then, and score
  every one of them on the SAME unseen years, 2011-2024. The only thing that changes
  between rows is how old the model's knowledge is.

  Then each stale model goes through the two quality gates that need real answers
  (beats the baseline, hit rate), exactly as register_champions.py applies them. A
  model that fails a gate here would have been refused by the registry.

Why this and not the drift demo: to measure how wrong a model is you need the true
answers. The simulated drift traffic (CO2 far above today) has no true answers, so
drift can only be DETECTED there. Old years do have true answers, so staleness can
be MEASURED. Both are needed: drift says "inputs changed", this says "and here is
what an out-of-date model costs".

Nothing is registered, nothing is sent anywhere, MLflow is not used. Only reads
data/model_ready/m3_india_temp.csv and writes three files to
reports/monitoring/degradation/:
    m3_degradation.csv             one row per last training year (scores + gates)
    m3_degradation_by_period.csv   the same models scored decade by decade
    m3_degradation.png             the picture (skipped if matplotlib is missing)

The row for 2010 is the registry's own final exam (train <= 2010, test 2011-2024),
so its skill must match the champion's logged exam skill: a built-in check that
this script measures the same thing.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from climate_models.m3_model import INPUT_COLS, MODELS, TARGET, M3Model   # noqa: E402
from quality import gates as G                                             # noqa: E402

DATA = Path("data/model_ready/m3_india_temp.csv")
SUMMARY = Path("reports/models/m3/summary.json")
OUT_DIR = Path("reports/monitoring/degradation")
CUTOFFS = [1970, 1980, 1990, 2000, 2010]          # "we stopped retraining after this year"
TEST = (2011, 2024)                               # the same unseen years for every model
PERIODS = [(1971, 1980), (1981, 1990), (1991, 2000), (2001, 2010), (2011, 2024)]


def _rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


def score(model, part):
    """How good the model is on one set of years. Same definitions as the training script:
    skill = % smaller RMSE than 'every month is normal' (a prediction of 0)."""
    actual = part[TARGET].to_numpy(float)
    pred = model.predict(part[INPUT_COLS])
    rmse, rmse_zero = _rmse(actual, pred), _rmse(actual, np.zeros(len(actual)))
    yearly = pd.DataFrame({"year": part["year"].to_numpy(), "actual": actual, "pred": pred}).groupby("year").mean()
    return {"rows": len(part),
            "rmse_degC": rmse, "rmse_zero_degC": rmse_zero,
            "skill_vs_zero_pct": (1 - rmse / rmse_zero) * 100,
            "india_yearly_mae_degC": float(np.mean(np.abs(yearly["actual"] - yearly["pred"]))),
            # bias: average (predicted - actual). Negative = the model predicts too cool.
            "bias_degC": float(np.mean(pred - actual))}, yearly


def run(df, spec, cutoffs=CUTOFFS, test=TEST, periods=PERIODS):
    """Returns (one row per cutoff, one row per cutoff and period)."""
    main_rows, period_rows = [], []
    for cutoff in cutoffs:
        if cutoff >= test[0]:
            raise ValueError(f"cutoff {cutoff} overlaps the test years {test}: the test would not be unseen")
        train = df[df.year <= cutoff]
        model = M3Model(**spec).fit(train[INPUT_COLS], train[TARGET])
        test_part = df[(df.year >= test[0]) & (df.year <= test[1])]
        s, yearly = score(model, test_part)

        g_skill = G.beats_baseline(s["skill_vs_zero_pct"], "every month is normal")
        g_hit = G.hit_rate(yearly["actual"], yearly["pred"], G.TOLERANCE_M3_DEGC, "degC",
                           label="India-yearly values")
        hit_share = float(np.mean(np.abs(yearly["actual"] - yearly["pred"]) <= G.TOLERANCE_M3_DEGC))
        main_rows.append({
            "trained_up_to": cutoff, "train_years": f"{int(train.year.min())}-{cutoff}",
            "train_rows": len(train), "years_stale_at_2024": 2024 - cutoff,
            "test_years": f"{test[0]}-{test[1]}", **s,
            "hit_share_within_0.2degC": hit_share,
            "gate_beats_baseline": g_skill["passed"], "gate_hit_rate": g_hit["passed"],
            "would_be_registered": g_skill["passed"] and g_hit["passed"]})

        for start, end in periods:
            if start <= cutoff:                       # only years the model has not seen
                continue
            part = df[(df.year >= start) & (df.year <= end)]
            if part.empty:
                continue
            ps, _ = score(model, part)
            period_rows.append({"trained_up_to": cutoff, "period": f"{start}-{end}",
                                "years_after_training": f"{start - cutoff} to {end - cutoff}", **ps})
    return pd.DataFrame(main_rows), pd.DataFrame(period_rows)


def chart(main, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = main["trained_up_to"].astype(str)
    colours = ["#2a7f62" if ok else "#c0392b" for ok in main["would_be_registered"]]
    axes[0].bar(x, main["skill_vs_zero_pct"], color=colours)
    axes[0].axhline(G.MIN_SKILL_PCT, color="black", linewidth=1)
    axes[0].set_title("Skill on 2011-2024 (higher is better)")
    axes[0].set_xlabel("model trained up to"); axes[0].set_ylabel("% better than 'every month is normal'")
    axes[1].bar(x, main["india_yearly_mae_degC"], color=colours)
    axes[1].axhline(G.TOLERANCE_M3_DEGC, color="black", linewidth=1, linestyle="--")
    axes[1].set_title("All-India yearly error on 2011-2024 (lower is better)")
    axes[1].set_xlabel("model trained up to"); axes[1].set_ylabel("average error, degC")
    fig.suptitle("Model 3: what not retraining costs  (green = passes the gates, red = refused)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description="Model 3 degradation experiment (stale training data)")
    p.add_argument("--data", default=str(DATA))
    p.add_argument("--out-dir", default=str(OUT_DIR))
    a = p.parse_args(argv)

    if not Path(a.data).exists():
        print(f"data file not found: {a.data}  (run `dvc pull` first)")
        return 2
    champion = json.loads(SUMMARY.read_text())["champion"] if SUMMARY.exists() else "linear_co2"
    df = pd.read_csv(a.data, usecols=INPUT_COLS + [TARGET])
    df = df.sort_values(["year", "month", "cell_id"]).reset_index(drop=True)
    print(f"Model 3 champion: {champion}.  Data: {len(df):,} rows, {int(df.year.min())}-{int(df.year.max())}.")
    print(f"Every model below is scored on the same unseen years, {TEST[0]}-{TEST[1]}.\n")

    main_table, period_table = run(df, MODELS[champion])
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    main_table.to_csv(out / "m3_degradation.csv", index=False)
    period_table.to_csv(out / "m3_degradation_by_period.csv", index=False)

    show = main_table[["trained_up_to", "years_stale_at_2024", "skill_vs_zero_pct", "india_yearly_mae_degC",
                       "bias_degC", "hit_share_within_0.2degC", "gate_beats_baseline", "gate_hit_rate",
                       "would_be_registered"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nThe same models, decade by decade (only years each model never saw):")
    print(period_table[["trained_up_to", "period", "skill_vs_zero_pct", "india_yearly_mae_degC", "bias_degC"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    picture = chart(main_table, out / "m3_degradation.png")
    print(f"\nsaved: {out / 'm3_degradation.csv'}, {out / 'm3_degradation_by_period.csv'}"
          + (f", {picture}" if picture else "  (no picture: matplotlib is not installed)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
