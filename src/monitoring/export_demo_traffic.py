"""
monitoring/export_demo_traffic.py

Saves the demo traffic for the website's two buttons ("Run Normal Traffic",
"Simulate Drift Batch") as files the browser can replay.

    python3 src/monitoring/export_demo_traffic.py            # m1, m2, m3; 1,000 each
    python3 src/monitoring/export_demo_traffic.py --models m3 --n 1000

Why a file and not the browser making up numbers: "normal" traffic must look like
the TRAINING data, or the drift check would (rightly) call it drift. The browser
does not have the training data. This script uses exactly the generator
simulate.py uses (src/monitoring/models/climate.py), so pressing the button sends
the same kind of requests as

    python3 src/monitoring/simulate.py --model m1 --scenario normal

Writes frontend/public/demo/<model>_<scenario>.json, six files in all. Each holds
the endpoint and a list of request bodies; the page sends them with the header
X-Scenario: normal|drift, so the prediction log can tell the batches apart.

The seeds are fixed, so running this again on the same data gives the same files.
Needs the training tables (run `dvc pull` once). Sends nothing anywhere.
Rain is not included: its owner runs rain traffic from the terminal.
"""
import argparse
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from monitoring import models as model_specs     # noqa: E402

KEYS = ["m1", "m2", "m3"]
SCENARIOS = ["normal", "drift"]
SEEDS = {"normal": 101, "drift": 202}
DEFAULT_N = 1000                                  # the drift check's window (it needs at least 500)
OUT_DIR = Path("frontend/public/demo")


def build(key, scenario, n=DEFAULT_N, seed=None):
    """One file's content: {"model", "scenario", "method", "path", "count", "seed", "requests"}."""
    seed = SEEDS[scenario] if seed is None else seed
    reqs = model_specs.get(key).scenario_requests(scenario, n, seed)
    methods = {m for m, _, _ in reqs}
    paths = {p for _, p, _ in reqs}
    if len(methods) != 1 or len(paths) != 1:
        raise ValueError(f"{key} {scenario}: expected one endpoint, got {sorted(paths)}")
    return {"model": key, "scenario": scenario, "method": methods.pop(), "path": paths.pop(),
            "count": len(reqs), "seed": seed,
            "made_by": "src/monitoring/export_demo_traffic.py (same generator as simulate.py)",
            "requests": [body for _, _, body in reqs]}


def write(keys=KEYS, n=DEFAULT_N, out_dir=OUT_DIR):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for key in keys:
        for scenario in SCENARIOS:
            content = build(key, scenario, n)
            path = out / f"{key}_{scenario}.json"
            path.write_text(json.dumps(content, separators=(",", ":")))
            written.append((path, content["count"], content["path"]))
    return written


def main(argv=None):
    p = argparse.ArgumentParser(description="Save the website's demo traffic (normal and drift) as files")
    p.add_argument("--models", default="m1,m2,m3", help="comma list from m1,m2,m3")
    p.add_argument("--n", type=int, default=DEFAULT_N, help="requests per file (default 1000)")
    p.add_argument("--out-dir", default=str(OUT_DIR))
    a = p.parse_args(argv)
    keys = [k.strip() for k in a.models.split(",") if k.strip()]
    bad = [k for k in keys if k not in KEYS]
    if bad:
        print(f"unknown model(s) {bad}; use any of {KEYS}")
        return 2
    if a.n < 500:
        print("note: the drift check needs at least 500 predictions to judge; fewer gives 'not checked'")
    try:
        written = write(keys, a.n, a.out_dir)
    except SystemExit as e:                       # the data tables are missing
        print(e)
        return 2
    for path, count, endpoint in written:
        print(f"saved {path}  ({count} requests for {endpoint}, {path.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
