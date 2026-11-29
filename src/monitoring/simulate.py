"""
monitoring/simulate.py

Simulated production traffic: sends fake requests to the running API, so the
prediction log fills up the way it would with real users.

    python src/monitoring/simulate.py --model m3 --scenario normal
    python src/monitoring/simulate.py --model m3 --scenario drift
    python src/monitoring/simulate.py --model climate --scenario normal --n 600
    python src/monitoring/simulate.py --model m3 --scenario drift \
        --url https://climate-awareness-api.onrender.com          # the deployed API

Default: 1,000 requests per model, the drift check's window (it needs at least 500).

  normal  requests drawn from the training data: drift check should say "no drift"
  drift   requests deliberately outside what the model learned (see models/climate.py)

Why simulate: the deployed API has no real users yet, so there is no real
production data to monitor. Simulated traffic lets us show the full loop
(traffic -> log -> drift check -> retrain trigger) with a known answer: we know
which batch was drifted, so we can check that the detector catches it.

Every request carries the header X-Scenario: normal|drift. The API writes that
label into the prediction log, which is how the demo tells the batches apart.
Uses only Python's standard library (no extra package).
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from monitoring import models as model_specs     # noqa: E402

DEFAULT_URL = "http://127.0.0.1:8000"


def send(base_url, method, path, body, scenario, timeout=30):
    url = base_url.rstrip("/") + path
    headers = {"X-Scenario": scenario}
    data = None
    if method == "GET":
        if body:
            url += "?" + urllib.parse.urlencode(body)
    else:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        return f"no answer ({getattr(e, 'reason', e)})"


def run(key, scenario, n, url=DEFAULT_URL, seed=None, delay=0.0, progress=None):
    """Send n requests for one model. Returns a count per answer: 200, 422, ... or
    'no answer (...)' when the API could not be reached. Stops at once if the very
    first request gets no answer (wrong address, or the API is not running)."""
    requests = model_specs.get(key).scenario_requests(scenario, n, seed)
    codes = Counter()
    for i, (method, path, body) in enumerate(requests, start=1):
        answer = send(url, method, path, body, scenario)
        if i == 1 and not isinstance(answer, int):
            raise SystemExit(f"cannot reach {url}: {answer}. Is the API running?")
        codes[answer] += 1
        if progress and i % progress == 0:
            print(f"  {key}: {i} of {len(requests)} sent", flush=True)
        if delay:
            time.sleep(delay)
    return codes


def main(argv=None):
    p = argparse.ArgumentParser(description="Send simulated production traffic to the API")
    p.add_argument("--model", required=True, choices=model_specs.KEYS + ["all", "climate"])
    p.add_argument("--scenario", required=True, choices=["normal", "drift"])
    p.add_argument("--n", type=int, default=1000,
                   help="requests per model (default 1000 = the drift check's window; it needs 500+)")
    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument("--seed", type=int, help="same seed = same requests (repeatable demo)")
    p.add_argument("--delay", type=float, default=0.0, help="seconds between requests (nicer graphs)")
    a = p.parse_args(argv)

    keys = {"all": model_specs.KEYS, "climate": ["m1", "m2", "m3"]}.get(a.model, [a.model])
    failed = False
    for key in keys:
        try:
            model_specs.get(key)
        except ModuleNotFoundError:
            print(f"{key}: skipped (its monitoring file monitoring/models/{key}.py is not written yet)")
            continue
        start = time.time()
        codes = run(key, a.scenario, a.n, a.url, a.seed, a.delay, progress=100)
        ok = codes.get(200, 0)
        print(f"{key}: sent {sum(codes.values())} '{a.scenario}' requests in {time.time() - start:.1f}s, "
              f"answers: {dict(sorted(codes.items(), key=str))}")
        if ok == 0:
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
