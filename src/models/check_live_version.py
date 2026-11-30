"""
check_live_version.py  (src/models/check_live_version.py)

The last step of "Promote a model": ask the LIVE API which version of a model it is
serving, and wait until it is the one that was just approved or rolled back to.

    python3 src/models/check_live_version.py m3 4

The deploy job only knows that the site answers "ok"; the old container also answers
"ok" until the new one takes over. So this asks /health for the version itself and
waits for it to change. Uses only Python's standard library.

Exit code 0: the live API serves the expected version. 1: it did not within the time.
"""
import argparse
import json
import os
import sys
import time
import urllib.request

LIVE_URL = "https://climate-awareness-api.onrender.com"


def served_version(url, key, timeout=30):
    with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=timeout) as r:
        models = json.loads(r.read()).get("models", {})
    return str((models.get(key) or {}).get("version"))


def wait_for(key, expected, url=LIVE_URL, tries=60, pause=15, ask=served_version, sleep=time.sleep):
    """(True/False, the versions seen in order). Network errors while the site restarts are not failures."""
    seen = []
    for attempt in range(tries):
        try:
            version = ask(url, key)
        except Exception as e:
            version = f"no answer ({e.__class__.__name__})"
        if not seen or seen[-1] != version:
            seen.append(version)
        if version == str(expected):
            return True, seen
        if attempt < tries - 1:
            sleep(pause)
    return False, seen


def main(argv=None):
    p = argparse.ArgumentParser(description="Wait until the live API serves the expected model version")
    p.add_argument("model")
    p.add_argument("expected")
    p.add_argument("--url", default=LIVE_URL)
    a = p.parse_args(argv)
    ok, seen = wait_for(a.model, a.expected, a.url)
    trail = " -> ".join(seen)
    text = "## Step 7 · What the live API serves now\n\n" + (
        f"**Confirmed: the live API serves version {a.expected} of {a.model}.** "
        f"Asked {a.url}/health; versions seen while waiting: {trail}.\n"
        if ok else
        f"**NOT confirmed.** The live API did not report version {a.expected} of {a.model} in time. "
        f"Versions seen: {trail}. The registry change stands; check the deploy job and Render.\n")
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
