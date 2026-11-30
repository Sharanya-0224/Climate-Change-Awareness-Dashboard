"""
promotion_page.py  (src/models/promotion_page.py)

What the "Promote a model" button on GitHub runs: one human decision about one
model (approve, reject, roll back, or just look), carried out by promotion.py and
written step by step onto the run's page, so anyone can see afterwards what was
asked, what was checked, what changed and who did it.

    python3 src/models/promotion_page.py approve  m3 --by sara23chhabra
    python3 src/models/promotion_page.py reject   m3 --by sara23chhabra --reason "..." [--allow-rebuild]
    python3 src/models/promotion_page.py rollback m3 --by sara23chhabra --reason "..."
    python3 src/models/promotion_page.py status   m3

The page:
  Step 1  The request: who, what, why, when.
  Step 2  The registry before: champion and challenger, with their record.
  Step 3  The checks, one by one, each marked passed or failed.
  Step 4  What was done (or REFUSED, with the reason; then nothing changed).
  Step 5  The registry after, and the model's full version history.
  Step 6  Deploy: approve and roll back change the champion, so the API is rebuilt
          and redeployed by the next job; reject and status change nothing live.

Who may decide: OWNERS below. The two of us agreed that each model's owner approves
it (governance: the person accountable for a model decides whether it faces users).
The rule is enforced here, on the path that deploys.

The rules themselves live in promotion.py and are not repeated here: Step 3 shows
them, promotion.py enforces them.
"""
import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
for extra in (SRC, SRC / "models"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import promotion                                      # noqa: E402

# GitHub user names. The owner of a model decides about it.
OWNERS = {"m1": ["sara23chhabra"], "m2": ["sara23chhabra"], "m3": ["sara23chhabra"],
          "rain": ["Sharanya-0224"]}
CHANGES_CHAMPION = ("approve", "rollback")
RECORD = ["promotion_status", "champion_model", "training_years", "final_exam_skill_pct", "gates",
          "gates_passed", "compared_with_version", "comparison_note", "data_md5", "dataset_md5",
          "approved_by", "approved_at", "previous_champion_version"]


def cell(text):
    return str("" if text is None else text).replace("|", "/").replace("\n", " ")


def registry_table(state):
    """Champion and challenger side by side."""
    rows = []
    for field in RECORD:
        values = [(state[a] or {}).get("tags", {}).get(field, "") if state[a] else "" for a in
                  (promotion.CHAMPION, promotion.CHALLENGER)]
        if any(values):
            if field.endswith("_by"):                # a person's name: keep GitHub from hiding it as ***
                values = [promotion.shown_name(v) for v in values]
            rows.append(f"| {field.replace('_', ' ')} | {cell(values[0])} | {cell(values[1])} |")
    head = [f"| | champion: {'version ' + state['champion']['version'] if state['champion'] else 'none'} "
            f"| challenger: {'version ' + state['challenger']['version'] if state['challenger'] else 'none'} |",
            "|---|---|---|"]
    return head + rows + [""]


def checks(action, key, by, state, client):
    """The conditions for this action, each as (text, passed). Shown on the page; the same
    conditions are enforced by promotion.py when the action is carried out."""
    name = promotion.REGISTERED[key]
    out = [(f"`{promotion.shown_name(by)}` is an owner of {key} (owners: {', '.join(promotion.shown_name(o) for o in OWNERS[key])})", by in OWNERS[key])]
    champion, challenger = state["champion"], state["challenger"]
    if action in ("approve", "reject"):
        out.append((f"{name} has a challenger" + (f" (version {challenger['version']})" if challenger else ""),
                    challenger is not None))
    if action == "approve" and challenger:
        tags = challenger["tags"]
        out.append(("the challenger passed every quality gate "
                    f"(gates = {tags.get('gates') or tags.get('gates_passed') or 'missing'})",
                    promotion.gates_all_passed(tags)))
        out.append((f"the challenger is waiting for approval (status = {tags.get('promotion_status', 'missing')})",
                    tags.get("promotion_status") == promotion.PENDING))
    if action == "rollback":
        previous = (champion or {}).get("tags", {}).get("previous_champion_version")
        out.append((f"the champion (version {champion['version'] if champion else '?'}) records the version "
                    f"it replaced" + (f" (version {previous})" if previous else ""), bool(previous)))
        if previous:
            out.append((f"version {previous} passed every quality gate",
                        promotion.gates_all_passed(promotion.tags_of(client, name, previous))))
    return out


def history_lines(key, client):
    try:
        from monitoring import run_report
        return run_report.history_section([key], client)[4:]      # without the general heading
    except Exception as e:
        return [f"(history not available: {e.__class__.__name__}: {e})", ""]


def run(action, key, by, reason="", allow_rebuild=False, client=None, now=None):
    """Carry out the request. Returns (page text, ok, deploy, champion version after)."""
    client = client or promotion._client()
    now = now or datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    name = promotion.REGISTERED[key]
    lines = [f"# Promote a model: {action} {key}", "",
             "## Step 1 · The request", "",
             f"| | |\n|---|---|\n| Model | {key} ({name}) |\n| Action | **{action}** |\n| Asked by | {cell(promotion.shown_name(by))} |\n"
             f"| Reason given | {cell(reason) or '(none)'} |\n| When (UTC) | {now[:16].replace('T', ' ')} |", ""]

    before = promotion.status(client, key)
    lines += ["## Step 2 · The registry before", ""] + registry_table(before)

    ok, deploy = True, False
    if action == "status":
        lines += ["## Step 3 · Nothing to check or change", "", "This run only looks.", ""]
    else:
        listed = checks(action, key, by, before, client)
        lines += ["## Step 3 · The checks", ""] + \
                 [f"- {'passed' if passed else '**FAILED**'}: {text}" for text, passed in listed] + [""]
        lines += ["## Step 4 · What was done", ""]
        if not all(passed for _, passed in listed):
            ok = False
            lines += ["**REFUSED.** A check failed, so nothing was changed in the registry.", ""]
        else:
            try:
                if action == "approve":
                    r = promotion.approve(client, key, by, now=now)
                    lines += [f"**APPROVED.** Version {r['champion']} is now the champion of {name} "
                              f"(it replaces version {r['previous_champion']}). Recorded on version "
                              f"{r['champion']}: approved by {promotion.shown_name(by)}, at {now}, previous champion "
                              f"{r['previous_champion']}.", ""]
                elif action == "reject":
                    r = promotion.reject(client, key, by, reason, now=now, allow_rebuild=allow_rebuild)
                    lines += [f"**REJECTED.** Version {r['version']} is no longer the challenger. The champion "
                              f"stays version {r['champion']}. Recorded on version {r['version']}: rejected by "
                              f"{promotion.shown_name(by)}, at {now}, reason, and whether the pipeline may build the same data "
                              f"again ({'yes' if allow_rebuild else 'no'}).", ""]
                else:
                    r = promotion.rollback(client, key, by, reason, now=now)
                    lines += [f"**ROLLED BACK.** Version {r['champion']} is the champion of {name} again. "
                              f"Version {r['rolled_back_version']} is set aside (kept in the registry, marked "
                              f"rolled back by {promotion.shown_name(by)}, at {now}, with the reason).", ""]
                deploy = action in CHANGES_CHAMPION
            except promotion.PromotionError as e:
                ok = False
                lines += [f"**REFUSED.** {e}. Nothing was changed.", ""]

    after = promotion.status(client, key)
    lines += ["## Step 5 · The registry after", ""] + registry_table(after) + \
             [f"**Version history of {key}**", ""] + history_lines(key, client)
    champion = after["champion"]["version"] if after["champion"] else ""
    lines += ["## Step 6 · Deploy", ""]
    if deploy:
        lines += [f"The champion changed, so the live API must change too. The next job of this run rebuilds "
                  f"the Docker image with version {champion} of {name} (downloaded from the registry by its "
                  f"`champion` alias), runs every check on it, publishes it and deploys it. The last job "
                  f"then asks the live API which version it serves and confirms it is {champion}.", ""]
    else:
        lines += ["Nothing to deploy: the champion did not change, so the live API serves what it served before.", ""]
    return "\n".join(lines) + "\n", ok, deploy, champion


def main(argv=None):
    p = argparse.ArgumentParser(description="One human decision about one model, written step by step")
    p.add_argument("action", choices=["status", "approve", "reject", "rollback"])
    p.add_argument("model", choices=list(promotion.REGISTERED))
    p.add_argument("--by", default=os.getenv("GITHUB_ACTOR", ""))
    p.add_argument("--reason", default="")
    p.add_argument("--allow-rebuild", action="store_true")
    a = p.parse_args(argv)
    text, ok, deploy, champion = run(a.action, a.model, a.by, a.reason, a.allow_rebuild)
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text)
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"deploy={'true' if deploy else 'false'}\nchampion={champion}\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
