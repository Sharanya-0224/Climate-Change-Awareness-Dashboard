"""
promotion.py  (src/models/promotion.py)

Step 4 of the retraining loop: a retrained model does not replace the champion by
itself. It waits as a CHALLENGER until a person approves it.

    python3 src/models/promotion.py status   m3
    python3 src/models/promotion.py history  m3      # every version and what happened to it
    python3 src/models/promotion.py approve  m3 --by sara
    python3 src/models/promotion.py reject   m3 --by sara --reason "report card looks off"
    python3 src/models/promotion.py rollback m3 --by sara --reason "live errors after deploy"

The contract (the same for all four models, rain included)
  Aliases in the MLflow Model Registry:
    champion     the version the API serves (CI downloads models:/<name>@champion)
    challenger   at most one version per model: passed every quality gate and the
                 comparison with the champion, and is waiting for a person
  Training and registration scripts NEVER move "champion". They register a version,
  point "challenger" at it and stop. Only approve() and rollback() below move it.

  Tags on a challenger version
    gates / gates_passed       every gate passed ("all passed", or rain's "9/9")
    promotion_status           pending_approval
    compared_with_version      the champion's version at the time
    comparison_note            one line with the numbers
    final_exam_skill_pct, champion_model     for the dashboard
  approve() adds   promotion_status=approved, approved_by, approved_at,
                   previous_champion_version   (and marks the old one "replaced")
  reject()  sets   promotion_status=rejected, rejected_by, rejected_at, rejection_reason,
                   rebuild_allowed. Normally a rejected build is final for its data: the
                   pipeline does not build that data again by itself. --allow-rebuild is for
                   a rejection that is about HOW the version was built, not about the model
                   (for example "built on a laptop while testing"): the pipeline may then
                   build the same data again on its next run.
  rollback() moves "champion" back to previous_champion_version and marks the version
                   it leaves as rolled_back (with who, when and why)

Why a person: the gates check what can be measured automatically. Whether a new
model should face users is a judgment with consequences, so someone accountable
makes it, and the registry records who and when (governance).

After approve or rollback the live API still runs the old image: the deploy job
(CI) must run to download the new champion. The Promote workflow does that.

Every function takes the registry client as an argument, so the rules are tested
with a stand-in and no test touches the real registry.
"""
import argparse
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

CHAMPION, CHALLENGER = "champion", "challenger"
REGISTERED = {"m1": "m1_country_emissions", "m2": "m2_co2_growth",
              "m3": "m3_india_temperature", "rain": "rain_v2_3month_lgbm"}
PENDING, APPROVED, REJECTED, REPLACED, ROLLED_BACK = \
    "pending_approval", "approved", "rejected", "replaced", "rolled_back"

WORD_JOINER = "\u2060"     # an invisible character that is never shown


def shown_name(name):
    """A person's name as written on a GitHub run page.

    GitHub hides every piece of text that equals a stored secret, and our GitHub
    username is also stored as a registry login, so "Decided by" showed as ***.
    An invisible word joiner after the first letter keeps the name readable but no
    longer equal to the secret. Display only: the registry tags keep the real name."""
    name = "" if name is None else str(name)
    return name[0] + WORD_JOINER + name[1:] if len(name) > 1 else name


class PromotionError(Exception):
    """The request was refused; the message says why. Nothing was changed."""


def _client():
    try:
        from dotenv import load_dotenv
        load_dotenv(dotenv_path=Path(".env"))
    except ImportError:
        pass
    import mlflow
    return mlflow.MlflowClient()


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


PROBE_ALIAS = "nosuchaliasprobe"      # an alias no version will ever carry


def _signature(error):
    return error.__class__.__name__, str(getattr(error, "error_code", "")) or str(error)[:60]


def _means_no_such_alias(client, name, error):
    """Did the registry mean "no version carries this alias"?
    Plain MLflow says so in words (RESOURCE_DOES_NOT_EXIST / not found). DagsHub answers
    with a bare INVALID_PARAMETER_VALUE, which could also mean something else, so it is
    not taken on trust: the model itself must exist, and an alias that certainly does not
    exist must get exactly the same answer. Anything else is a real error."""
    text = f"{error.__class__.__name__} {error}".lower()
    if "not found" in text or "does not exist" in text or "resource_does_not_exist" in text:
        return True
    if "invalid_parameter_value" not in text:
        return False
    client.get_registered_model(name)                 # raises if the model itself is the problem
    try:
        client.get_model_version_by_alias(name, PROBE_ALIAS)
    except Exception as probe:
        return _signature(probe) == _signature(error)
    return False


def version_with_alias(client, name, alias):
    """The version number (text) carrying this alias, or None if no version does."""
    try:
        return str(client.get_model_version_by_alias(name, alias).version)
    except Exception as e:
        if _means_no_such_alias(client, name, e):
            return None
        raise


def tags_of(client, name, version):
    return dict(client.get_model_version(name, version).tags or {})


def gates_all_passed(tags):
    """m1-m3 write gates="all passed"; rain writes gates_passed="9/9" (passed/total)."""
    if tags.get("gates") == "all passed":
        return True
    counted = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", str(tags.get("gates_passed", "")))
    return bool(counted) and int(counted[2]) > 0 and counted[1] == counted[2]


# ---------------------------------------------------------------- at registration time
def registration_plan(serving_version, comparison_note=""):
    """Which alias a freshly registered version gets, and its promotion tags.
    The very first version of a model has nothing to be compared with and becomes
    champion directly; every later one becomes challenger and waits."""
    if serving_version is None:
        return CHAMPION, {"promotion_status": APPROVED,
                          "comparison_note": "first version of this model: no champion to compare with"}
    return CHALLENGER, {"promotion_status": PENDING, "compared_with_version": str(serving_version),
                        "comparison_note": comparison_note[:500]}


# ---------------------------------------------------------------- the three human actions
def status(client, key):
    name = REGISTERED[key]
    out = {"model": key, "name": name}
    for alias in (CHAMPION, CHALLENGER):
        version = version_with_alias(client, name, alias)
        out[alias] = None if version is None else {"version": version, "tags": tags_of(client, name, version)}
    return out


def approve(client, key, by, now=None):
    """Make the challenger the champion. Refuses unless a challenger exists, every gate
    passed, and it is waiting for approval."""
    name, now = REGISTERED[key], now or _now()
    if not str(by or "").strip():
        raise PromotionError("say who approves (--by): an approval without a name is not a record")
    new = version_with_alias(client, name, CHALLENGER)
    if new is None:
        raise PromotionError(f"{name} has no challenger to approve")
    tags = tags_of(client, name, new)
    if not gates_all_passed(tags):
        raise PromotionError(f"{name} version {new} does not carry 'every gate passed' "
                             f"(gates={tags.get('gates')!r}, gates_passed={tags.get('gates_passed')!r})")
    if tags.get("promotion_status") != PENDING:
        raise PromotionError(f"{name} version {new} is not waiting for approval "
                             f"(promotion_status={tags.get('promotion_status')!r}, expected {PENDING!r})")
    old = version_with_alias(client, name, CHAMPION)
    client.set_registered_model_alias(name, CHAMPION, new)
    client.delete_registered_model_alias(name, CHALLENGER)
    for k, v in {"promotion_status": APPROVED, "approved_by": by, "approved_at": now,
                 "previous_champion_version": old or ""}.items():
        client.set_model_version_tag(name, new, k, v)
    if old and old != new:
        client.set_model_version_tag(name, old, "promotion_status", REPLACED)
        client.set_model_version_tag(name, old, "replaced_by_version", new)
    return {"model": key, "name": name, "action": "approved", "champion": new, "previous_champion": old,
            "by": by, "at": now}


def reject(client, key, by, reason="", now=None, allow_rebuild=False):
    """Turn the challenger down. The champion is untouched; the version stays in the
    registry (nothing is deleted) with the reason. allow_rebuild=True lets the pipeline
    build the same data again (see the contract above)."""
    name, now = REGISTERED[key], now or _now()
    if not str(by or "").strip():
        raise PromotionError("say who rejects (--by)")
    version = version_with_alias(client, name, CHALLENGER)
    if version is None:
        raise PromotionError(f"{name} has no challenger to reject")
    client.delete_registered_model_alias(name, CHALLENGER)
    for k, v in {"promotion_status": REJECTED, "rejected_by": by, "rejected_at": now,
                 "rejection_reason": reason[:500],
                 "rebuild_allowed": "true" if allow_rebuild else "false"}.items():
        client.set_model_version_tag(name, version, k, v)
    return {"model": key, "name": name, "action": "rejected", "version": version,
            "champion": version_with_alias(client, name, CHAMPION), "by": by, "at": now,
            "rebuild_allowed": bool(allow_rebuild)}


def rollback(client, key, by, reason="", now=None):
    """Go back to the champion that served before the current one."""
    name, now = REGISTERED[key], now or _now()
    if not str(by or "").strip():
        raise PromotionError("say who rolls back (--by)")
    current = version_with_alias(client, name, CHAMPION)
    if current is None:
        raise PromotionError(f"{name} has no champion")
    previous = tags_of(client, name, current).get("previous_champion_version")
    if not previous:
        raise PromotionError(f"{name} version {current} does not record a previous champion: "
                             f"nothing to roll back to")
    if not gates_all_passed(tags_of(client, name, previous)):
        raise PromotionError(f"{name} version {previous} does not carry 'every gate passed'")
    client.set_registered_model_alias(name, CHAMPION, previous)
    for k, v in {"promotion_status": ROLLED_BACK, "rolled_back_by": by, "rolled_back_at": now,
                 "rollback_reason": reason[:500]}.items():
        client.set_model_version_tag(name, current, k, v)
    for k, v in {"promotion_status": APPROVED, "restored_by": by, "restored_at": now}.items():
        client.set_model_version_tag(name, previous, k, v)
    return {"model": key, "name": name, "action": "rolled_back", "champion": previous,
            "rolled_back_version": current, "by": by, "at": now}


def history(client, key, limit=50):
    """Every version of the model, newest first, with what happened to it. This is the
    audit trail: who approved, rejected or rolled back which version, when and why."""
    name = REGISTERED[key]
    try:
        numbers = sorted({int(v.version) for v in client.search_model_versions(f"name='{name}'")})
    except Exception:                 # a server that cannot list: walk the numbers until one is missing
        numbers = []
        for n in range(1, limit + 1):
            try:
                client.get_model_version(name, str(n))
            except Exception:
                break
            numbers.append(n)
    champion, challenger = (version_with_alias(client, name, a) for a in (CHAMPION, CHALLENGER))
    rows = []
    for n in reversed(numbers):
        tags = tags_of(client, name, str(n))
        role = "champion" if str(n) == champion else "challenger" if str(n) == challenger else ""
        rows.append({"version": str(n), "role": role, "tags": tags})
    return rows


HISTORY_SHOW = ["promotion_status", "champion_model", "final_exam_skill_pct", "data_md5", "dataset_md5",
                "compared_with_version", "approved_by", "approved_at", "previous_champion_version",
                "rejected_by", "rejected_at", "rejection_reason", "rebuild_allowed",
                "rolled_back_by", "rolled_back_at", "rollback_reason", "replaced_by_version"]


def _print_history(key, rows):
    print(f"{REGISTERED[key]}: {len(rows)} version(s), newest first")
    for r in rows:
        print(f"  version {r['version']}" + (f"   <- {r['role']}" if r["role"] else ""))
        for k in HISTORY_SHOW:
            if r["tags"].get(k) not in (None, ""):
                print(f"      {k:<26} {r['tags'][k]}")


# ---------------------------------------------------------------- command line
SHOW = ["promotion_status", "champion_model", "final_exam_skill_pct", "gates", "gates_passed",
        "compared_with_version", "comparison_note", "approved_by", "approved_at",
        "rejected_by", "rejected_at", "rejection_reason", "rebuild_allowed",
        "previous_champion_version", "data_md5", "dataset_md5"]


def _print_status(s):
    print(f"{s['name']}")
    for alias in (CHAMPION, CHALLENGER):
        entry = s[alias]
        if entry is None:
            print(f"  {alias:<10} none")
            continue
        print(f"  {alias:<10} version {entry['version']}")
        for k in SHOW:
            if entry["tags"].get(k) not in (None, ""):
                print(f"      {k:<26} {entry['tags'][k]}")


def main(argv=None):
    p = argparse.ArgumentParser(description="Approve, reject or roll back a model version")
    p.add_argument("action", choices=["status", "history", "approve", "reject", "rollback"])
    p.add_argument("model", choices=list(REGISTERED))
    p.add_argument("--by", default="", help="who decides (GitHub name); recorded on the version")
    p.add_argument("--reason", default="", help="why (reject and rollback)")
    p.add_argument("--allow-rebuild", action="store_true",
                   help="with reject: the pipeline may build the same data again on its next run")
    a = p.parse_args(argv)
    client = _client()
    try:
        if a.action == "status":
            _print_status(status(client, a.model))
            return 0
        if a.action == "history":
            _print_history(a.model, history(client, a.model))
            return 0
        result = {"approve": lambda: approve(client, a.model, a.by),
                  "reject": lambda: reject(client, a.model, a.by, a.reason, allow_rebuild=a.allow_rebuild),
                  "rollback": lambda: rollback(client, a.model, a.by, a.reason)}[a.action]()
    except PromotionError as e:
        print(f"REFUSED: {e}")
        return 1
    if result["action"] == "approved":
        print(f"APPROVED: {result['name']} version {result['champion']} is now champion "
              f"(was version {result['previous_champion']}), by {result['by']}")
    elif result["action"] == "rejected":
        print(f"REJECTED: {result['name']} version {result['version']}; champion stays "
              f"version {result['champion']}, by {result['by']}"
              + ("; the pipeline may build this data again" if result.get("rebuild_allowed") else ""))
    else:
        print(f"ROLLED BACK: {result['name']} champion is version {result['champion']} again "
              f"(version {result['rolled_back_version']} set aside), by {result['by']}")
    if result["action"] != "rejected":
        print("The live API changes only after the deploy job runs (it downloads the champion).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
