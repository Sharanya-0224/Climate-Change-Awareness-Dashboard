"""
tests/test_promotion.py

Retraining loop step 4: challenger -> (a person approves) -> champion, reject, rollback.
The registry is a stand-in kept in memory; nothing real is contacted.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))
import promotion  # noqa: E402

NAME = "m3_india_temperature"
GOOD = {"gates": "all passed", "promotion_status": "pending_approval", "compared_with_version": "2"}


class FakeRegistry:
    """Just enough of MLflow's registry: aliases and tags per version."""

    def __init__(self, aliases=None, tags=None):
        self.aliases = dict(aliases or {})                    # {(name, alias): version}
        self.tags = {k: dict(v) for k, v in (tags or {}).items()}   # {(name, version): {tag: value}}

    def get_model_version_by_alias(self, name, alias):
        if (name, alias) not in self.aliases:
            raise RuntimeError(f"RESOURCE_DOES_NOT_EXIST: Registered model alias {alias} not found")
        return SimpleNamespace(version=self.aliases[(name, alias)])

    def get_model_version(self, name, version):
        return SimpleNamespace(tags=self.tags.setdefault((name, str(version)), {}))

    def get_registered_model(self, name):
        if not any(n == name for n, _ in self.aliases) and not any(n == name for n, _ in self.tags):
            raise RuntimeError(f"RESOURCE_DOES_NOT_EXIST: model {name}")
        return SimpleNamespace(name=name)

    def set_registered_model_alias(self, name, alias, version):
        self.aliases[(name, alias)] = str(version)

    def delete_registered_model_alias(self, name, alias):
        self.aliases.pop((name, alias), None)

    def set_model_version_tag(self, name, version, key, value):
        self.tags.setdefault((name, str(version)), {})[key] = value


@pytest.fixture
def registry():
    """Version 2 is serving; version 3 was retrained, passed everything and is waiting."""
    return FakeRegistry({(NAME, "champion"): "2", (NAME, "challenger"): "3"},
                        {(NAME, "2"): {"gates": "all passed", "promotion_status": "approved"},
                         (NAME, "3"): GOOD})


# ---------------------------------------------------------------- at registration
def test_a_retrained_model_becomes_challenger_never_champion():
    alias, tags = promotion.registration_plan("2", "vs v2: same recipe, newer data")
    assert alias == "challenger" and tags["promotion_status"] == "pending_approval"
    assert tags["compared_with_version"] == "2" and "same recipe" in tags["comparison_note"]


def test_only_the_very_first_version_becomes_champion_directly():
    alias, tags = promotion.registration_plan(None)
    assert alias == "champion" and tags["promotion_status"] == "approved"


# ---------------------------------------------------------------- approve
def test_approve_moves_champion_and_records_who_and_when(registry):
    r = promotion.approve(registry, "m3", by="sara", now="2026-12-01T10:00:00Z")
    assert r["champion"] == "3" and r["previous_champion"] == "2"
    assert registry.aliases == {(NAME, "champion"): "3"}              # challenger alias is gone
    new = registry.tags[(NAME, "3")]
    assert new["promotion_status"] == "approved" and new["approved_by"] == "sara"
    assert new["approved_at"] == "2026-12-01T10:00:00Z" and new["previous_champion_version"] == "2"
    old = registry.tags[(NAME, "2")]
    assert old["promotion_status"] == "replaced" and old["replaced_by_version"] == "3"


def test_approve_needs_a_name(registry):
    with pytest.raises(promotion.PromotionError, match="who approves"):
        promotion.approve(registry, "m3", by="  ")
    assert registry.aliases[(NAME, "champion")] == "2"                # nothing changed


def test_approve_refuses_when_there_is_no_challenger(registry):
    registry.delete_registered_model_alias(NAME, "challenger")
    with pytest.raises(promotion.PromotionError, match="no challenger"):
        promotion.approve(registry, "m3", by="sara")


@pytest.mark.parametrize("tags, why", [
    ({"gates": "SOME FAILED", "promotion_status": "pending_approval"}, "every gate passed"),
    ({"promotion_status": "pending_approval"}, "every gate passed"),             # no gates tag at all
    ({"gates": "all passed", "promotion_status": "rejected"}, "not waiting"),
    ({"gates": "all passed"}, "not waiting"),                                    # never marked pending
    ({"gates_passed": "8/9", "promotion_status": "pending_approval"}, "every gate passed")])
def test_approve_refuses_a_version_that_did_not_earn_it(registry, tags, why):
    registry.tags[(NAME, "3")] = tags
    with pytest.raises(promotion.PromotionError, match=why):
        promotion.approve(registry, "m3", by="sara")
    assert registry.aliases[(NAME, "champion")] == "2" and registry.aliases[(NAME, "challenger")] == "3"


def test_rain_style_gates_tag_counts_as_passed():
    assert promotion.gates_all_passed({"gates_passed": "9/9"})
    assert not promotion.gates_all_passed({"gates_passed": "0/0"})
    assert not promotion.gates_all_passed({})


# ---------------------------------------------------------------- reject
def test_reject_leaves_the_champion_alone_and_keeps_the_reason(registry):
    r = promotion.reject(registry, "m3", by="sara", reason="report card looks off", now="t")
    assert r["champion"] == "2" and registry.aliases == {(NAME, "champion"): "2"}
    tags = registry.tags[(NAME, "3")]
    assert tags["promotion_status"] == "rejected" and tags["rejection_reason"] == "report card looks off"
    with pytest.raises(promotion.PromotionError):                    # a rejected version cannot be approved
        promotion.approve(registry, "m3", by="sara")


# ---------------------------------------------------------------- rollback
def test_rollback_returns_to_the_previous_champion(registry):
    promotion.approve(registry, "m3", by="sara", now="t1")
    r = promotion.rollback(registry, "m3", by="sharanya", reason="live errors", now="t2")
    assert r["champion"] == "2" and r["rolled_back_version"] == "3"
    assert registry.aliases[(NAME, "champion")] == "2"
    assert registry.tags[(NAME, "3")]["promotion_status"] == "rolled_back"
    assert registry.tags[(NAME, "3")]["rollback_reason"] == "live errors"
    assert registry.tags[(NAME, "2")]["promotion_status"] == "approved"
    assert registry.tags[(NAME, "2")]["restored_by"] == "sharanya"


def test_rollback_refuses_when_no_previous_champion_is_recorded(registry):
    with pytest.raises(promotion.PromotionError, match="nothing to roll back to"):
        promotion.rollback(registry, "m3", by="sara")                # version 2 never replaced anything
    assert registry.aliases[(NAME, "champion")] == "2"


# ---------------------------------------------------------------- status and command line
def test_status_shows_both_aliases(registry):
    s = promotion.status(registry, "m3")
    assert s["champion"]["version"] == "2" and s["challenger"]["version"] == "3"
    registry.delete_registered_model_alias(NAME, "challenger")
    assert promotion.status(registry, "m3")["challenger"] is None


def test_a_real_registry_error_is_not_mistaken_for_no_alias():
    class Down:
        def get_model_version_by_alias(self, name, alias):
            raise ConnectionError("503 service unavailable")
    with pytest.raises(ConnectionError):
        promotion.version_with_alias(Down(), NAME, "champion")


def test_command_line_refusal_exits_1_and_changes_nothing(registry, monkeypatch, capsys):
    monkeypatch.setattr(promotion, "_client", lambda: registry)
    assert promotion.main(["approve", "m3"]) == 1                    # no --by
    assert "REFUSED" in capsys.readouterr().out
    assert promotion.main(["approve", "m3", "--by", "sara"]) == 0
    assert "APPROVED" in capsys.readouterr().out and registry.aliases[(NAME, "champion")] == "3"
    assert promotion.main(["status", "m3"]) == 0



# ---------------------------------------------------------------- how DagsHub says "no such alias"
class RestException(Exception):
    """Shaped like mlflow.exceptions.RestException: a code and no useful words."""

    def __init__(self, code):
        super().__init__(f"{code}: Response: {{'error_code': '{code}'}}")
        self.error_code = code


class DagsHubLike(FakeRegistry):
    """A missing alias is answered with a bare INVALID_PARAMETER_VALUE (seen on 30 Nov 2026)."""

    def get_model_version_by_alias(self, name, alias):
        if (name, alias) not in self.aliases:
            raise RestException("INVALID_PARAMETER_VALUE")
        return SimpleNamespace(version=self.aliases[(name, alias)])


def test_dagshub_style_missing_alias_is_understood_as_none():
    registry = DagsHubLike({(NAME, "champion"): "2"}, {(NAME, "2"): {"gates": "all passed"}})
    assert promotion.version_with_alias(registry, NAME, "champion") == "2"
    assert promotion.version_with_alias(registry, NAME, "challenger") is None
    s = promotion.status(registry, "m3")
    assert s["champion"]["version"] == "2" and s["challenger"] is None


def test_the_same_code_for_a_different_reason_is_still_an_error():
    """If a certainly-missing alias gets a DIFFERENT answer, the first error meant something else."""
    class Odd(FakeRegistry):
        def get_model_version_by_alias(self, name, alias):
            if alias == promotion.PROBE_ALIAS:
                raise RestException("RESOURCE_EXHAUSTED")
            raise RestException("INVALID_PARAMETER_VALUE")
    registry = Odd({(NAME, "champion"): "2"})
    with pytest.raises(RestException):
        promotion.version_with_alias(registry, NAME, "challenger")


def test_a_model_that_does_not_exist_is_an_error_not_no_alias():
    registry = DagsHubLike()                                   # empty registry
    with pytest.raises(RuntimeError, match="RESOURCE_DOES_NOT_EXIST: model"):
        promotion.version_with_alias(registry, "typo_model", "champion")


# ---------------------------------------------------------------- reject, but let the pipeline rebuild
def test_reject_is_final_for_the_data_unless_rebuild_is_allowed(registry):
    r = promotion.reject(registry, "m3", by="sara", reason="model looks off", now="t")
    assert registry.tags[(NAME, "3")]["rebuild_allowed"] == "false" and r["rebuild_allowed"] is False


def test_reject_with_allow_rebuild_is_recorded(registry):
    r = promotion.reject(registry, "m3", by="sara", reason="built on a laptop while testing", now="t",
                         allow_rebuild=True)
    tags = registry.tags[(NAME, "3")]
    assert tags["promotion_status"] == "rejected" and tags["rebuild_allowed"] == "true" and r["rebuild_allowed"]
    assert registry.aliases == {(NAME, "champion"): "2"}             # the champion is untouched either way


# ---------------------------------------------------------------- every command prints its own result
def test_command_line_reject_and_rollback_print_without_error(registry, monkeypatch, capsys):
    """Found on 30 Nov 2026: reject did its work, then crashed while printing. Each action is run here."""
    monkeypatch.setattr(promotion, "_client", lambda: registry)
    assert promotion.main(["reject", "m3", "--by", "sara", "--reason", "laptop build", "--allow-rebuild"]) == 0
    out = capsys.readouterr().out
    assert "REJECTED" in out and "version 3" in out and "may build this data again" in out
    registry.set_registered_model_alias(NAME, "challenger", "4")
    registry.tags[(NAME, "4")] = dict(GOOD)
    assert promotion.main(["approve", "m3", "--by", "sara"]) == 0
    assert "APPROVED" in capsys.readouterr().out
    assert promotion.main(["rollback", "m3", "--by", "sara", "--reason", "demo"]) == 0
    out = capsys.readouterr().out
    assert "ROLLED BACK" in out and "version 2 again" in out


def test_history_lists_every_version_with_what_happened(registry, monkeypatch, capsys):
    monkeypatch.setattr(promotion, "_client", lambda: registry)       # this stand-in cannot list: numbers are walked
    promotion.reject(registry, "m3", by="sara", reason="laptop build", now="t", allow_rebuild=True)
    rows = promotion.history(registry, "m3", limit=3)
    assert [r["version"] for r in rows] == ["3", "2", "1"]
    assert rows[1]["role"] == "champion" and rows[0]["tags"]["promotion_status"] == "rejected"
    assert promotion.main(["history", "m3"]) == 0
    out = capsys.readouterr().out
    assert "version 2   <- champion" in out and "rejection_reason" in out and "laptop build" in out
