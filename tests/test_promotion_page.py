"""
tests/test_promotion_page.py

The "Promote a model" button: one human decision, checked, carried out and written
step by step. The registry is the in-memory stand-in from test_promotion.py.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))
import check_live_version  # noqa: E402
import promotion  # noqa: E402
import promotion_page  # noqa: E402
from test_promotion import GOOD, NAME, FakeRegistry  # noqa: E402

NOW = "2026-12-01T10:00:00Z"


@pytest.fixture
def registry():
    """Version 2 serves; version 4 passed everything and waits. Version 3 was rejected earlier."""
    return FakeRegistry({(NAME, "champion"): "2", (NAME, "challenger"): "4"},
                        {(NAME, "2"): {"gates": "all passed", "champion_model": "linear_co2"},
                         (NAME, "3"): {"gates": "all passed", "promotion_status": "rejected"},
                         (NAME, "4"): dict(GOOD, champion_model="linear_co2", training_years="1951-2025")})


def test_approve_is_written_step_by_step_and_asks_for_a_deploy(registry):
    text, ok, deploy, champion = promotion_page.run("approve", "m3", "sara23chhabra", client=registry, now=NOW)
    assert ok and deploy and champion == "4"
    marks = ["## Step 1 · The request", "## Step 2 · The registry before", "## Step 3 · The checks",
             "## Step 4 · What was done", "## Step 5 · The registry after", "## Step 6 · Deploy"]
    places = [text.index(m) for m in marks]
    assert places == sorted(places)
    assert f"| Asked by | {promotion.shown_name('sara23chhabra')} |" in text and "| Action | **approve** |" in text
    assert "sara23chhabra" not in text          # GitHub would hide it as *** (it is also a stored secret)
    assert "champion: version 2 | challenger: version 4" in text         # before
    assert text.count("- passed:") == 4 and "FAILED" not in text
    assert "**APPROVED.** Version 4 is now the champion" in text and "replaces version 2" in text
    assert "champion: version 4 | challenger: none" in text              # after
    assert registry.tags[(NAME, "4")]["approved_by"] == "sara23chhabra"


def test_someone_who_does_not_own_the_model_is_refused_and_nothing_changes(registry):
    text, ok, deploy, champion = promotion_page.run("approve", "m3", "Sharanya-0224", client=registry, now=NOW)
    assert not ok and not deploy and champion == "2"
    assert f"**FAILED**: `{promotion.shown_name('Sharanya-0224')}` is an owner of m3" in text and "**REFUSED.**" in text
    assert registry.aliases[(NAME, "champion")] == "2" and registry.aliases[(NAME, "challenger")] == "4"
    assert "Nothing to deploy" in text


def test_each_model_has_an_owner_and_rain_is_its_owners():
    assert set(promotion_page.OWNERS) == set(promotion_page.promotion.REGISTERED)
    assert promotion_page.OWNERS["rain"] == ["Sharanya-0224"]


def test_approve_is_refused_when_a_gate_did_not_pass(registry):
    registry.tags[(NAME, "4")]["gates"] = "SOME FAILED"
    text, ok, deploy, _ = promotion_page.run("approve", "m3", "sara23chhabra", client=registry, now=NOW)
    assert not ok and not deploy and "**FAILED**: the challenger passed every quality gate" in text
    assert registry.aliases[(NAME, "champion")] == "2"


def test_reject_changes_nothing_live(registry):
    text, ok, deploy, champion = promotion_page.run("reject", "m3", "sara23chhabra", "report card looks off",
                                                    client=registry, now=NOW)
    assert ok and not deploy and champion == "2"
    assert "**REJECTED.** Version 4 is no longer the challenger" in text and "Nothing to deploy" in text
    assert "| Reason given | report card looks off |" in text


def test_rollback_goes_back_and_asks_for_a_deploy(registry):
    promotion_page.run("approve", "m3", "sara23chhabra", client=registry, now=NOW)
    text, ok, deploy, champion = promotion_page.run("rollback", "m3", "sara23chhabra", "live errors",
                                                    client=registry, now="2026-12-01T11:00:00Z")
    assert ok and deploy and champion == "2"
    assert "passed: the champion (version 4) records the version it replaced (version 2)" in text
    assert "**ROLLED BACK.** Version 2 is the champion" in text and "Version 4 is set aside" in text


def test_rollback_with_nothing_to_go_back_to_is_refused(registry):
    text, ok, deploy, _ = promotion_page.run("rollback", "m3", "sara23chhabra", "x", client=registry, now=NOW)
    assert not ok and not deploy and "**REFUSED.**" in text


def test_status_only_looks(registry):
    before = dict(registry.aliases)
    text, ok, deploy, champion = promotion_page.run("status", "m3", "anyone", client=registry, now=NOW)
    assert ok and not deploy and champion == "2" and registry.aliases == before
    assert "This run only looks" in text


def test_main_tells_github_whether_to_deploy(registry, monkeypatch, tmp_path):
    monkeypatch.setattr(promotion_page.promotion, "_client", lambda: registry)
    out, page = tmp_path / "out.txt", tmp_path / "page.md"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(page))
    assert promotion_page.main(["approve", "m3", "--by", "sara23chhabra"]) == 0
    assert out.read_text() == "deploy=true\nchampion=4\n" and "APPROVED" in page.read_text()
    assert promotion_page.main(["approve", "m3", "--by", "sara23chhabra"]) == 1        # no challenger left
    assert out.read_text().endswith("deploy=false\nchampion=4\n")


# ---------------------------------------------------------------- is the live API really serving it?
def test_waits_until_the_live_api_reports_the_new_version():
    answers = iter(["2", "2", RuntimeError("restarting"), "4"])

    def ask(url, key):
        value = next(answers)
        if isinstance(value, Exception):
            raise value
        return value
    ok, seen = check_live_version.wait_for("m3", "4", tries=10, pause=0, ask=ask, sleep=lambda s: None)
    assert ok and seen == ["2", "no answer (RuntimeError)", "4"]


def test_gives_up_and_says_what_it_saw():
    ok, seen = check_live_version.wait_for("m3", "4", tries=3, pause=0, ask=lambda url, key: "2",
                                           sleep=lambda s: None)
    assert not ok and seen == ["2"]
