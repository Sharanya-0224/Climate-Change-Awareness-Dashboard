"""
tests/test_monitoring_data_check.py

Retraining loop step 2: has new data arrived since the champion was trained?
The MLflow registry is replaced by a stand-in; nothing real is contacted.
"""
import hashlib
from types import SimpleNamespace

import pytest

from monitoring import data_check

LOCK = """schema: '2.0'
stages:
  features_m3:
    cmd: python make.py
    outs:
    - path: data/model_ready/m3_india_temp.csv
      hash: md5
      md5: aaa111
      size: 5
  features_m2:
    cmd: python make.py
    outs:
    - path: data/model_ready/m2_co2_growth.csv
      hash: md5
      md5: bbb222
      size: 5
"""


class FakeRegistry:
    def __init__(self, tags, version="2"):
        self.tags, self.version, self.asked = tags, version, []

    def get_model_version_by_alias(self, name, alias):
        self.asked.append((name, alias))
        return SimpleNamespace(version=self.version)

    def get_model_version(self, name, version):
        return SimpleNamespace(tags=self.tags)


@pytest.fixture
def lock(tmp_path):
    pytest.importorskip("yaml")
    path = tmp_path / "dvc.lock"
    path.write_text(LOCK)
    return path


def test_same_fingerprint_means_no_new_data(lock):
    r = data_check.new_data("m3", FakeRegistry({"data_md5": "aaa111"}), lock)
    assert r["new_data"] is False and r["champion_version"] == "2"
    assert r["trained_on"] == r["data_now"] == "aaa111"


def test_different_fingerprint_means_new_data(lock):
    r = data_check.new_data("m3", FakeRegistry({"data_md5": "old000"}), lock)
    assert r["new_data"] is True and "changed" in r["note"]


def test_it_asks_for_the_champion_of_the_right_model(lock):
    registry = FakeRegistry({"data_md5": "bbb222"})
    assert data_check.new_data("m2", registry, lock)["new_data"] is False
    assert registry.asked == [("m2_co2_growth", "champion")]


def test_registry_unreachable_is_unknown_not_yes(lock):
    class Broken:
        def get_model_version_by_alias(self, name, alias):
            raise ConnectionError("no network")
    r = data_check.new_data("m3", Broken(), lock)
    assert r["new_data"] is None and "could not read the champion" in r["note"]


def test_the_real_registry_is_switched_off_in_tests(lock):
    assert data_check.new_data("m3", lock_path=lock)["new_data"] is None


def test_champion_without_a_fingerprint_is_unknown(lock):
    r = data_check.new_data("m3", FakeRegistry({"gates": "all passed"}), lock)
    assert r["new_data"] is None and "no data fingerprint" in r["note"]


def test_rain_uses_its_own_tag_name_and_hook(lock, monkeypatch):
    monkeypatch.setattr(data_check.model_specs, "get",
                        lambda key: SimpleNamespace(current_data_fingerprint=lambda: "rain999"))
    r = data_check.new_data("rain", FakeRegistry({"dataset_md5": "rain123"}, version="3"), lock)
    assert r["new_data"] is True and r["trained_on"] == "rain123" and r["data_now"] == "rain999"


def test_a_model_without_a_hook_or_file_is_unknown(lock, monkeypatch):
    monkeypatch.setattr(data_check.model_specs, "get", lambda key: SimpleNamespace())
    r = data_check.new_data("rain", FakeRegistry({"dataset_md5": "rain123"}), lock)
    assert r["new_data"] is None and "current_data_fingerprint" in r["note"]


def test_file_not_in_the_lock_is_fingerprinted_directly(tmp_path, monkeypatch):
    pytest.importorskip("yaml")
    (tmp_path / "dvc.lock").write_text("schema: '2.0'\nstages: {}\n")
    data = tmp_path / "m1.csv"
    data.write_text("year,co2\n2024,1\n")
    monkeypatch.setitem(data_check.DATA_FILES, "m1", str(data))
    md5, where = data_check.current_fingerprint("m1", tmp_path / "dvc.lock")
    assert md5 == hashlib.md5(data.read_bytes()).hexdigest() and "the file" in where


# ---------------------------------------------------------------- was this data already used?
class Registry:
    """Aliases, tags and a list of versions, like the real registry."""

    def __init__(self, aliases, tags, can_list=True):
        self.aliases, self.tags, self.can_list = aliases, tags, can_list

    def get_model_version_by_alias(self, name, alias):
        if alias not in self.aliases:
            raise RuntimeError("RESOURCE_DOES_NOT_EXIST: alias not found")
        return SimpleNamespace(version=self.aliases[alias])

    def get_model_version(self, name, version):
        return SimpleNamespace(tags=self.tags.get(str(version), {}))

    def search_model_versions(self, query):
        if not self.can_list:
            raise RuntimeError("listing is not supported here")
        return [SimpleNamespace(version=v) for v in self.tags]


def test_a_waiting_challenger_built_from_this_data_is_found(lock):
    registry = Registry({"champion": "2", "challenger": "3"},
                        {"2": {"data_md5": "old000"}, "3": {"data_md5": "aaa111", "promotion_status": "pending_approval"}})
    r = data_check.new_data("m3", registry, lock)
    assert r["new_data"] is True and r["already_tried"] == {"version": "3", "status": "pending_approval"}


def test_a_rejected_build_is_found_even_without_an_alias(lock):
    registry = Registry({"champion": "2"},
                        {"2": {"data_md5": "old000"}, "3": {"data_md5": "aaa111", "promotion_status": "rejected"}})
    assert data_check.new_data("m3", registry, lock)["already_tried"] == {"version": "3", "status": "rejected"}


def test_a_build_from_other_data_does_not_count(lock):
    registry = Registry({"champion": "2"},
                        {"2": {"data_md5": "old000"}, "3": {"data_md5": "zzz999", "promotion_status": "rejected"}})
    r = data_check.new_data("m3", registry, lock)
    assert r["new_data"] is True and r["already_tried"] is None


def test_if_versions_cannot_be_listed_the_waiting_challenger_is_still_seen(lock):
    registry = Registry({"champion": "2", "challenger": "3"},
                        {"2": {"data_md5": "old000"}, "3": {"data_md5": "aaa111", "promotion_status": "pending_approval"}},
                        can_list=False)
    assert data_check.new_data("m3", registry, lock)["already_tried"]["version"] == "3"


def test_no_new_data_means_nothing_to_look_up(lock):
    registry = Registry({"champion": "2"}, {"2": {"data_md5": "aaa111"}})
    r = data_check.new_data("m3", registry, lock)
    assert r["new_data"] is False and r["already_tried"] is None


def test_a_build_rejected_with_rebuild_allowed_does_not_block_the_pipeline(lock):
    """Rejected because of HOW it was built (e.g. on a laptop): the same data may be built again."""
    registry = Registry({"champion": "2"},
                        {"2": {"data_md5": "old000"},
                         "3": {"data_md5": "aaa111", "promotion_status": "rejected", "rebuild_allowed": "true"}})
    r = data_check.new_data("m3", registry, lock)
    assert r["new_data"] is True and r["already_tried"] is None
    registry.tags["3"]["rebuild_allowed"] = "false"                  # an ordinary rejection still blocks
    assert data_check.new_data("m3", registry, lock)["already_tried"]["status"] == "rejected"
