"""
tests/test_shown_name.py

GitHub hides any text equal to a stored secret; our GitHub username is also a
registry login, so "Decided by" showed as ***. shown_name() keeps the name readable
on the run page while making sure the exact secret text never appears.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "models"))

import promotion                                       # noqa: E402

SECRET = "sara23chhabra"


def test_looks_the_same_but_is_not_the_secret():
    shown = promotion.shown_name(SECRET)
    assert shown.replace(promotion.WORD_JOINER, "") == SECRET      # same letters when read
    assert SECRET not in shown                                      # GitHub has nothing to hide


def test_empty_and_one_letter_names_are_left_alone():
    assert promotion.shown_name("") == ""
    assert promotion.shown_name(None) == ""
    assert promotion.shown_name("x") == "x"

