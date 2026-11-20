"""DEC-72: the record of how P9.3 and P9.4 were filled, and what package P9D adds. It agrees with grounding/g1.py."""
import re
from pathlib import Path

from grounding import g1

ROOT = Path(__file__).resolve().parents[1]


def dec72():
    t = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert t.count("\n## DEC-72\n") + t.startswith("## DEC-72\n") == 1
    i = t.index("## DEC-72\n")
    j = t.find("\n## DEC-", i + 5)
    return t[i:j + 1 if j >= 0 else len(t)]


def test_dec72_is_there_once_and_comes_right_after_dec71():
    t = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    heads = re.findall(r"^## (DEC-\d+)\s*$", t, flags=re.M)
    assert heads.count("DEC-72") == 1 and heads[heads.index("DEC-72") - 1] == "DEC-71"


def test_it_says_that_it_was_written_after_the_entries_and_that_verified_stayed_the_users():
    t = dec72()
    assert "AFTER the entries were made" in t and "a record of what happened, not a plan" in t
    assert "was set by the user by hand" in t and "Claude did not edit the two yaml files and did not set verified" in t
    assert "DEC-68 (b)" in t and "DEC-70" in t and "R18" in t


def test_it_names_what_verified_does_not_say():
    t = dec72()
    assert "does not say that the ATA chapter or the expected channels were validated" in t and "Class 13 has empty POH fields and verified: true" in t


def test_the_files_and_the_command_it_names_are_those_of_the_code():
    t = dec72()
    for rel in g1.INPUTS:
        assert Path(rel).name in t or rel in t, rel
    assert "python -m grounding.g1 --check" in t and "grounding/g1.py" in t and g1.G94_TEST in t and g1.OUT in t


def test_it_names_the_one_test_change_and_the_four_limits():
    t = dec72()
    assert "tests/test_p9a_issue_map.py" in t and "test_validate_finds_each_defect" in t
    for s in ("E1 OilT max 245 degF", "E1 OilP min 20 psi and max 115 psi", "E1 RPM max 2700 rpm", "Section 2 page 2-5"):
        assert s in t, s


def test_the_lock_is_not_in_this_package():
    t = dec72()
    assert "(h) Not in this package." in t and "tag lock-P9" in t and "This package makes G1.md as an uncommitted file" in t
