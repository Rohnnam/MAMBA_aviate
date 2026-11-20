"""DEC-70: written before any NTSB class count exists and before Claude read any POH page; says what package P9C-1 does."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def dec70():
    t = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert t.count("\n## DEC-70\n") + t.startswith("## DEC-70\n") == 1
    i = t.index("## DEC-70\n")
    j = t.find("\n## DEC-", i + 5)
    return t[i:j + 1 if j >= 0 else len(t)]


def test_dec70_is_there_once_and_comes_right_after_dec69():
    t = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    heads = re.findall(r"^## (DEC-\d+)\s*$", t, flags=re.M)
    assert heads.count("DEC-70") == 1 and heads[heads.index("DEC-70") - 1] == "DEC-69"


def test_it_says_when_it_was_written_and_that_nothing_was_seen():
    t = dec70()
    assert "Written 2026-11-20" in t and "17:05 IST" in t
    assert "before any NTSB count per issue class exists" in t and "before Claude has read any POH page" in t


def test_the_poh_rule_is_narrow():
    t = dec70()
    for s in ("Claude MAY read the attached POH pages", "does not edit grounding/issue_map.yaml", "does not set verified: true", "does not decide which limits to enter",
              "stay user tasks", "R18", "a reading, not a verification", "nothing is filled in from memory", "needs a new decision"):
        assert s in t, s


def test_it_restates_no_count_that_the_explore_command_prints():
    t = dec70()
    for bad in ("31,453", "32,010", "73,371", "6,471", "1,025", "(941)", "(262)"):
        assert bad not in t, bad
    assert "not restated here" in t and "2026-11-01" in t


def test_it_names_the_exploration_the_limits_and_what_comes_next():
    t = dec70()
    for s in ("this is not the final rule", "no owner, operator, registration, narrative or crew column", "2008 to 2026", "DEC-71", "R8", "R9.2", "FB9.2", "not independent",
              "97,140,358 bytes", "(f) What was not tested", "(g) README carry-forwards"):
        assert s in t, s
