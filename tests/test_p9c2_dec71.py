"""DEC-71: written before any NTSB class count exists; says what package P9C-2 does and agrees with the code and with grounding/ntsb_codes_dec71.json."""
import re
from pathlib import Path

from grounding import ntsb_counts as nc

ROOT = Path(__file__).resolve().parents[1]


def dec71():
    t = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert t.count("\n## DEC-71\n") + t.startswith("## DEC-71\n") == 1
    i = t.index("## DEC-71\n")
    j = t.find("\n## DEC-", i + 5)
    return t[i:j + 1 if j >= 0 else len(t)]


def test_dec71_is_there_once_and_comes_right_after_dec70():
    t = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    heads = re.findall(r"^## (DEC-\d+)\s*$", t, flags=re.M)
    assert heads.count("DEC-71") == 1 and heads[heads.index("DEC-71") - 1] == "DEC-70"


def test_it_says_when_it_was_written_and_that_no_count_was_seen():
    t = dec71()
    assert "Written 2026-11-20" in t and "BEFORE any count per issue class exists (R8)" in t
    assert "has not been run on the real files" in t and "no class count has been seen" in t


def test_the_rule_in_the_text_is_the_rule_in_the_code():
    t = dec71()
    assert nc.PRIMARY_MODEL.pattern == "(?:C|CE)?F?172(?:SP|[A-Z])?" and "(C|CE)?F?172(SP|[A-Z])?" in t
    assert nc.RULE_ID == "cessna172_fixed_gear_family/1"
    for s in ("TEXTRON AVIATION", "does not keep 172RG, 172XP, R172, R172E, R172K, FR172, FR172J, P172D", "five other rules", "2008 to 2026"):
        assert s in t, s


def test_every_code_of_the_json_is_in_the_class_line_of_the_text():
    t = dec71()
    codes = nc.load_dec71_codes(ROOT / nc.CODES_FILE)
    names = list(codes)
    for k in range(1, 15):
        m = re.search(rf"^  {k} {re.escape(names[k - 1])}: (.*)$", t, flags=re.M)
        assert m, f"class {k} has no line in DEC-71 (c)"
        line = m.group(1)
        if not codes[names[k - 1]]:
            assert "no code" in line, k
        for c in codes[names[k - 1]]:
            assert c in line, (k, c)
    assert "the baffle classes 15, 16, 17, 18, 19" in t
    for k in range(14, 19):
        assert codes[names[k]] == ["F:01.05.71.12"]


def test_it_says_what_a_count_is_and_what_is_not_independent_and_what_was_not_tested():
    t = dec71()
    for s in ("distinct events (ev_id)", "last three digits of Occurrence_Code", "does not say how often that part issue happened", "Classes that share a code share the count",
              "A class with count 0 stays 0", "not independent", "(f) What was not tested", "(g) README carry-forwards", "codes_differ_from_dec71", "P10.8",
              "CONTEXT 10.3", "R9.2"):
        assert s in t, s


def test_it_restates_no_count_of_a_class():
    t = dec71()
    # the exploration counts of single nodes may be named in words, but no count of a class and no count of the real file is given as a number of events
    assert not re.search(r"\b\d[\d,]* events\b", t.replace("2,197 events", ""))
