"""DEC-68: written before any P9 number exists; says what the code of P9A does."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def dec68():
    t = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert t.count("\n## DEC-68\n") + t.startswith("## DEC-68\n") == 1
    i = t.index("## DEC-68\n")
    j = t.find("\n## DEC-", i + 5)
    return t[i:j + 1 if j >= 0 else len(t)]


def test_dec68_is_there_once_and_comes_right_after_dec67():
    t = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    heads = re.findall(r"^## (DEC-\d+)\s*$", t, flags=re.M)
    assert heads.count("DEC-68") == 1 and heads[heads.index("DEC-68") - 1] == "DEC-67"
    assert dec68().startswith("## DEC-68\n")


def test_it_says_when_it_was_written_and_that_no_p9_number_exists():
    t = dec68()
    assert "Written 2026-11-20" in t and "before any P9 number exists (R8)" in t and "lock-P8b" in t and "15:43 IST" in t


def test_it_records_the_plan_silent_choices_that_the_code_makes():
    t = dec68()
    for s in ("Only monitoring and mixed", "NO limit values", "not configured", "FAILS, so that an empty file is never a silent PASS",
              "min_duration_s", "a string such as \"max 245 degF\"", "POH 172S", "null if the class has no expected channels",
              "ntsb_precedent_count", "never downloads anything", "mdb-tables -1", "5 GiB", "docs/results/G1.md", "R18", "DEC-36",
              "verified: false", "72 in older ATA 100 lists", "not certain"):
        assert s in t, s


def test_it_does_not_decide_what_belongs_to_the_next_packages():
    t = dec68()
    assert "(f) Not in this package" in t and "DEC-69" in t and "R9.2" in t
    assert "APS" not in t and "LAC" not in t


def test_every_file_it_names_exists():
    t = dec68()
    for f in ("grounding/__init__.py", "grounding/issue_map.yaml", "grounding/issue_map.py", "grounding/envelopes_c172s.yaml", "grounding/envelopes.py",
              "grounding/report_fields.py", "grounding/ntsb.py"):
        assert f in t and (ROOT / f).is_file(), f
