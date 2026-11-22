"""DEC-76 and STATUS.md (package P10B)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def records():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^(?=## DEC-\d+\s*$)", text)
    return {re.match(r"## (DEC-\d+)", p).group(1): p for p in parts if p.startswith("## DEC-")}


def test_dec76_is_present_once_and_after_dec75():
    heads = re.findall(r"(?m)^## (DEC-\d+)\s*$", (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8"))
    assert heads.count("DEC-76") == 1 and heads.index("DEC-76") == heads.index("DEC-75") + 1


def test_frozen_copy_of_p9_is_still_a_prefix():
    live = (ROOT / "docs" / "decisions.md").read_bytes()
    frozen = (ROOT / "docs" / "decisions_P9_frozen.md").read_bytes()
    assert frozen and live.startswith(frozen)


def test_dec76_has_its_items_and_the_readings_it_settles():
    d = records()["DEC-76"]
    for item in "abcdefghijklm":
        assert f"\n({item}) " in d, item
    for word in ("DEC-73 (g)", "DEC-71 (c)", "FB9.2", "y_binary = 1", "u_from_key", "Table P8-A", "G10.1"):
        assert word in d, word


def test_status_rows():
    s = (ROOT / "STATUS.md").read_text(encoding="utf-8")
    assert "| P10.3 | DONE |" in s and "| P10.8 | DONE |" in s
    assert re.search(r"\| G10\.1 \| GATE \| (not run|PASS|FAIL) \|", s)  # not run before the end-to-end run (P10C, P10E), PASS after it (P10F)
    assert re.search(r"\| P10\.4 \| (TODO|DONE) \|", s)  # TODO before P10.C, DONE after it
