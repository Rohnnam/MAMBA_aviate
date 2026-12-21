"""P11.5 and P11.6 (DEC-90): the record says what the package does. The record is read from docs/decisions.md."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def dec():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert "\n## DEC-90\n" in "\n" + text
    sec = text[text.index("## DEC-90\n"):]
    nxt = re.search(r"^## DEC-\d+$", sec[10:], re.M)
    return sec if nxt is None else sec[:10 + nxt.start()]


def test_the_record_has_its_items_in_order_and_is_dated(dec):
    assert re.findall(r"^\(([a-i])\) ", dec, re.M) == list("abcdefghi")
    assert "Written 2026-12-21" in dec and "no flight was read" in dec.lower()


def test_the_record_names_the_files(dec):
    for w in ("README.md", "LICENSE", "docs/lit_check_P11_5.md", "scripts/p11c_record.py", "tests/test_p11c_readme.py",
              "tests/test_p11c_record.py", "tests/test_p11c_dec90.py", "docs/decisions.md", "STATUS.md"):
        assert w in dec, w


def test_the_record_keeps_the_decisions_and_the_limits(dec):
    for s in ("public", "MIT", "Rohnnam/MAMBA_aviate", "left as it is", "I did not find", "were not run", "Claude's; the user may overrule",
              "<!-- claims:begin -->", "G11.2", "P11.7", "P11.8", "does not show that a README sentence is right"):
        assert s in dec, s
    for c in ("Claim 1 SUPPORTED", "Claim 2 NOT SUPPORTED", "Claim 3 PARTIAL", "Claim 4 SUPPORTED"):
        assert c in dec, c
