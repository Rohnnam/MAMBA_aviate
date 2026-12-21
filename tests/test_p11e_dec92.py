"""P11.E (DEC-92): the record says what the package does. The record is read from docs/decisions.md."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def dec():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert "\n## DEC-92\n" in "\n" + text
    sec = text[text.index("## DEC-92\n"):]
    nxt = re.search(r"^## DEC-\d+$", sec[10:], re.M)
    return sec if nxt is None else sec[:10 + nxt.start()]


def test_the_record_has_its_items_in_order_and_is_dated(dec):
    assert re.findall(r"^\(([a-i])\) ", dec, re.M) == list("abcdefghi")
    assert "Written 2026-12-21" in dec and "no flight was read" in dec.lower()


def test_the_record_keeps_the_decision_the_reason_and_the_limits(dec):
    for s in ("Rename the script", "scripts/trace_results.py", "scripts/trace.py", "standard module `trace`", "tests/test_p5_runs.py", "tests/test_p5n_runs.py", "tests/test_p5o_e1.py",
              "DEC-38", "locks/P5.sha256", "PLAN.md and CONTEXT.md are not changed", "AMD-P11.1", "tests/test_p10h_webui_dec83.py", "refs/tags/lock-P10",
              "could not be rehearsed", "only the lines that name the script", "no result number changes", "DEC-93", "scripts/p11e_record.py", "tests/test_p11e_rename.py"):
        assert s in dec, s
