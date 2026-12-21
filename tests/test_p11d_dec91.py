"""P11.7 first part (DEC-91): the record says what the package does. The record is read from docs/decisions.md."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def dec():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert "\n## DEC-91\n" in "\n" + text
    sec = text[text.index("## DEC-91\n"):]
    nxt = re.search(r"^## DEC-\d+$", sec[10:], re.M)
    return sec if nxt is None else sec[:10 + nxt.start()]


def test_the_record_has_its_items_in_order_and_is_dated(dec):
    assert re.findall(r"^\(([a-g])\) ", dec, re.M) == list("abcdefg")
    assert "Written 2026-12-21" in dec and "no flight was read" in dec.lower()


def test_the_record_keeps_the_decisions_and_the_limits(dec):
    for s in (".gitignore", "skills-lock.json", "ghcr.io/rohnnam/fleetstate-api:cpu", "ghcr.io/rohnnam/fleetstate-dashboard:cpu", "not published", "G10.5 is skipped",
              "without a login", "was not checked", "was not run here", "lock-P10", "tag lock-P11", "tests/test_p11d_repo.py", "scripts/p11d_record.py"):
        assert s in dec, s
