"""P11.2 to P11.4 (DEC-89): the record says what the scripts do. The record is read from docs/decisions.md."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import claims as C  # noqa: E402
import p11_results_spec as S  # noqa: E402


@pytest.fixture(scope="module")
def dec():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert "\n## DEC-89\n" in "\n" + text
    sec = text[text.index("## DEC-89\n"):]
    nxt = re.search(r"^## DEC-\d+$", sec[10:], re.M)
    return sec if nxt is None else sec[:10 + nxt.start()]


def test_the_record_has_its_items_in_order_and_is_dated(dec):
    assert re.findall(r"^\(([a-n])\) ", dec, re.M) == list("abcdefghijklmn")
    assert "Written 2026-12-21" in dec and "no flight was read" in dec.lower()


def test_the_record_names_the_files_and_the_outputs(dec):
    for w in ("scripts/p11_results_spec.py", "scripts/make_results.py", "scripts/trace.py", "scripts/claims.py", "scripts/p11b_record.py",
              "tests/test_p11b_trace.py", "tests/test_p11b_claims.py", "tests/test_p11b_record.py", "tests/test_p11b_dec89.py",
              "docs/results.md", "docs/results/P11_trace.json", "docs/results/P11_claims.json"):
        assert w in dec, w


def test_the_record_names_the_record_files_and_the_thresholds(dec):
    for k, (rel, _) in S.RECORD_FILES.items():
        assert k in dec and rel in dec, k
    assert "CLAIM3_RECALL_MIN" in dec and "CLAIM3_FALSE_ALARM_MAX" in dec
    assert str(C.DEFAULT_RECALL_MIN) in dec and str(C.DEFAULT_FALSE_ALARM_MAX) in dec
    assert C.BEGIN in dec and C.END in dec


def test_the_record_keeps_the_limits(dec):
    for s in ("not recomputed", "not checked", "G10.5", "CPU variant only", "Rule C1 is a finding", "This is a reading", "do not show"):
        assert s.lower() in dec.lower(), s
    assert "were not run on the real files" in dec
