"""P11.1 (DEC-88): the record says what the script does. The record is read from docs/decisions.md."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import p11_holdout as ph  # noqa: E402


@pytest.fixture(scope="module")
def dec():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert "\n## DEC-88\n" in "\n" + text
    sec = text[text.index("## DEC-88\n"):]
    nxt = re.search(r"^## DEC-\d+$", sec[10:], re.M)
    return sec if nxt is None else sec[:10 + nxt.start()]


def test_the_record_has_its_items_in_order_and_is_dated_before_any_number(dec):
    letters = re.findall(r"^\(([a-p])\) ", dec, re.M)
    assert letters == list("abcdefghijklmnop")
    assert "Written 2026-12-06, before the HOLDOUT was opened and before any HOLDOUT number exists (R8)" in dec


def test_the_record_names_the_files_and_the_constants_of_the_script(dec):
    for f in (ph.OUT_JSON, ph.OUT_MD, ph.OUT_CSV):
        assert Path(f).name in dec
    for word in ("scripts/p11_holdout.py", "scripts/p11_record.py", "scripts/run_p11.sh", "tests/test_p11a_holdout.py", "tests/test_p11a_record.py", "tests/test_p11a_dec88.py"):
        assert word in dec
    assert f"DRY_N {ph.DRY_N}" in dec and f"IG_CHUNK {ph.IG_CHUNK}" in dec and f"FWD_BATCH {ph.FWD_BATCH}" in dec
    for flag in ("--check", "--dry-run", "--run --open-holdout-once", "--resume-after-fix"):
        assert flag in dec
    assert ph.RUN_DIR in dec and ph.DRY_DIR in dec and "attempt.json" in dec


def test_the_record_keeps_the_readings_that_the_readme_needs(dec):
    for s in ("one seed", "no spread", "FB11.1", "fp32", "Wilson", "MIN_CLASS_FLIGHTS", "R14", "test of the plumbing", "one group"):
        assert s.lower() in dec.lower(), s


def test_the_record_does_not_promise_what_was_not_done(dec):
    assert "No HOLDOUT file was opened to write this record." in dec
    assert "is an estimate and not a measurement" in dec
    assert "could not be run there" in dec
