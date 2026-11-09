"""Frozen copy of the decision records at lock-P6 (DEC-54).

docs/decisions.md must start with the bytes of docs/decisions_P6_frozen.md (DEC-01 to DEC-54). That file must start with the bytes of
docs/decisions_P5_frozen.md (DEC-01 to DEC-49). New records go at the end of docs/decisions.md. An old record changes only by the unlock procedure (PLAN 5.3).
The self-tests show that the check sees a changed record.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "docs" / "decisions.md"
FROZEN_P5 = ROOT / "docs" / "decisions_P5_frozen.md"
FROZEN_P6 = ROOT / "docs" / "decisions_P6_frozen.md"
FIXTURE_MARK = "_analysis_reader_not_loaded"
FIXTURE_FILES = ["tests/test_p6b_extract.py", "tests/test_p6d_torch.py"]


def starts_with_frozen(live: bytes, frozen: bytes) -> bool:
    return len(frozen) > 0 and live.startswith(frozen)


def record_numbers(text: str):
    return [int(n) for n in re.findall(r"^## DEC-(\d+)\s*$", text, flags=re.M)]


def test_live_decisions_start_with_the_p6_frozen_text():
    assert starts_with_frozen(LIVE.read_bytes(), FROZEN_P6.read_bytes())


def test_p6_frozen_text_starts_with_the_p5_frozen_text():
    assert starts_with_frozen(FROZEN_P6.read_bytes(), FROZEN_P5.read_bytes())


def test_p6_frozen_text_ends_with_the_records_dec_50_to_dec_54_once_each():
    numbers = record_numbers(FROZEN_P6.read_text(encoding="utf-8"))
    assert numbers[-5:] == [50, 51, 52, 53, 54]
    assert all(numbers.count(n) == 1 for n in range(50, 55))


def test_p6_frozen_text_ends_with_a_newline():
    assert FROZEN_P6.read_bytes().endswith(b"\n")


def test_the_shared_process_fixture_is_in_the_two_tests():
    for rel in FIXTURE_FILES:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert FIXTURE_MARK in text, rel
        assert "data.ncmapss_analysis" in text, rel


# ---- self-tests: the check must see a change ----


def test_self_appended_record_is_accepted():
    frozen = b"## DEC-1\nA\n\n## DEC-2\nB\n"
    assert starts_with_frozen(frozen + b"\n## DEC-3\nC\n", frozen)


def test_self_changed_old_record_is_seen():
    frozen = b"## DEC-1\nA\n\n## DEC-2\nB\n"
    assert not starts_with_frozen(b"## DEC-1\nA changed\n\n## DEC-2\nB\n", frozen)


def test_self_removed_text_is_seen():
    frozen = b"## DEC-1\nA\n\n## DEC-2\nB\n"
    assert not starts_with_frozen(b"## DEC-1\nA\n", frozen)


def test_self_empty_frozen_text_is_not_accepted():
    assert not starts_with_frozen(b"anything", b"")


def test_self_record_numbers():
    assert record_numbers("## DEC-1\nx\n## DEC-02\ny\n### DEC-9\n") == [1, 2]
