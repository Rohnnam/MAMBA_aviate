"""Lock P5, DEC-49. docs/decisions.md may grow after lock-P5. The text that was in it at lock-P5 must not change.
docs/decisions_P5_frozen.md is a locked byte for byte copy of that text (see locks/P5.sha256)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "docs" / "decisions_P5_frozen.md"
NOW = ROOT / "docs" / "decisions.md"


def starts_with_frozen(now: bytes, frozen: bytes) -> bool:
    return len(frozen) > 0 and now.startswith(frozen)


def test_the_decisions_up_to_lock_p5_are_unchanged():
    assert FROZEN.is_file(), "docs/decisions_P5_frozen.md is missing"
    assert starts_with_frozen(NOW.read_bytes(), FROZEN.read_bytes()), (
        "docs/decisions.md does not start with the text frozen at lock-P5. Append new records at the end. "
        "Do not change an old record (PLAN 5.5, DEC-49).")


def test_the_check_accepts_an_append_and_refuses_an_edit():
    frozen = b"## DEC-1\nResult: a\n"
    assert starts_with_frozen(frozen + b"\n## DEC-2\nResult: b\n", frozen)
    assert not starts_with_frozen(b"## DEC-1\nResult: b\n\n## DEC-2\n", frozen)
    assert not starts_with_frozen(frozen[:-3], frozen)
    assert not starts_with_frozen(b"", frozen)
    assert not starts_with_frozen(frozen, b"")


def test_the_frozen_copy_holds_the_p5_records():
    t = FROZEN.read_text(encoding="utf-8")
    assert t.endswith("\n") and "## DEC-46" in t and "## DEC-48" in t and "## DEC-49" in t
