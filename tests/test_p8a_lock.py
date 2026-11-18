"""Frozen copy of the decision records at lock-P8a (DEC-64).

docs/decisions.md must start with the bytes of docs/decisions_P8a_frozen.md (DEC-01 to DEC-64). That file must start with the bytes of
docs/decisions_P7_frozen.md (DEC-01 to DEC-58). New records go at the end of docs/decisions.md (from DEC-65). An old record changes only by the unlock procedure (PLAN 5.3).
When locks/P8a.sha256 exists it must list the PLAN's files of the P8a lock and no binary weight file; P8.15 relies on it for configs/audit_thresholds.yaml.
The self-tests show that the check sees a changed record.
"""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "docs" / "decisions.md"
FROZEN_P7 = ROOT / "docs" / "decisions_P7_frozen.md"
FROZEN_P8A = ROOT / "docs" / "decisions_P8a_frozen.md"
LOCK = ROOT / "locks" / "P8a.sha256"


def starts_with_frozen(live: bytes, frozen: bytes) -> bool:
    return len(frozen) > 0 and live.startswith(frozen)


def record_numbers(text: str):
    return [int(n) for n in re.findall(r"^## DEC-(\d+)\s*$", text, flags=re.M)]


def locked_paths(text: str):
    out = []
    for line in text.splitlines():
        m = re.match(r"^[0-9a-fA-F]{64}[ \t]+\*?(.+)$", line.strip())
        if m:
            out.append(m.group(1).strip())
    return out


def record(text: str, number: int) -> str:
    start = text.index(f"## DEC-{number}\n")
    nxt = re.search(r"^## DEC-\d+\s*$", text[start + 5:], flags=re.M)
    return text[start:] if nxt is None else text[start:start + 5 + nxt.start()]


def test_live_decisions_start_with_the_p8a_frozen_text():
    assert starts_with_frozen(LIVE.read_bytes(), FROZEN_P8A.read_bytes())


def test_p8a_frozen_text_starts_with_the_p7_frozen_text():
    assert starts_with_frozen(FROZEN_P8A.read_bytes(), FROZEN_P7.read_bytes())


def test_p8a_frozen_text_ends_with_the_records_dec_59_to_dec_64_once_each():
    numbers = record_numbers(FROZEN_P8A.read_text(encoding="utf-8"))
    assert numbers[-6:] == [59, 60, 61, 62, 63, 64]
    assert all(numbers.count(n) == 1 for n in range(59, 65))


def test_p8a_frozen_text_ends_with_a_newline():
    assert FROZEN_P8A.read_bytes().endswith(b"\n")


def test_dec_64_records_the_user_decisions_and_the_frozen_thresholds():
    rec = record(FROZEN_P8A.read_text(encoding="utf-8"), 64)
    for s in ("Lock P8a as is (Recommended)", "Per fold primary, pooled secondary (Recommended)", "Z_STAR 2560", "REFF_STAR 5", "LOUD_STAR 0.001953125",
              "DELTA_STAR 0.02", "TAU_STAR 0.7", "PARTIAL", "pooled over four fold models", "MIN_CLASS_FLIGHTS"):
        assert s in rec, s


def test_dec_64_names_the_scripts_that_must_not_run_again():
    rec = record(FROZEN_P8A.read_text(encoding="utf-8"), 64)
    for s in ("scripts/run_p8a.sh", "scripts/run_p8d.sh", "audit.p8_manifest without --check", "scripts/calibrate.py without --check"):
        assert s in rec, s


def test_dec_64_says_which_earlier_test_changed():
    rec = record(FROZEN_P8A.read_text(encoding="utf-8"), 64)
    assert "tests/test_p8d_dec63.py" in rec and "only change of an earlier test or code file" in rec


@pytest.mark.skipif(not LOCK.is_file(), reason="locks/P8a.sha256 is written by the lock commit; this test is part of the commit before it")
def test_lock_file_lists_the_plan_files_and_no_weight_file():
    paths = locked_paths(LOCK.read_text(encoding="utf-8"))
    for p in ("audit/oof.py", "audit/matched_pairs.py", "audit/excess_overlap.py", "audit/preconditions.py", "audit/attribution.py", "audit/status.py",
              "scripts/calibrate.py", "configs/audit_thresholds.yaml", "docs/results/P8a_weights.sha256", "docs/results/R8_1.md", "docs/results/R8_1.json",
              "docs/results/P8B_controls.json", "docs/decisions_P8a_frozen.md", "docs/results/P8a_run_binaries.sha256", "docs/results/P8a_inputs.sha256"):
        assert p in paths, p
    assert not [p for p in paths if p.endswith((".pt", ".npz"))]
    assert len(paths) == len(set(paths))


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


def test_self_record_cuts_at_the_next_record():
    text = "## DEC-1\nalpha\n\n## DEC-2\nbeta\n"
    assert record(text, 1) == "## DEC-1\nalpha\n\n" and record(text, 2) == "## DEC-2\nbeta\n"


def test_self_locked_paths_reads_sha256sum_lines():
    h = "a" * 64
    assert locked_paths(f"{h}  a/b.txt\n# c\n{h} *c.txt\n") == ["a/b.txt", "c.txt"]
