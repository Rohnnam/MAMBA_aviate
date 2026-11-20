"""Frozen copy of the decision records at lock-P8b (DEC-67).

docs/decisions.md must start with the bytes of docs/decisions_P8b_frozen.md (DEC-01 to DEC-67). That file must start with the bytes of
docs/decisions_P8a_frozen.md (DEC-01 to DEC-64). New records go at the end of docs/decisions.md (from DEC-68). An old record changes only by the unlock procedure (PLAN 5.3).
When locks/P8b.sha256 exists it must list the PLAN's files of the P8b lock and no binary file. The numbers that DEC-67 quotes from AU1.md must be in AU1.md.
The self-tests show that the check sees a changed record.
"""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "docs" / "decisions.md"
FROZEN_P8A = ROOT / "docs" / "decisions_P8a_frozen.md"
FROZEN_P8B = ROOT / "docs" / "decisions_P8b_frozen.md"
LOCK = ROOT / "locks" / "P8b.sha256"
AU1 = ROOT / "docs" / "results" / "AU1.md"
CONTROLS = ROOT / "docs" / "results" / "P8B_controls.json"
AU1_ALL_ROW = "| all | 9156 | 8726 | 3 | 427 |"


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


def test_live_decisions_start_with_the_p8b_frozen_text():
    assert starts_with_frozen(LIVE.read_bytes(), FROZEN_P8B.read_bytes())


def test_p8b_frozen_text_starts_with_the_p8a_frozen_text():
    assert starts_with_frozen(FROZEN_P8B.read_bytes(), FROZEN_P8A.read_bytes())


def test_p8b_frozen_text_ends_with_the_records_dec_65_to_dec_67_once_each():
    numbers = record_numbers(FROZEN_P8B.read_text(encoding="utf-8"))
    assert numbers[-3:] == [65, 66, 67]
    assert all(numbers.count(n) == 1 for n in range(65, 68))


def test_p8b_frozen_text_ends_with_a_newline():
    assert FROZEN_P8B.read_bytes().endswith(b"\n")


def test_dec_67_records_the_lock_the_reading_and_the_correction():
    rec = record(FROZEN_P8B.read_text(encoding="utf-8"), 67)
    for s in ("lock-P8b", "Written 2026-11-20, after the clean numbers exist", "audit/run_clean.py, docs/results/AU1.md", "17 had at least MIN_CLASS_FLIGHTS 50 before-flights",
              "The record has no balanced accuracy for the control runs.", "balanced_accuracy", "AU1.md is the output of the run (R7)", "No earlier test or code file changes at this lock",
              "docs/results/P8b_caches.sha256", "docs/decisions_P8b_frozen.md", "tests/test_p8b_lock.py", "The user was told and may overrule"):
        assert s in rec, s


def test_dec_67_names_the_scripts_that_must_not_run_again():
    rec = record(FROZEN_P8B.read_text(encoding="utf-8"), 67)
    for s in ("bash scripts/run_p8e.sh", "python -m audit.run_clean without --check-inputs", "python -m audit.p8e_checks", "the list of DEC-64 (h)", "--check-lock, --check-inputs and --estimate"):
        assert s in rec, s


def test_dec_67_keeps_the_thresholds_frozen():
    rec = record(FROZEN_P8B.read_text(encoding="utf-8"), 67)
    for s in ("Z_STAR 2560", "REFF_STAR 5", "LOUD_STAR 0.001953125", "DELTA_STAR 0.02", "TAU_STAR 0.7", "Nothing is recalibrated"):
        assert s in rec, s


@pytest.mark.skipif(not (AU1.is_file() and AU1_ALL_ROW in AU1.read_text(encoding="utf-8")), reason="docs/results/AU1.md of the real clean audit is not here")
def test_the_numbers_that_dec_67_quotes_from_au1_are_in_au1():
    rec = record(FROZEN_P8B.read_text(encoding="utf-8"), 67)
    au1 = AU1.read_text(encoding="utf-8")
    for tok in ("70.15", "192.63", "15.48", "21.74", "0.1336", "0.1909", "-0.0261", "-0.0010", "0.804", "0.848", "+0.0483", "+0.0369", "104.04", "20.87", "0.832", "0.802",
                "0.8276", "0.8290", "0.5581", "0.7384", "0.7627", "8726", "427", "0.0132"):
        assert tok in rec, tok
        assert tok in au1, tok


@pytest.mark.skipif(not (AU1.is_file() and AU1_ALL_ROW in AU1.read_text(encoding="utf-8") and CONTROLS.is_file()), reason="the real records are not here")
def test_the_balanced_accuracies_of_the_control_runs_in_dec_67_are_those_of_the_record():
    rec = record(FROZEN_P8B.read_text(encoding="utf-8"), 67)
    runs = json.loads(CONTROLS.read_text(encoding="utf-8"))["runs"]
    got = {(r["variant"], r["fold"]): round(r["balanced_accuracy"], 4) for r in runs}
    for key, val in (("oponly", 0), ("oponly", 1), ("mononly", 0), ("mononly", 1)):
        assert f"{got[(key, val)]:.4f}" in rec, (key, val, got[(key, val)])


@pytest.mark.skipif(not LOCK.is_file(), reason="locks/P8b.sha256 is written by the lock commit; this test is part of the commit before it")
def test_lock_file_lists_the_plan_files_and_no_binary_file():
    paths = locked_paths(LOCK.read_text(encoding="utf-8"))
    for p in ("audit/run_clean.py", "docs/results/AU1.md", "audit/p8e_core.py", "audit/p8e_au1.py", "audit/p8e_checks.py", "scripts/run_p8e.sh", "docs/results/P8_clean.json",
              "docs/results/P8_flight_status.csv", "docs/results/P8E_checks.json", "docs/decisions_P8b_frozen.md", "docs/results/P8b_caches.sha256", "tests/test_p8b_lock.py"):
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
