"""Frozen copy of the decision records at lock-P10 (DEC-87), and the lock list of P10.

docs/decisions.md must start with the bytes of docs/decisions_P10_frozen.md (DEC-01 to DEC-87). That file must start with the bytes of docs/decisions_P9_frozen.md (DEC-01 to DEC-73).
New records go at the end of docs/decisions.md (from DEC-88). An old record changes only by the unlock procedure (PLAN 5.3).
When locks/P10.sha256 exists it must list the PLAN's files of the P10 lock (serve/, docker/, grounding/report.py, scripts/e2e.py, weights/MANIFEST.json) and no binary file.
The two end-to-end records that the lock relies on must be the files of the runs. The self-tests show that the check sees a changed record.
"""
import hashlib
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "docs" / "decisions.md"
FROZEN_P9 = ROOT / "docs" / "decisions_P9_frozen.md"
FROZEN_P10 = ROOT / "docs" / "decisions_P10_frozen.md"
LOCK = ROOT / "locks" / "P10.sha256"
LOCK_MD = ROOT / "locks" / "P10.md"
E2E1 = ROOT / "docs" / "results" / "P10E_e2e_cpu.json"
E2E2 = ROOT / "docs" / "results" / "P10I_e2e_cpu.json"
E2E1_SHA = "ff93b7a7cf0b236dea4319694ef9f84eb0a7deb1638b3cd83ef50dbac6aea4d6"
E2E2_SHA = "a121586bdad42f7ae3ff362877caffc10e55692afced9841bca831233ffbc19a"
BINARY = {".pt", ".pth", ".npz", ".npy", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".woff", ".woff2", ".ttf", ".otf", ".pyc", ".db", ".sqlite", ".zip", ".gz"}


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


def _is_real_run() -> bool:
    """True where the records are those of the real runs (the stand-in repository of the rehearsal has made-up ones)."""
    try:
        return json.loads(E2E2.read_text(encoding="utf-8"))["git"]["commit"].startswith("f0f39b3")
    except Exception:
        return False


REAL = _is_real_run()
needs_real = pytest.mark.skipif(not REAL, reason="the records of the real runs are not here")
needs_lock = pytest.mark.skipif(not LOCK.exists(), reason="locks/P10.sha256 exists only after the first commit of the lock (by design)")


def dec87() -> str:
    return record(FROZEN_P10.read_text(encoding="utf-8"), 87)


def test_live_decisions_start_with_the_p10_frozen_text():
    assert starts_with_frozen(LIVE.read_bytes(), FROZEN_P10.read_bytes())


def test_p10_frozen_text_starts_with_the_p9_frozen_text():
    assert starts_with_frozen(FROZEN_P10.read_bytes(), FROZEN_P9.read_bytes())


def test_p10_frozen_text_ends_with_the_records_dec_74_to_dec_87_once_each():
    numbers = record_numbers(FROZEN_P10.read_text(encoding="utf-8"))
    assert numbers[-14:] == list(range(74, 88))
    assert all(numbers.count(n) == 1 for n in range(74, 88))


def test_p10_frozen_text_ends_with_a_newline():
    assert FROZEN_P10.read_bytes().endswith(b"\n")


def test_dec_87_records_the_lock_the_time_box_the_merge_and_what_is_not_claimed():
    rec = dec87()
    for s in ("lock-P10", "serve/", "docker/", "grounding/report.py", "scripts/e2e.py", "weights/MANIFEST.json", "docs/decisions_P10_frozen.md", "tests/test_p10_lock.py",
              "The user named no number of days, and this record sets none", "\"extend time box\"", "\"merge p10h frontend\"", "the user's decision",
              "G10.5 is \"skipped\"", "it is not a PASS", "says nothing about how good the model is", "No browser took part in any automated check",
              "no sign-in and no TLS", "the Streamlit app stays in the repository as the engineering view", "27 of 27", "31 of 31",
              "the user may overrule", "STATUS.md for P11 keeps the task and check rows of P10 in their own section", "eight tests of P10"):
        assert s in rec, s


def test_dec_87_names_the_commands_that_must_not_run_again():
    rec = dec87()
    for s in ("(e) Do not run after the lock", "python scripts/e2e.py run", "bash scripts/run_p10.sh", "python -m train.train_p10", "python scripts/p10_weights.py --write",
              "python scripts/p10_epochs.py --write", "python scripts/p10_weights.py --check", "sha256sum -c locks/P10.sha256", "unlock (PLAN 5.3)"):
        assert s in rec, s


def test_dec_87_says_that_nothing_is_run_and_no_holdout_file_is_opened():
    rec = dec87()
    for s in ("builds no image, starts no container", "No HOLDOUT file is opened (R14)", "no dependency is added (R10)", "after the whole test suite has passed in one process"):
        assert s in rec, s


@needs_real
def test_the_two_end_to_end_records_are_the_files_of_the_runs():
    assert hashlib.sha256(E2E1.read_bytes()).hexdigest() == E2E1_SHA
    assert hashlib.sha256(E2E2.read_bytes()).hexdigest() == E2E2_SHA


@needs_lock
def test_the_lock_list_holds_the_plan_paths_and_no_binary_file():
    paths = locked_paths(LOCK.read_text(encoding="utf-8"))
    assert paths == sorted(paths) and len(paths) == len(set(paths))
    assert "grounding/report.py" in paths and "scripts/e2e.py" in paths and "weights/MANIFEST.json" in paths
    assert "docs/decisions_P10_frozen.md" in paths and "tests/test_p10_lock.py" in paths
    assert any(p.startswith("serve/") for p in paths) and any(p.startswith("docker/") for p in paths)
    assert "serve/api.py" in paths and "docker/compose.yaml" in paths
    others = [p for p in paths if not p.startswith(("serve/", "docker/")) and p not in ("grounding/report.py", "scripts/e2e.py", "weights/MANIFEST.json", "docs/decisions_P10_frozen.md", "tests/test_p10_lock.py")]
    assert others == []
    assert [p for p in paths if Path(p).suffix.lower() in BINARY] == []


@needs_lock
def test_status_keeps_the_p10_rows_once_each_after_the_lock():
    text = (ROOT / "STATUS.md").read_text(encoding="utf-8")
    assert "Current phase: P11" in text and "Phase start date: not started" not in text
    for key in [f"P10.{i}" for i in range(1, 12)] + ["G10.1", "G10.2", "G10.3", "G10.4", "G10.5", "R10.1"]:
        assert text.count(f"\n| {key} |") == 1, key
    assert "| G10.5 | GATE | skipped |" in text
    assert text.index("## P10 task and check rows") < text.index("## Earlier phases")


@needs_lock
def test_the_lock_record_says_the_tag_the_gates_and_the_skipped_check():
    text = LOCK_MD.read_text(encoding="utf-8")
    for s in ("Tag: lock-P10", "| G10.1 | PASS", "| G10.4 | PASS", "| G10.5 | skipped", "R10.1", "DEC-87", "extended the time box", "named no number of days"):
        assert s in text, s


# ---- self-tests: the checks must see a change ----


def test_self_a_changed_byte_in_the_frozen_text_is_seen():
    frozen = FROZEN_P10.read_bytes()
    changed = bytearray(frozen)
    changed[len(changed) // 2] ^= 1
    assert starts_with_frozen(frozen + b"x", frozen)
    assert not starts_with_frozen(bytes(changed) + b"x", frozen)


def test_self_an_empty_frozen_text_does_not_pass():
    assert not starts_with_frozen(b"abc", b"")


def test_self_a_record_number_found_twice_is_seen():
    assert record_numbers("## DEC-1\nx\n## DEC-1\ny\n") == [1, 1]
