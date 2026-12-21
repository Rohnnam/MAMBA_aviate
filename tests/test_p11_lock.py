"""Frozen copy of the decision records at lock-P11 (DEC-93), and the lock list of P11 ("all paths", DEC-93 (a)).

docs/decisions.md must start with the bytes of docs/decisions_P11_frozen.md (DEC-01 to DEC-93). That file must start with the bytes of docs/decisions_P10_frozen.md (DEC-01 to DEC-87).
New records go at the end of docs/decisions.md (from DEC-94). An old record changes only by the unlock procedure (PLAN 5.3).
When locks/P11.sha256 exists it must hold sorted, unique paths, none of the four that are left out by design, and the key files; locks/P11.md must list the same paths.
"""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "docs" / "decisions.md"
FROZEN_P10 = ROOT / "docs" / "decisions_P10_frozen.md"
FROZEN_P11 = ROOT / "docs" / "decisions_P11_frozen.md"
LOCK = ROOT / "locks" / "P11.sha256"
LOCK_MD = ROOT / "locks" / "P11.md"
LEFT_OUT = {"STATUS.md", "docs/decisions.md", "locks/P11.md", "locks/P11.sha256"}
KEY_FILES = {"README.md", "LICENSE", "docs/results.md", "docs/results/P11_claims.json", "scripts/claims.py", "scripts/trace_results.py", "scripts/make_results.py", "weights/MANIFEST.json", "serve/api.py",
             "docker/compose.yaml", "grounding/report.py", "scripts/e2e.py", "locks/P10.sha256", "locks/P10.md", "docs/decisions_P11_frozen.md", "tests/test_p11_lock.py", "docs/decisions_P10_frozen.md"}
needs_lock = pytest.mark.skipif(not LOCK.exists(), reason="locks/P11.sha256 exists only after the first commit of the lock (by design)")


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


def dec93() -> str:
    return record(FROZEN_P11.read_text(encoding="utf-8"), 93)


def test_live_decisions_start_with_the_p11_frozen_text():
    assert starts_with_frozen(LIVE.read_bytes(), FROZEN_P11.read_bytes())


def test_p11_frozen_text_starts_with_the_p10_frozen_text():
    assert starts_with_frozen(FROZEN_P11.read_bytes(), FROZEN_P10.read_bytes())


def test_p11_frozen_text_ends_with_the_records_dec_88_to_dec_93_once_each():
    numbers = record_numbers(FROZEN_P11.read_text(encoding="utf-8"))
    assert numbers[-6:] == list(range(88, 94))
    assert all(numbers.count(n) == 1 for n in range(88, 94))


def test_p11_frozen_text_ends_with_a_newline():
    assert FROZEN_P11.read_bytes().endswith(b"\n")


def test_dec_93_records_the_lock_all_paths_the_time_box_and_what_is_not_claimed():
    rec = dec93()
    for s in ("lock-P11", "v1.0", "all paths", "STATUS.md", "docs/decisions.md", "docs/decisions_P11_frozen.md", "tests/test_p11_lock.py", "locks/P11.sha256",
              "the box is 5 days", "above 7", "opened once", "one seed each", "no spread", "Claim 1 SUPPORTED, Claim 2 NOT SUPPORTED, Claim 3 PARTIAL, Claim 4 SUPPORTED",
              "G10.5 is skipped", "are not rebuilt at v1.0", "were not compared with the repository", "The GPU image is not published", "no sign-in, no TLS",
              "the user may overrule", "Papers that were not found are not proof"):
        assert s in rec, s


def test_dec_93_names_the_tags_the_push_and_the_commands_that_must_not_run_again():
    rec = dec93()
    for s in ("annotated tag v1.0", "does not push", "p10h-frontend stays local", "P11.7 and P11.8 as TODO", "bash scripts/run_p11.sh real", "python scripts/p11_holdout.py", "FB11.1",
              "python scripts/make_results.py` without `--check`", "sha256sum -c locks/P11.sha256", "python scripts/claims.py --check README.md", "unlock (PLAN 5.3)"):
        assert s in rec, s


def test_dec_93_says_that_nothing_is_run_and_no_holdout_file_is_read():
    rec = dec93()
    for s in ("trains nothing, builds no image, starts no container, pushes nothing", "reads no HOLDOUT flight file (R14)", "no dependency is added (R10)",
              "after the whole test suite has passed in one process", "No earlier test is changed"):
        assert s in rec, s


@needs_lock
def test_the_lock_list_is_sorted_unique_leaves_out_the_four_and_holds_the_key_files():
    paths = locked_paths(LOCK.read_text(encoding="utf-8"))
    assert paths == sorted(paths) and len(paths) == len(set(paths))
    assert not (set(paths) & LEFT_OUT)
    assert KEY_FILES <= set(paths)
    assert any(p.startswith("serve/") for p in paths) and any(p.startswith("docker/") for p in paths) and any(p.startswith("tests/") for p in paths)


@needs_lock
def test_the_lock_record_lists_the_same_paths():
    sha = locked_paths(LOCK.read_text(encoding="utf-8"))
    text = LOCK_MD.read_text(encoding="utf-8")
    sec = text.split("## Locked paths\n", 1)[1].split("\n## ", 1)[0]
    md = [ln[2:].strip() for ln in sec.splitlines() if ln.startswith("- ")]
    assert md == sha


@needs_lock
def test_the_lock_record_says_the_tags_the_gates_and_the_record_check():
    text = LOCK_MD.read_text(encoding="utf-8")
    for s in ("Tag: lock-P11", "v1.0", "| G11.1 | PASS", "| G11.2 | PASS", "R11.1", "DEC-88, DEC-89, DEC-90, DEC-91, DEC-92, DEC-93", "all paths"):
        assert s in text, s


@needs_lock
def test_status_keeps_the_p11_and_p10_rows_once_each_after_the_lock():
    text = (ROOT / "STATUS.md").read_text(encoding="utf-8")
    assert "Current phase: P11" in text and "## Lock of P11" in text
    for key in [f"P11.{i}" for i in range(1, 9)] + ["G11.1", "G11.2", "R11.1"] + [f"P10.{i}" for i in range(1, 12)] + ["G10.1", "G10.2", "G10.3", "G10.4", "G10.5", "R10.1"]:
        assert text.count(f"\n| {key} |") == 1, key
    assert "| G10.5 | GATE | skipped |" in text


# ---- self-tests: the checks must see a change ----


def test_self_a_changed_byte_in_the_frozen_text_is_seen():
    frozen = FROZEN_P11.read_bytes()
    changed = bytearray(frozen)
    changed[len(changed) // 2] ^= 1
    assert starts_with_frozen(frozen + b"x", frozen)
    assert not starts_with_frozen(bytes(changed) + b"x", frozen)


def test_self_an_empty_frozen_text_does_not_pass():
    assert not starts_with_frozen(b"abc", b"")


def test_self_a_record_number_found_twice_is_seen():
    assert record_numbers("## DEC-1\nx\n## DEC-1\ny\n") == [1, 1]


def test_self_a_left_out_path_in_a_lock_list_is_seen():
    text = "a" * 64 + "  STATUS.md\n"
    assert set(locked_paths(text)) & LEFT_OUT
