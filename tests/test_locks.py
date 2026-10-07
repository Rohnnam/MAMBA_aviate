"""Lock checksum test (PLAN P0.12 and PLAN 5.1 step 4).

Each locks/*.sha256 file lists one path per line: "<sha256 hex>  <path>" (sha256sum format).
Paths are relative to the repository root. The test fails when a listed path is missing
or has a different checksum. The self-tests show that the check detects a change.
"""

import hashlib
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LOCKFILES = sorted((ROOT / "locks").glob("*.sha256"))
_LINE = re.compile(r"^([0-9a-fA-F]{64})[ \t]+\*?(.+)$")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_lockfile(lockfile, root):
    """Return a list of error strings. An empty list means the lock file passes."""
    errors = []
    entries = 0
    for number, raw in enumerate(Path(lockfile).read_text().splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE.match(line)
        if not match:
            errors.append(f"{Path(lockfile).name}:{number}: cannot parse line")
            continue
        entries += 1
        digest, rel = match.group(1).lower(), match.group(2).strip()
        path = Path(rel)
        if path.is_absolute() or ".." in path.parts:
            errors.append(f"{Path(lockfile).name}:{number}: path is outside the repository: {rel}")
            continue
        target = Path(root) / path
        if not target.is_file():
            errors.append(f"{Path(lockfile).name}:{number}: missing: {rel}")
        elif sha256_file(target) != digest:
            errors.append(f"{Path(lockfile).name}:{number}: checksum differs: {rel}")
    if entries == 0:
        errors.append(f"{Path(lockfile).name}: the lock file lists no paths")
    return errors


@pytest.mark.parametrize("lockfile", LOCKFILES, ids=lambda p: p.name)
def test_locked_paths_are_unchanged(lockfile):
    assert check_lockfile(lockfile, ROOT) == []


# ---- self-tests: the check must detect a change ----


def _write_lock(tmp_path, entries, extra_lines=()):
    lines = list(extra_lines) + [f"{digest}  {rel}" for digest, rel in entries]
    lockfile = tmp_path / "locks" / "T.sha256"
    lockfile.parent.mkdir(exist_ok=True)
    lockfile.write_text("\n".join(lines) + "\n")
    return lockfile


def _make_file(tmp_path, rel, content):
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def test_self_unchanged_file_passes(tmp_path):
    digest = _make_file(tmp_path, "a/x.txt", b"one")
    lockfile = _write_lock(tmp_path, [(digest, "a/x.txt")], extra_lines=["# comment", ""])
    assert check_lockfile(lockfile, tmp_path) == []


def test_self_changed_file_fails(tmp_path):
    digest = _make_file(tmp_path, "a/x.txt", b"one")
    lockfile = _write_lock(tmp_path, [(digest, "a/x.txt")])
    (tmp_path / "a" / "x.txt").write_bytes(b"two")
    errors = check_lockfile(lockfile, tmp_path)
    assert len(errors) == 1 and "checksum differs" in errors[0]


def test_self_missing_file_fails(tmp_path):
    digest = _make_file(tmp_path, "a/x.txt", b"one")
    lockfile = _write_lock(tmp_path, [(digest, "a/x.txt")])
    (tmp_path / "a" / "x.txt").unlink()
    errors = check_lockfile(lockfile, tmp_path)
    assert len(errors) == 1 and "missing" in errors[0]


def test_self_bad_line_fails(tmp_path):
    lockfile = _write_lock(tmp_path, [], extra_lines=["not a checksum line"])
    assert any("cannot parse" in e for e in check_lockfile(lockfile, tmp_path))


def test_self_empty_lock_file_fails(tmp_path):
    lockfile = _write_lock(tmp_path, [], extra_lines=["# nothing here"])
    assert any("lists no paths" in e for e in check_lockfile(lockfile, tmp_path))


def test_self_path_outside_repository_fails(tmp_path):
    digest = hashlib.sha256(b"x").hexdigest()
    lockfile = _write_lock(tmp_path, [(digest, "../x.txt"), (digest, "/etc/hostname")])
    errors = check_lockfile(lockfile, tmp_path)
    assert len(errors) == 2 and all("outside the repository" in e for e in errors)


def test_self_binary_marker_is_accepted(tmp_path):
    digest = _make_file(tmp_path, "x.bin", b"\x00\x01")
    lockfile = tmp_path / "locks" / "T.sha256"
    lockfile.parent.mkdir()
    lockfile.write_text(f"{digest} *x.bin\n")
    assert check_lockfile(lockfile, tmp_path) == []
