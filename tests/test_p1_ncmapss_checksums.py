"""Tests of scripts/ncmapss_checksums.py (PLAN P1.4 and G1.1) on a small fake release zip.

The real release is 15.8 GB. The fake zip has the same layout: a folder `data_set/` with files, and a directory entry.
Each test that expects a failure changes one thing and shows that the check notices.
"""

import hashlib
import importlib.util
import re
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("ncmapss_checksums", ROOT / "scripts" / "ncmapss_checksums.py")
nc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nc)

FILES = {
    "data_set/N-CMAPSS_DS02-006.h5": bytes(range(256)) * 400,
    "data_set/N-CMAPSS_DS01-005.h5": bytes(reversed(range(256))) * 300,
    "data_set/Run_to_Failure.pdf": b"%PDF-1.4 fake " * 50,
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


@pytest.fixture
def release(tmp_path):
    z = tmp_path / "data_set.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(zipfile.ZipInfo("data_set/"), b"")
        for n, b in FILES.items():
            zf.writestr(n, b)
    return z


@pytest.fixture
def listed(release, tmp_path):
    out = tmp_path / "ncmapss.sha256"
    assert nc.main(["write", "--zip", str(release), "--out", str(out)]) == 0
    return out


# ------------------------------------------------------------------ write


def test_write_lists_every_file_sorted_in_sha256sum_format(listed):
    lines = listed.read_text().splitlines()
    assert [ln.split("  ./")[1] for ln in lines] == sorted(FILES)
    for ln in lines:
        m = re.match(r"^([0-9a-f]{64})  \./(.+)$", ln)
        assert m, ln
        assert m.group(1) == sha(FILES[m.group(2)])


def test_write_skips_the_directory_entry(listed):
    names = [ln.split("  ./")[1] for ln in listed.read_text().splitlines()]
    assert "data_set/" not in names
    assert len(names) == len(FILES)


def test_write_leaves_no_temp_file(listed):
    assert not Path(str(listed) + ".tmp").exists()


def test_write_stops_on_a_damaged_entry(tmp_path):
    z = tmp_path / "bad.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("data_set/a.h5", b"A" * 5000)
    raw = bytearray(z.read_bytes())
    pos = raw.index(b"A" * 5000) + 100
    raw[pos] ^= 0xFF  # flip one byte inside the stored data; the CRC-32 no longer fits
    z.write_bytes(bytes(raw))
    out = tmp_path / "x.sha256"
    assert nc.main(["write", "--zip", str(z), "--out", str(out)]) == 1
    assert not out.exists()


def test_write_stops_on_an_empty_zip(tmp_path):
    z = tmp_path / "empty.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr(zipfile.ZipInfo("data_set/"), b"")
    assert nc.main(["write", "--zip", str(z), "--out", str(tmp_path / "o")]) == 1


# ------------------------------------------------------------------ verify (G1.1)


def test_verify_passes_on_an_unchanged_zip(release, listed):
    assert nc.main(["verify", "--zip", str(release), "--list", str(listed)]) == 0


def test_verify_notices_a_changed_digest_in_the_list(release, listed, capsys):
    lines = listed.read_text().splitlines()
    lines[1] = ("0" * 64) + lines[1][64:]
    listed.write_text("\n".join(lines) + "\n")
    assert nc.main(["verify", "--zip", str(release), "--list", str(listed)]) == 1
    assert "differs from the list" in capsys.readouterr().err


def test_verify_notices_a_file_missing_from_the_list(release, listed, capsys):
    lines = listed.read_text().splitlines()[:-1]
    listed.write_text("\n".join(lines) + "\n")
    assert nc.main(["verify", "--zip", str(release), "--list", str(listed)]) == 1
    assert "in the zip but not in the list" in capsys.readouterr().err


def test_verify_notices_a_file_missing_from_the_zip(release, listed, capsys):
    with listed.open("a") as f:
        f.write(("a" * 64) + "  ./data_set/N-CMAPSS_DS09.h5\n")
    assert nc.main(["verify", "--zip", str(release), "--list", str(listed)]) == 1
    assert "in the list but not in the zip" in capsys.readouterr().err


def test_verify_with_dir_checks_the_unpacked_files(release, listed, tmp_path, capsys):
    d = tmp_path / "unpacked"
    assert nc.main(["extract", "--zip", str(release), "--list", str(listed), "--dir", str(d), "data_set/Run_to_Failure.pdf"]) == 0
    assert nc.main(["verify", "--zip", str(release), "--list", str(listed), "--dir", str(d)]) == 0
    assert "unpacked files checked: 1 of 3" in capsys.readouterr().out
    (d / "data_set" / "Run_to_Failure.pdf").write_bytes(b"changed")
    assert nc.main(["verify", "--zip", str(release), "--list", str(listed), "--dir", str(d)]) == 1
    assert "unpacked file differs from the list" in capsys.readouterr().err


# ------------------------------------------------------------------ the list parser


@pytest.mark.parametrize("text", ["", "not a line\n", ("g" * 64) + "  ./x\n", ("a" * 64) + " ./x\n", ("a" * 64) + "  x\n"])
def test_list_parser_rejects_bad_files(tmp_path, text):
    p = tmp_path / "l"
    p.write_text(text)
    with pytest.raises(nc.Stop):
        nc.read_list(p)


def test_list_parser_rejects_a_name_listed_twice(tmp_path):
    p = tmp_path / "l"
    p.write_text(("a" * 64) + "  ./x\n" + ("b" * 64) + "  ./x\n")
    with pytest.raises(nc.Stop):
        nc.read_list(p)


# ------------------------------------------------------------------ extract


def test_extract_writes_only_the_named_file_with_the_right_bytes(release, listed, tmp_path):
    d = tmp_path / "out"
    name = "data_set/N-CMAPSS_DS02-006.h5"
    assert nc.main(["extract", "--zip", str(release), "--list", str(listed), "--dir", str(d), name]) == 0
    assert (d / name).read_bytes() == FILES[name]
    assert sorted(p.name for p in (d / "data_set").iterdir()) == ["N-CMAPSS_DS02-006.h5"]


def test_extract_twice_is_allowed_when_the_file_is_right(release, listed, tmp_path, capsys):
    d = tmp_path / "out"
    args = ["extract", "--zip", str(release), "--list", str(listed), "--dir", str(d), "data_set/Run_to_Failure.pdf"]
    assert nc.main(args) == 0
    assert nc.main(args) == 0
    assert "checksum agrees" in capsys.readouterr().out


def test_extract_never_overwrites_a_different_file(release, listed, tmp_path):
    d = tmp_path / "out"
    name = "data_set/Run_to_Failure.pdf"
    (d / "data_set").mkdir(parents=True)
    (d / name).write_bytes(b"mine")
    assert nc.main(["extract", "--zip", str(release), "--list", str(listed), "--dir", str(d), name]) == 1
    assert (d / name).read_bytes() == b"mine"


def test_extract_with_a_wrong_digest_leaves_a_part_file_and_no_final_file(release, listed, tmp_path, capsys):
    lines = listed.read_text().splitlines()
    lines = [("0" * 64) + ln[64:] if ln.endswith("DS02-006.h5") else ln for ln in lines]
    listed.write_text("\n".join(lines) + "\n")
    d = tmp_path / "out"
    name = "data_set/N-CMAPSS_DS02-006.h5"
    assert nc.main(["extract", "--zip", str(release), "--list", str(listed), "--dir", str(d), name]) == 1
    assert not (d / name).exists()
    assert (d / (name + ".part")).exists()
    assert "differs from the list" in capsys.readouterr().err


def test_extract_stops_on_a_name_that_is_not_listed(release, listed, tmp_path):
    assert nc.main(["extract", "--zip", str(release), "--list", str(listed), "--dir", str(tmp_path / "o"), "data_set/nope.h5"]) == 1


def test_extract_stops_on_a_file_that_is_in_the_zip_but_not_in_the_list(release, listed, tmp_path, capsys):
    name = "data_set/Run_to_Failure.pdf"
    listed.write_text("".join(ln + "\n" for ln in listed.read_text().splitlines() if not ln.endswith(name)))
    d = tmp_path / "o"
    assert nc.main(["extract", "--zip", str(release), "--list", str(listed), "--dir", str(d), name]) == 1
    assert "not in the list" in capsys.readouterr().err
    assert not (d / name).exists() and not (d / (name + ".part")).exists()


def test_extract_stops_when_the_disk_is_too_small(release, listed, tmp_path, monkeypatch, capsys):
    class Usage:
        free = 1000

    monkeypatch.setattr(nc.shutil, "disk_usage", lambda _p: Usage)
    d = tmp_path / "out"
    assert nc.main(["extract", "--zip", str(release), "--list", str(listed), "--dir", str(d), "data_set/Run_to_Failure.pdf"]) == 1
    assert "Nothing was written" in capsys.readouterr().err
    assert not (d / "data_set").exists()
