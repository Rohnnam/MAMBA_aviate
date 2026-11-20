"""P9.6, first part: grounding/ntsb.py export and inspect, with stand-in mdb-tables and mdb-export commands.
The real mdbtools and the real NTSB file are NOT used here: the sandbox cannot reach the NTSB site and the real file is not in the repository."""
import json
import os
import stat
import zipfile
from pathlib import Path

import pytest

from grounding import ntsb

TABLES = {
    "events": "ev_id,ev_date,ev_state\n20010101X00001,2001-01-01,TX\n20010102X00002,2001-01-02,\"N,Y\"\n",
    "Aircraft Info": "ev_id,acft_make,acft_model\n20010101X00001,Cessna,172S\n20010102X00002,Piper,PA-28\n20010103X00003,Cessna,\"172 \nR\"\n",
    "findings": "ev_id,finding_code,finding_description\n20010101X00001,1,a\n20010101X00001,1,b\n20010102X00002,2,c\n",
}


def make_stubs(tmp_path, tables=TABLES, fail=()):
    fake = tmp_path / "fake"
    fake.mkdir(parents=True)
    (fake / "tables.txt").write_text("\n".join(tables) + "\n", encoding="utf-8")
    for name, body in tables.items():
        (fake / f"{name}.csv").write_text(body, encoding="utf-8")
    for name in fail:
        (fake / f"{name}.fail").write_text("x")
    bin_ = tmp_path / "bin"
    bin_.mkdir(parents=True)
    (bin_ / "mdb-tables").write_text('#!/usr/bin/env bash\n[ "$1" = "-1" ] || exit 2\n[ -f "$2" ] || exit 3\ncat "$FAKE_DIR/tables.txt"\n')
    (bin_ / "mdb-export").write_text('#!/usr/bin/env bash\n[ -f "$1" ] || exit 3\nif [ -f "$FAKE_DIR/$2.fail" ]; then echo "boom" >&2; exit 1; fi\ncat "$FAKE_DIR/$2.csv"\n')
    for p in bin_.iterdir():
        p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return fake, bin_


@pytest.fixture
def env(tmp_path, monkeypatch):
    fake, bin_ = make_stubs(tmp_path)
    monkeypatch.setenv("FAKE_DIR", str(fake))
    monkeypatch.setenv("PATH", f"{bin_}{os.pathsep}{os.environ['PATH']}")
    z = tmp_path / "avall.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("some/dir/avall.mdb", b"not a real access file")
    return tmp_path, z


def test_export_and_inspect(env, capsys):
    tmp, z = env
    out = tmp / "out"
    man = ntsb.export(z, out, "2026-11-21")
    assert [t["name"] for t in man["tables"]] == ["events", "Aircraft Info", "findings"]
    t = {x["name"]: x for x in man["tables"]}
    assert t["events"]["rows"] == 2 and t["events"]["columns"] == ["ev_id", "ev_date", "ev_state"]
    assert t["Aircraft Info"]["rows"] == 3          # a quoted newline is one row
    assert (out / "tables" / "Aircraft_Info.csv").is_file() and (out / "avall.mdb").is_file()
    m = json.loads((out / "export_manifest.json").read_text())
    assert m["schema"] == "ntsb_export/1" and m["downloaded"] == "2026-11-21"
    assert m["source"]["file"] == "avall.zip" and m["source"]["zip_member"] == "some/dir/avall.mdb" and len(m["source"]["sha256"]) == 64
    assert m["tables"][0]["csv_sha256"] == ntsb.sha256_file(out / "tables" / "events.csv")
    capsys.readouterr()
    lines = ntsb.inspect(out)
    assert any("table 'events': 2 rows, 3 columns" in l for l in lines) and any("columns: ev_id, finding_code" in l for l in lines)
    lines = ntsb.inspect(out, table="findings", column="finding_code", top=5)
    assert "column 'finding_code' of 'findings': 2 distinct values; the 2 most common:" in lines[0]
    assert lines[1].strip() == "'1': 2" and lines[2].strip() == "'2': 1"
    lines = ntsb.inspect(out, table="events", rows=1)
    assert lines == ["row 1: ev_id=20010101X00001; ev_date=2001-01-01; ev_state=TX"]
    assert ntsb.inspect(out, table="events")[0].startswith("table 'events': 2 rows;")


def test_a_plain_mdb_file_is_read_in_place(env):
    tmp, _ = env
    mdb = tmp / "x.mdb"
    mdb.write_bytes(b"abc")
    man = ntsb.export(mdb, tmp / "out2", "2026-11-21")
    assert man["source"]["zip_member"] is None and man["mdb"] == "x.mdb" and not (tmp / "out2" / "x.mdb").exists()


def test_main_returns_1_with_a_stop_message(env, capsys):
    tmp, z = env
    assert ntsb.main(["export", "--src", str(z), "--downloaded", "not-a-date", "--out", str(tmp / "o")]) == 1
    assert "STOP:" in capsys.readouterr().err
    assert ntsb.main(["export", "--src", str(z), "--downloaded", "2026-11-21", "--out", str(tmp / "o")]) == 0
    assert ntsb.main(["inspect", "--out", str(tmp / "o")]) == 0
    assert ntsb.main(["inspect", "--out", str(tmp / "o"), "--table", "nope"]) == 1


@pytest.mark.parametrize("downloaded", [None, "", "2026-13-01", "21-11-2026", "2026-02-30"])
def test_the_download_date_is_required_and_real(env, downloaded):
    tmp, z = env
    with pytest.raises(ntsb.Stop, match="downloaded"):
        ntsb.export(z, tmp / "o", downloaded)


def test_missing_tools_stop(env, monkeypatch):
    tmp, z = env
    monkeypatch.setenv("PATH", "/nonexistent")
    with pytest.raises(ntsb.Stop, match="sudo apt install mdbtools"):
        ntsb.export(z, tmp / "o", "2026-11-21")


def test_missing_source_and_wrong_type_stop(env):
    tmp, _ = env
    with pytest.raises(ntsb.Stop, match="not a file"):
        ntsb.export(tmp / "none.zip", tmp / "o", "2026-11-21")
    txt = tmp / "a.txt"
    txt.write_text("x")
    with pytest.raises(ntsb.Stop, match="neither a zip"):
        ntsb.export(txt, tmp / "o", "2026-11-21")


def test_zip_with_two_or_no_mdb_members_stops(env):
    tmp, _ = env
    for members in ([], ["a.mdb", "b.mdb"], ["readme.txt"]):
        z = tmp / f"z{len(members)}{'x' if members and members[0].endswith('txt') else ''}.zip"
        with zipfile.ZipFile(z, "w") as zf:
            for m in members:
                zf.writestr(m, b"x")
        with pytest.raises(ntsb.Stop, match=r"expected exactly 1. All members of the zip \(%d\)" % len(members)):
            ntsb.export(z, tmp / "o", "2026-11-21")


def test_an_existing_export_needs_force_and_force_replaces_only_its_files(env):
    tmp, z = env
    out = tmp / "o"
    ntsb.export(z, out, "2026-11-21")
    (out / "keep.txt").write_text("mine")
    with pytest.raises(ntsb.Stop, match="--force"):
        ntsb.export(z, out, "2026-11-21")
    (out / "tables" / "stale.csv").write_text("old")
    ntsb.export(z, out, "2026-11-22", force=True)
    assert (out / "keep.txt").read_text() == "mine" and not (out / "tables" / "stale.csv").exists()
    assert json.loads((out / "export_manifest.json").read_text())["downloaded"] == "2026-11-22"


def test_a_failing_export_command_stops_and_leaves_no_half_file(env, monkeypatch, tmp_path):
    tmp, z = env
    fake, bin_ = make_stubs(tmp_path / "f2", fail=("findings",))
    monkeypatch.setenv("FAKE_DIR", str(fake))
    monkeypatch.setenv("PATH", f"{bin_}{os.pathsep}{os.environ['PATH']}")
    with pytest.raises(ntsb.Stop, match=r"findings.*boom"):
        ntsb.export(z, tmp / "o", "2026-11-21")
    assert not (tmp / "o" / "tables" / "findings.csv").exists() and not (tmp / "o" / "export_manifest.json").exists()


def test_a_table_name_that_looks_like_an_option_stops(tmp_path, monkeypatch):
    fake, bin_ = make_stubs(tmp_path, tables={"-evil": "a\n1\n"})
    monkeypatch.setenv("FAKE_DIR", str(fake))
    monkeypatch.setenv("PATH", f"{bin_}{os.pathsep}{os.environ['PATH']}")
    mdb = tmp_path / "a.mdb"
    mdb.write_bytes(b"x")
    with pytest.raises(ntsb.Stop, match="starts with '-'"):
        ntsb.export(mdb, tmp_path / "o", "2026-11-21")


def test_two_table_names_that_give_one_file_name_do_not_collide(tmp_path, monkeypatch):
    fake, bin_ = make_stubs(tmp_path, tables={"a b": "x\n1\n", "a_b": "x\n2\n"})
    monkeypatch.setenv("FAKE_DIR", str(fake))
    monkeypatch.setenv("PATH", f"{bin_}{os.pathsep}{os.environ['PATH']}")
    mdb = tmp_path / "a.mdb"
    mdb.write_bytes(b"x")
    man = ntsb.export(mdb, tmp_path / "o", "2026-11-21")
    assert len({t["file"] for t in man["tables"]}) == 2


def test_the_disk_guard_stops_before_writing(env, monkeypatch):
    tmp, z = env
    monkeypatch.setattr(ntsb, "_free_bytes", lambda p: 10)
    with pytest.raises(ntsb.Stop, match="free disk space"):
        ntsb.export(z, tmp / "o", "2026-11-21")
    assert not (tmp / "o" / "avall.mdb").exists()


def test_inspect_without_an_export_and_bad_arguments(tmp_path):
    with pytest.raises(ntsb.Stop, match="Run the export first"):
        ntsb.inspect(tmp_path)
    (tmp_path / "export_manifest.json").write_text(json.dumps({"schema": "other"}))
    with pytest.raises(ntsb.Stop, match="schema"):
        ntsb.inspect(tmp_path)


def test_inspect_options_need_a_table_and_a_real_column(env):
    tmp, z = env
    out = tmp / "o"
    ntsb.export(z, out, "2026-11-21")
    with pytest.raises(ntsb.Stop, match="need --table"):
        ntsb.inspect(out, column="ev_id")
    with pytest.raises(ntsb.Stop, match="no column"):
        ntsb.inspect(out, table="events", column="nope")


def test_the_tool_has_no_network_code_and_no_table_or_column_names():
    src = Path(ntsb.__file__).read_text(encoding="utf-8")
    body = src[src.index("from __future__"):]
    code = "\n".join(l for l in body.splitlines() if not l.lstrip().startswith("#"))
    for word in ("urllib", "requests", "http.client", "socket", "urlopen", "ev_id", "finding", "acft", "Findings"):
        assert word not in code, word
