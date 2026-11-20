"""P9.6, first part: read the NTSB aviation accident database (avall) with mdbtools.  (PLAN P9.6 steps 1 and 2; DEC-68 (d).)

This file has two sub-commands only:
  export   avall.zip (or the .mdb inside it) -> one CSV per table, plus export_manifest.json (source hash, tables, row counts, columns)
  inspect  reads the manifest and the CSVs and prints the real table names, columns, rows and the values of a column

It does NOT know any table name, column name or code. It reads them from the file. The Cessna 172 filter, the counts per issue class and the
database date (PLAN P9.6 steps 3 to 5, R9.2) are written in the next package, after the output of `inspect` has been read.

The file is downloaded by the user, in a browser, from the NTSB site. This script never downloads anything.

    python -m grounding.ntsb export  --src ~/Downloads/avall.zip --downloaded 2026-11-21
    python -m grounding.ntsb inspect
    python -m grounding.ntsb inspect --table <table> --rows 3
    python -m grounding.ntsb inspect --table <table> --column <column> --top 40

Needs the programs mdb-tables and mdb-export (Ubuntu: sudo apt install mdbtools).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "raw" / "ntsb"
MANIFEST = "export_manifest.json"
SCHEMA = "ntsb_export/1"
GIB = 1024 ** 3
MIN_FREE_GIB = 5.0
MIN_FREE_BETWEEN_TABLES_GIB = 1.0


class Stop(Exception):
    """A condition that stops the run with a plain message."""


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def safe_name(table):
    s = re.sub(r"[^A-Za-z0-9_.-]", "_", table)
    return s.lstrip(".") or "table"


def _free_bytes(path):
    p = Path(path).resolve()
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free


def _run(cmd, **kw):
    try:
        return subprocess.run(cmd, check=False, **kw)
    except FileNotFoundError:
        raise Stop(f"{cmd[0]} is not installed. On Ubuntu: sudo apt install mdbtools")


def mdb_from_src(src, out_dir, min_free_gib):
    """The path of the .mdb to read. A zip is unpacked (exactly one .mdb or .accdb member, written by its base name) into out_dir.
    Returns (mdb_path, info) with info = what is known about the source."""
    src = Path(src).expanduser()
    if not src.is_file():
        raise Stop(f"{src} is not a file. Download the NTSB avall file in a browser first (see the header of grounding/ntsb.py).")
    info = {"file": src.name, "bytes": src.stat().st_size, "sha256": sha256_file(src), "zip_member": None, "zip_member_date_time": None}
    if not zipfile.is_zipfile(src):
        if src.suffix.lower() not in (".mdb", ".accdb"):
            raise Stop(f"{src.name} is neither a zip file nor a .mdb/.accdb file.")
        return src, info
    with zipfile.ZipFile(src) as z:
        members = [m for m in z.infolist() if not m.is_dir() and m.filename.lower().endswith((".mdb", ".accdb"))]
        if len(members) != 1:
            allnames = [m.filename for m in z.infolist()]
            raise Stop(f"the zip has {len(members)} .mdb/.accdb members; expected exactly 1. All members of the zip ({len(allnames)}): {allnames[:30]}")
        m = members[0]
        base = Path(m.filename).name
        need = m.file_size
        if _free_bytes(out_dir) < need + min_free_gib * GIB:
            raise Stop(f"not enough free disk space to unpack {base} ({need / GIB:.2f} GiB) and keep {min_free_gib} GiB free. Nothing was written.")
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / base
        with z.open(m) as fin, open(dest, "wb") as fout:
            shutil.copyfileobj(fin, fout, 1 << 20)
        info["zip_member"] = m.filename
        info["zip_member_date_time"] = list(m.date_time)
        info["mdb_sha256"] = sha256_file(dest)
        return dest, info


def list_tables(mdb):
    r = _run(["mdb-tables", "-1", str(mdb)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise Stop(f"mdb-tables failed (exit {r.returncode}): {r.stderr.strip()[:300]}")
    names = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    if not names:
        raise Stop("mdb-tables listed no tables.")
    bad = [n for n in names if n.startswith("-")]
    if bad:
        raise Stop(f"a table name starts with '-': {bad}. Not passed to mdb-export.")
    return names


def csv_summary(path):
    """(columns, number of data rows) of a CSV written by mdb-export."""
    csv.field_size_limit(1 << 30)
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        rd = csv.reader(f)
        try:
            cols = next(rd)
        except StopIteration:
            return [], 0
        return cols, sum(1 for _ in rd)


def export(src, out=DEFAULT_OUT, downloaded=None, force=False, min_free_gib=MIN_FREE_GIB):
    out = Path(out)
    if not downloaded or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", downloaded):
        raise Stop("--downloaded YYYY-MM-DD is required: the day you downloaded the file from the NTSB site.")
    try:
        dt.date.fromisoformat(downloaded)
    except ValueError:
        raise Stop(f"--downloaded {downloaded!r} is not a real date.")
    for tool in ("mdb-tables", "mdb-export"):
        if shutil.which(tool) is None:
            raise Stop(f"{tool} is not installed. On Ubuntu: sudo apt install mdbtools")
    tdir = out / "tables"
    if (out / MANIFEST).exists() or (tdir.exists() and any(tdir.iterdir())):
        if not force:
            raise Stop(f"{out} already holds an export. Pass --force to redo it (only the tables folder and {MANIFEST} are replaced).")
        if tdir.exists():
            for p in tdir.glob("*.csv"):
                p.unlink()
        (out / MANIFEST).unlink(missing_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    tdir.mkdir(exist_ok=True)
    mdb, info = mdb_from_src(src, out, min_free_gib)
    if _free_bytes(out) < min_free_gib * GIB:
        raise Stop(f"less than {min_free_gib} GiB free where the tables go.")
    names = list_tables(mdb)
    used, tables = set(), []
    for i, name in enumerate(names, start=1):
        fname = safe_name(name)
        while fname in used:
            fname += "_"
        used.add(fname)
        if _free_bytes(out) < MIN_FREE_BETWEEN_TABLES_GIB * GIB:
            raise Stop(f"less than {MIN_FREE_BETWEEN_TABLES_GIB} GiB free before table {name!r}. Stopped. Free space, then rerun with --force.")
        path = tdir / f"{fname}.csv"
        with open(path, "wb") as fo:
            r = _run(["mdb-export", str(mdb), name], stdout=fo, stderr=subprocess.PIPE)
        if r.returncode != 0:
            path.unlink(missing_ok=True)
            raise Stop(f"mdb-export failed on table {name!r} (exit {r.returncode}): {r.stderr.decode('utf-8', 'replace').strip()[:300]}")
        cols, rows = csv_summary(path)
        if not cols:
            raise Stop(f"mdb-export wrote an empty file for table {name!r}.")
        tables.append({"name": name, "file": f"tables/{path.name}", "rows": rows, "columns": cols, "csv_sha256": sha256_file(path)})
        print(f"[{i}/{len(names)}] {name}: {rows} rows, {len(cols)} columns")
    man = {"schema": SCHEMA, "downloaded": downloaded, "source": info, "mdb": mdb.name, "tables": tables}
    (out / MANIFEST).write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out / MANIFEST}")
    return man


def load_manifest(out=DEFAULT_OUT):
    p = Path(out) / MANIFEST
    if not p.is_file():
        raise Stop(f"{p} does not exist. Run the export first.")
    m = json.loads(p.read_text(encoding="utf-8"))
    if m.get("schema") != SCHEMA:
        raise Stop(f"{p} has schema {m.get('schema')!r}, expected {SCHEMA!r}.")
    return m


def _table(man, name):
    for t in man["tables"]:
        if t["name"] == name:
            return t
    raise Stop(f"no table {name!r}. Tables: {[t['name'] for t in man['tables']]}")


def inspect(out=DEFAULT_OUT, table=None, rows=0, column=None, top=40, file=None):
    """Print what the export holds. Returns the printed lines (for tests)."""
    out = Path(out)
    if table is None and (rows or column is not None):
        raise Stop("--rows and --column need --table.")
    man = load_manifest(out)
    lines = []
    emit = lines.append
    if table is None:
        s = man["source"]
        emit(f"source {s['file']} ({s['bytes']} bytes, sha256 {s['sha256'][:16]}), downloaded {man['downloaded']}, zip member {s.get('zip_member')} dated {s.get('zip_member_date_time')}")
        for t in man["tables"]:
            emit(f"table {t['name']!r}: {t['rows']} rows, {len(t['columns'])} columns")
            emit("  columns: " + ", ".join(t["columns"]))
    else:
        t = _table(man, table)
        path = out / t["file"]
        if rows:
            csv.field_size_limit(1 << 30)
            with open(path, newline="", encoding="utf-8", errors="replace") as f:
                rd = csv.reader(f)
                cols = next(rd)
                for k, row in zip(range(rows), rd):
                    emit(f"row {k + 1}: " + "; ".join(f"{c}={v}" for c, v in zip(cols, row)))
        if column is not None:
            if column not in t["columns"]:
                raise Stop(f"table {table!r} has no column {column!r}. Columns: {t['columns']}")
            idx = t["columns"].index(column)
            csv.field_size_limit(1 << 30)
            cnt = Counter()
            with open(path, newline="", encoding="utf-8", errors="replace") as f:
                rd = csv.reader(f)
                next(rd)
                for row in rd:
                    cnt[row[idx] if idx < len(row) else ""] += 1
            emit(f"column {column!r} of {table!r}: {len(cnt)} distinct values; the {min(top, len(cnt))} most common:")
            for v, n in cnt.most_common(top):
                emit(f"  {v!r}: {n}")
        if not rows and column is None:
            emit(f"table {t['name']!r}: {t['rows']} rows; columns: " + ", ".join(t["columns"]))
    for ln in lines:
        print(ln, file=file or sys.stdout)
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m grounding.ntsb", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="avall.zip or .mdb -> CSV tables + manifest")
    e.add_argument("--src", required=True, help="path of the file you downloaded (avall.zip or the .mdb)")
    e.add_argument("--downloaded", required=True, help="the day you downloaded it, YYYY-MM-DD")
    e.add_argument("--out", default=str(DEFAULT_OUT))
    e.add_argument("--force", action="store_true")
    e.add_argument("--min-free-gib", type=float, default=MIN_FREE_GIB)
    i = sub.add_parser("inspect", help="print tables, columns, rows, values")
    i.add_argument("--out", default=str(DEFAULT_OUT))
    i.add_argument("--table")
    i.add_argument("--rows", type=int, default=0)
    i.add_argument("--column")
    i.add_argument("--top", type=int, default=40)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "export":
            export(a.src, a.out, a.downloaded, a.force, a.min_free_gib)
        else:
            inspect(a.out, a.table, a.rows, a.column, a.top)
    except Stop as ex:
        print(f"STOP: {ex}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
