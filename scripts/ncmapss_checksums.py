"""SHA-256 list of the N-CMAPSS release (PLAN P1.4) and its second check (G1.1).

The release is one zip (`data_set.zip`) with 10 HDF5 files and 2 documents. Unpacked, the files are about 29 GB.
The disk does not hold them beside the archives, so the checksums are read from the zip as a stream.
Python checks the CRC-32 of each entry while it reads. A damaged entry stops the run.

List format (like `sha256sum`): "<64 hex>  ./<name>". The names are relative to `data/raw/ncmapss/`.
The list is sorted by name.

Modes
  write    read each file of the zip, write the list
  verify   read each file of the zip again, compare with the list (G1.1).
           With --dir, also compare each unpacked file that exists in that folder.
  extract  unpack the named files into --dir. A file gets its final name only when its SHA-256 equals the list.
           An existing file is never overwritten. A failed file stays as `<name>.part`; nothing is deleted.

Usage
  python scripts/ncmapss_checksums.py write   --zip data_set.zip --out data/raw/ncmapss.sha256
  python scripts/ncmapss_checksums.py verify  --zip data_set.zip --list data/raw/ncmapss.sha256 [--dir data/raw/ncmapss]
  python scripts/ncmapss_checksums.py extract --zip data_set.zip --list data/raw/ncmapss.sha256 --dir data/raw/ncmapss NAME...
"""

import argparse
import hashlib
import os
import re
import shutil
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CHUNK = 1 << 20
LINE = re.compile(r"^([0-9a-f]{64})  \./(.+)$")
FREE_MARGIN = 2 * 1024**3


class Stop(Exception):
    """A condition that ends the run with an error message."""


def file_names(zip_path):
    with zipfile.ZipFile(zip_path) as zf:
        return sorted(i.filename for i in zf.infolist() if not i.is_dir())


def hash_member(zip_path, name):
    """SHA-256 of one zip entry, read as a stream. Returns (hex digest, size)."""
    h = hashlib.sha256()
    size = 0
    try:
        with zipfile.ZipFile(zip_path) as zf, zf.open(name) as src:
            while True:
                block = src.read(CHUNK)
                if not block:
                    break
                h.update(block)
                size += len(block)
    except zipfile.BadZipFile as exc:
        raise Stop(f"{name}: the zip entry is damaged ({exc})") from exc
    return h.hexdigest(), size


def hash_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def hash_all(zip_path, jobs):
    names = file_names(zip_path)
    if not names:
        raise Stop(f"{zip_path}: the zip has no files")
    out = {}

    def one(name):
        return name, hash_member(zip_path, name)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for name, (digest, size) in pool.map(one, names):
            out[name] = digest
            print(f"  read  {name}  {size} bytes  {digest[:12]}", flush=True)
    return out


def read_list(path):
    entries = {}
    for number, raw in enumerate(Path(path).read_text().splitlines(), start=1):
        if not raw.strip():
            continue
        m = LINE.match(raw)
        if not m:
            raise Stop(f"{path}:{number}: cannot parse line")
        digest, name = m.group(1), m.group(2)
        if name in entries:
            raise Stop(f"{path}:{number}: listed twice: {name}")
        entries[name] = digest
    if not entries:
        raise Stop(f"{path}: the list has no entries")
    return entries


def cmd_write(args):
    digests = hash_all(args.zip, args.jobs)
    text = "".join(f"{digests[n]}  ./{n}\n" for n in sorted(digests))
    out = Path(args.out)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, out)
    print(f"wrote {out}: {len(digests)} files")
    return 0


def cmd_verify(args):
    listed = read_list(args.list)
    now = hash_all(args.zip, args.jobs)
    problems = []
    for n in sorted(set(listed) | set(now)):
        if n not in now:
            problems.append(f"in the list but not in the zip: {n}")
        elif n not in listed:
            problems.append(f"in the zip but not in the list: {n}")
        elif listed[n] != now[n]:
            problems.append(f"zip entry differs from the list: {n}")
    checked = 0
    if args.dir:
        for n in sorted(listed):
            p = Path(args.dir) / n
            if p.is_file():
                checked += 1
                if hash_file(p) != listed[n]:
                    problems.append(f"unpacked file differs from the list: {p}")
        print(f"unpacked files checked: {checked} of {len(listed)}")
    for p in problems:
        print("MISMATCH:", p, file=sys.stderr)
    if problems:
        return 1
    print(f"verify OK: {len(listed)} zip entries agree with {args.list}")
    return 0


def extract_one(zip_path, name, dest_dir, expected):
    dest = Path(dest_dir) / name
    if dest.exists():
        if hash_file(dest) != expected:
            raise Stop(f"{dest} exists and differs from the list. It was not touched.")
        print(f"  have  {name}  (checksum agrees)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    h = hashlib.sha256()
    try:
        with zipfile.ZipFile(zip_path) as zf, zf.open(name) as src, open(part, "wb") as dst:
            while True:
                block = src.read(CHUNK)
                if not block:
                    break
                h.update(block)
                dst.write(block)
    except zipfile.BadZipFile as exc:
        raise Stop(f"{name}: the zip entry is damaged ({exc}). The partial file {part} was kept.") from exc
    if h.hexdigest() != expected:
        raise Stop(f"{name}: SHA-256 differs from the list. The partial file {part} was kept.")
    os.replace(part, dest)
    print(f"  wrote {name}  {dest.stat().st_size} bytes  {expected[:12]}", flush=True)


def cmd_extract(args):
    listed = read_list(args.list)
    with zipfile.ZipFile(args.zip) as zf:
        sizes = {i.filename: i.file_size for i in zf.infolist() if not i.is_dir()}
    for n in args.names:
        if n not in listed:
            raise Stop(f"{n}: not in the list {args.list}")
        if n not in sizes:
            raise Stop(f"{n}: not in the zip")
    todo = [n for n in args.names if not (Path(args.dir) / n).exists()]
    need = sum(sizes[n] for n in todo)
    Path(args.dir).mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(args.dir).free
    if free < need + FREE_MARGIN:
        raise Stop(f"{free} bytes free in {args.dir}; need {need} plus a margin of {FREE_MARGIN}. Nothing was written.")
    for n in args.names:
        extract_one(args.zip, n, args.dir, listed[n])
    print(f"extract OK: {len(args.names)} files in {args.dir}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    w = sub.add_parser("write")
    w.add_argument("--zip", required=True)
    w.add_argument("--out", required=True)
    w.add_argument("--jobs", type=int, default=4)
    v = sub.add_parser("verify")
    v.add_argument("--zip", required=True)
    v.add_argument("--list", required=True)
    v.add_argument("--dir")
    v.add_argument("--jobs", type=int, default=4)
    x = sub.add_parser("extract")
    x.add_argument("--zip", required=True)
    x.add_argument("--list", required=True)
    x.add_argument("--dir", required=True)
    x.add_argument("names", nargs="+")
    args = ap.parse_args(argv)
    try:
        return {"write": cmd_write, "verify": cmd_verify, "extract": cmd_extract}[args.mode](args)
    except Stop as exc:
        print("STOP:", exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
