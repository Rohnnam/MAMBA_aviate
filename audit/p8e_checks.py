"""G8.7: run_clean.py stops with an error when the thresholds file is not locked (unit check on made-up directories). DEC-65 (b).

    python -m audit.p8e_checks            # writes docs/results/P8E_checks.json; exit 0 if G8.7 passes

Each case builds a small directory with configs/audit_thresholds.yaml and a locks/ folder, calls audit.run_clean.main on it, and compares the exit code and the first
line with what DEC-65 says. No data, no model and no GPU are involved: the guard stops before any of them is touched (the cases run in a directory that has none).
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path

from audit import run_clean as rc

SCHEMA = "p8e_checks/1"
CONTENT = b"schema: audit_thresholds/1\nZ_STAR: 1.0\n"


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _make(d, thresholds=True, lock_lines=(), lock_name="P8a.sha256", raw_lock=None):
    d = Path(d)
    (d / "configs").mkdir(parents=True, exist_ok=True)
    (d / "locks").mkdir(parents=True, exist_ok=True)
    if thresholds:
        (d / rc.THRESHOLDS).write_bytes(CONTENT)
    if raw_lock is not None:
        (d / "locks" / lock_name).write_bytes(raw_lock)
    elif lock_lines is not None:
        (d / "locks" / lock_name).write_text("".join(f"{h}  {p}\n" for h, p in lock_lines), encoding="utf-8")


def _call(d, *args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = rc.main(["--root", str(d), *args])
    out = buf.getvalue().strip().splitlines()
    return code, (out[0] if out else "")


def cases():
    good = _sha(CONTENT)
    other = "0" * 64
    return [
        ("thresholds file missing", dict(thresholds=False, lock_lines=[]), (), 2, "STOP:"),
        ("no lock file at all", dict(lock_lines=None), (), 2, "STOP:"),
        ("lock file lists other files only", dict(lock_lines=[(other, "audit/status.py")]), (), 2, "STOP:"),
        ("thresholds listed with another hash", dict(lock_lines=[(other, rc.THRESHOLDS)]), (), 2, "STOP:"),
        ("lock file that cannot be read", dict(raw_lock=b"\xff\xfe\x00\x80 not text"), (), 2, "STOP:"),
        ("thresholds locked, guard only", dict(lock_lines=[(good, rc.THRESHOLDS)]), ("--check-lock",), 0, "G8.7 guard"),
        ("thresholds locked, an output is locked too", dict(lock_lines=[(good, rc.THRESHOLDS), (other, rc.OUT_AU1)]), (), 2, "STOP:"),
    ]


def run_cases():
    out = []
    for name, kw, args, want_code, want_prefix in cases():
        with tempfile.TemporaryDirectory() as d:
            _make(d, **kw)
            code, first = _call(d, *args)
        out.append({"case": name, "expected_exit": want_code, "exit": code, "first_line": first, "ok": bool(code == want_code and first.startswith(want_prefix))})
    return out


def gate_g87():
    res = run_cases()
    return {"id": "G8.7", "ok": all(r["ok"] for r in res), "n_cases": len(res), "cases": res}


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "docs" / "results" / "P8E_checks.json"))
    args = ap.parse_args(argv)
    g = gate_g87()
    rec = {"schema": SCHEMA, "decision": "DEC-65", "task": "G8.7", "ok": g["ok"], "g87": g, "note": "unit check on made-up directories; it does not test the clean audit itself"}
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    for r in g["cases"]:
        print(f"  {'ok  ' if r['ok'] else 'FAIL'} {r['case']}: exit {r['exit']} (expected {r['expected_exit']}): {r['first_line'][:100]}")
    print(f"G8.7: {'PASS' if g['ok'] else 'FAIL'} ({g['n_cases']} cases). Record: {p}")
    return 0 if g["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
