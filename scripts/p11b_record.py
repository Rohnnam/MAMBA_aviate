#!/usr/bin/env python
"""P11.2 to P11.4 (DEC-89 (k)). STATUS.md after package P11B. Reads and writes STATUS.md in the current folder (the repository root).

    python scripts/p11b_record.py done    the rows P11.2, P11.3 and P11.4 become DONE (commit P11.B); the row G11.1 gets PASS and the record file. G11.2 stays 'not run' until the README exists (P11.6).
A rerun that finds its work done says so and changes nothing. Needs docs/results/P11_trace.json with pass true and docs/results/P11_claims.json. Exit codes: 0 ok, 1 a stop.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

NOTES = {
    "P11.2": "docs/results.md made by scripts/make_results.py from docs/results/*.md (DEC-89); every block has its run IDs and data files.",
    "P11.3": "scripts/trace_results.py (G11.1 PASS); tests/test_p11b_trace.py (DEC-89).",
    "P11.4": "scripts/claims.py; tests/test_p11b_claims.py. Statuses are in docs/results/P11_claims.json. G11.2 needs the README (P11.6).",
}


class Stop(Exception):
    pass


def cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def join(cs):
    return "| " + " | ".join(cs) + " |"


def row_index(lines, key):
    hits = [i for i, ln in enumerate(lines) if ln.startswith(f"| {key} |")]
    if len(hits) != 1:
        raise Stop(f"STATUS.md has {len(hits)} rows that start with '| {key} |' (expected 1).")
    return hits[0]


def main():
    sp = Path("STATUS.md")
    if not sp.is_file():
        print("STOP: STATUS.md is missing (run this in the repository root).")
        return 1
    try:
        tj, cj = Path("docs/results/P11_trace.json"), Path("docs/results/P11_claims.json")
        if not tj.is_file() or not cj.is_file():
            raise Stop("docs/results/P11_trace.json or P11_claims.json is missing.")
        t = json.loads(tj.read_text(encoding="utf-8"))
        if t.get("pass") is not True:
            raise Stop("docs/results/P11_trace.json does not say pass true.")
        sha = hashlib.sha256(tj.read_bytes()).hexdigest()[:16]
        lines = sp.read_text(encoding="utf-8").split("\n")
        done_all = True
        for key in ("P11.2", "P11.3", "P11.4"):
            i = row_index(lines, key)
            cs = cells(lines[i])
            if len(cs) != 4:
                raise Stop(f"the row {key} does not have four columns.")
            if cs[1] == "DONE" and NOTES[key] in cs[3]:
                continue
            done_all = False
            if cs[1] != "TODO":
                raise Stop(f"the row {key} says {cs[1]!r}, expected TODO.")
            cs[1], cs[2] = "DONE", "P11.B"
            cs[3] = (cs[3] + " " + NOTES[key]).strip()
            lines[i] = join(cs)
        g = row_index(lines, "G11.1")
        cg = cells(lines[g])
        if len(cg) != 5:
            raise Stop("the row G11.1 does not have five columns.")
        if cg[2] != "PASS":
            done_all = False
            cg[2], cg[3], cg[4] = "PASS", "0", f"docs/results/P11_trace.json (sha256 {sha}); {t.get('n_blocks')} blocks"
            lines[g] = join(cg)
        if done_all:
            print("STATUS.md: P11.2 to P11.4 and G11.1 are recorded already. Nothing changed.")
            return 0
        sp.write_text("\n".join(lines), encoding="utf-8")
        print("STATUS.md: P11.2, P11.3, P11.4 DONE; G11.1 PASS. G11.2 stays 'not run'.")
        return 0
    except Stop as e:
        print(f"STOP: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
