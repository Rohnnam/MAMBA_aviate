#!/usr/bin/env python
"""P11.7, first part (DEC-91 (a)). STATUS.md after package P11D: a note in the row P11.7 (the row stays TODO). Reads and writes STATUS.md in the current folder. Exit codes: 0 ok, 1 a stop."""
from __future__ import annotations

import sys
from pathlib import Path

NOTE = "CPU images ghcr.io/rohnnam/fleetstate-api:cpu and fleetstate-dashboard:cpu published and public (DEC-91); .gitignore lines added; tag, push and lock still TODO."


def main():
    sp = Path("STATUS.md")
    if not sp.is_file():
        print("STOP: STATUS.md is missing (run this in the repository root).")
        return 1
    lines = sp.read_text(encoding="utf-8").split("\n")
    hits = [i for i, ln in enumerate(lines) if ln.startswith("| P11.7 |")]
    if len(hits) != 1:
        print(f"STOP: STATUS.md has {len(hits)} rows that start with '| P11.7 |' (expected 1).")
        return 1
    cs = [c.strip() for c in lines[hits[0]].strip().strip("|").split("|")]
    if len(cs) != 4 or cs[1] != "TODO":
        print("STOP: the row P11.7 does not have four columns or is not TODO.")
        return 1
    if NOTE in cs[3]:
        print("STATUS.md: the note of P11D is there already. Nothing changed.")
        return 0
    cs[3] = (cs[3] + " " + NOTE).strip()
    lines[hits[0]] = "| " + " | ".join(cs) + " |"
    sp.write_text("\n".join(lines), encoding="utf-8")
    print("STATUS.md: note added to the row P11.7 (still TODO).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
