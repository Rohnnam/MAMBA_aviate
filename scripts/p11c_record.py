#!/usr/bin/env python
"""P11.5 and P11.6 (DEC-90 (h)). STATUS.md after package P11C. Reads and writes STATUS.md in the current folder (the repository root).

    python scripts/p11c_record.py    the rows P11.5 and P11.6 become DONE (commit P11.C); the row G11.2 gets PASS and the record of the check.
A rerun that finds its work done says so and changes nothing. Needs README.md whose claims block equals scripts/claims.py (G11.2). Exit codes: 0 ok, 1 a stop.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

NOTES = {
    "P11.5": "docs/lit_check_P11_5.md (DEC-90): no paper found that does Claim 1 or Claim 3; five references of CONTEXT 14 need a wording fix.",
    "P11.6": "README.md and LICENSE (MIT); claims block checked by scripts/claims.py --check README.md; tests/test_p11c_readme.py (DEC-90).",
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
    sp, rp = Path("STATUS.md"), Path("README.md")
    if not sp.is_file():
        print("STOP: STATUS.md is missing (run this in the repository root).")
        return 1
    try:
        if not rp.is_file():
            raise Stop("README.md is missing.")
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import claims as C  # noqa: E402
        got = C.readme_statuses(rp.read_text(encoding="utf-8"))
        want = {c["claim"]: c["status"] for c in C.compute(".")}
        if got != want:
            raise Stop(f"the README claims block {got} is not what scripts/claims.py computes {want}.")
        sha = hashlib.sha256(rp.read_bytes()).hexdigest()[:16]
        lines = sp.read_text(encoding="utf-8").split("\n")
        done_all = True
        for key in ("P11.5", "P11.6"):
            i = row_index(lines, key)
            cs = cells(lines[i])
            if len(cs) != 4:
                raise Stop(f"the row {key} does not have four columns.")
            if cs[1] == "DONE" and NOTES[key] in cs[3]:
                continue
            done_all = False
            if cs[1] != "TODO":
                raise Stop(f"the row {key} says {cs[1]!r}, expected TODO.")
            cs[1], cs[2] = "DONE", "P11.C"
            cs[3] = (cs[3] + " " + NOTES[key]).strip()
            lines[i] = join(cs)
        g = row_index(lines, "G11.2")
        cg = cells(lines[g])
        if len(cg) != 5:
            raise Stop("the row G11.2 does not have five columns.")
        if cg[2] != "PASS":
            done_all = False
            cg[2], cg[3] = "PASS", "0"
            cg[4] = f"python scripts/claims.py --check README.md; README.md sha256 {sha}"
            lines[g] = join(cg)
        if done_all:
            print("STATUS.md: P11.5, P11.6 and G11.2 are recorded already. Nothing changed.")
            return 0
        sp.write_text("\n".join(lines), encoding="utf-8")
        print("STATUS.md: P11.5, P11.6 DONE; G11.2 PASS.")
        return 0
    except Stop as e:
        print(f"STOP: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
