#!/usr/bin/env python
"""P11.1 (DEC-88 (o)). STATUS.md and the line of R11.1. Reads and writes STATUS.md in the current folder (the repository root); reads docs/results/P11_holdout.json.

    python scripts/p11_record.py start    'Phase start date' becomes today; the row P11.1 becomes IN_PROGRESS (the tools are installed; the HOLDOUT has not been opened).
    python scripts/p11_record.py done     needs the record of a real run: the row P11.1 becomes DONE, the row R11.1 gets the values of the record. Nothing else changes.
    python scripts/p11_record.py line     prints the text of the R11.1 value. Writes nothing.
A rerun of start or done that finds its work done says so and changes nothing. Exit codes: 0 ok, 1 a stop.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import date
from pathlib import Path

RESULT = "docs/results/P11_holdout.json"
START_NOTE = "Tools installed (P11A, DEC-88); the HOLDOUT has not been opened."
DONE_NOTE = "One run on the HOLDOUT (DEC-88); one seed, no spread. Numbers in docs/results/P11_holdout.json and P11_holdout.md."
PHASE_LINE = re.compile(r"^Phase start date:.*$", re.M)


class Stop(Exception):
    pass


def read_status():
    p = Path("STATUS.md")
    if not p.is_file():
        raise Stop("STATUS.md is missing (run this in the repository root).")
    return p.read_text(encoding="utf-8")


def row_index(lines, key):
    hits = [i for i, ln in enumerate(lines) if ln.startswith(f"| {key} |")]
    if len(hits) != 1:
        raise Stop(f"STATUS.md has {len(hits)} rows that start with '| {key} |' (expected 1).")
    return hits[0]


def cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def join(cs):
    return "| " + " | ".join(cs) + " |"


def need_phase(text):
    m = re.search(r"^Current phase: (.+)$", text, re.M)
    if not m or m.group(1).strip() != "P11":
        raise Stop(f"STATUS.md says 'Current phase: {m.group(1).strip() if m else '?'}', expected P11.")


def cmd_start(today=None):
    text = read_status()
    need_phase(text)
    lines = text.split("\n")
    i = row_index(lines, "P11.1")
    cs = cells(lines[i])
    if len(cs) != 4:
        raise Stop("the row P11.1 does not have four columns.")
    if cs[1] == "DONE":
        raise Stop("the row P11.1 is DONE already.")
    if cs[1] == "IN_PROGRESS" and START_NOTE in cs[3]:
        print("STATUS.md: P11.1 is IN_PROGRESS already. Nothing changed.")
        return 0
    if cs[1] != "TODO":
        raise Stop(f"the row P11.1 says {cs[1]!r}, expected TODO.")
    today = today or date.today().isoformat()
    cs[1] = "IN_PROGRESS"
    cs[3] = (cs[3] + " " + START_NOTE).strip()
    lines[i] = join(cs)
    text2 = "\n".join(lines)
    if not PHASE_LINE.search(text2):
        raise Stop("STATUS.md has no 'Phase start date:' line.")
    text2 = PHASE_LINE.sub(f"Phase start date: {today}", text2, count=1)
    Path("STATUS.md").write_text(text2, encoding="utf-8")
    print(f"STATUS.md: phase start date {today}; P11.1 IN_PROGRESS.")
    return 0


def load_result():
    p = Path(RESULT)
    if not p.is_file():
        raise Stop(f"{RESULT} is missing. The HOLDOUT run has not finished.")
    d = json.loads(p.read_text(encoding="utf-8"))
    if d.get("schema") != "p11_holdout/1" or d.get("mode") != "holdout" or d.get("decision") != "DEC-88":
        raise Stop(f"{RESULT} is not the record of a real HOLDOUT run (schema, mode or decision differ).")
    return d, hashlib.sha256(p.read_bytes()).hexdigest()


def fmt(x, n=4):
    return "n/a" if x is None else f"{x:.{n}f}"


def value_text(d):
    e, c, a, n = d["e1"], d["conformal"], d["audit"], d["data"]
    fs, a0 = e["Fstar"]["fp32"], e["A0"]["fp32"]
    sc = a["status_counts"]["all"]
    b = a["binary_task"]
    return (f"HOLDOUT, {n['n_flights']} flights, one seed, no spread (fp32). F*: AUROC {fmt(fs['auroc'])}, BA {fmt(fs['balanced_accuracy'])}, F1 {fmt(fs['f1'])}, issue macro-F1 {fmt(fs.get('macro_f1'))}. "
            f"A0: AUROC {fmt(a0['auroc'])}, BA {fmt(a0['balanced_accuracy'])}, F1 {fmt(a0['f1'])}, issue macro-F1 {fmt(a0.get('macro_f1'))}. "
            f"Flag sets coverage {fmt(c['lac_binary']['coverage'])}, mean size {fmt(c['lac_binary']['mean_size'], 3)}; issue sets coverage {fmt(c['aps_issue']['coverage'])}, mean size {fmt(c['aps_issue']['mean_size'], 3)} of {c['aps_issue']['n_classes']}. "
            f"Binary-task class audit {b['class_audit']}; flight statuses VALIDATED/CONTEXT-DRIVEN/INCONCLUSIVE {sc['VALIDATED']}/{sc['CONTEXT-DRIVEN']}/{sc['INCONCLUSIVE']} of {sc['n']}.")


def cmd_line():
    d, _ = load_result()
    print(value_text(d))
    return 0


def cmd_done():
    d, sha = load_result()
    text = read_status()
    need_phase(text)
    lines = text.split("\n")
    i = row_index(lines, "P11.1")
    j = row_index(lines, "R11.1")
    ci, cj = cells(lines[i]), cells(lines[j])
    if len(ci) != 4 or len(cj) != 5:
        raise Stop("the rows P11.1 and R11.1 do not have the expected columns.")
    if ci[1] == "DONE" and DONE_NOTE in ci[3] and cj[2] != "not run":
        print("STATUS.md: P11.1 is DONE already. Nothing changed.")
        return 0
    if ci[1] != "IN_PROGRESS":
        raise Stop(f"the row P11.1 says {ci[1]!r}, expected IN_PROGRESS (run: python scripts/p11_record.py start).")
    ci[1], ci[2] = "DONE", "P11.A"
    ci[3] = (ci[3] + " " + DONE_NOTE).strip()
    cj[2], cj[3], cj[4] = value_text(d), "0", f"docs/results/P11_holdout.json (sha256 {sha[:16]})"
    lines[i], lines[j] = join(ci), join(cj)
    Path("STATUS.md").write_text("\n".join(lines), encoding="utf-8")
    print("STATUS.md: P11.1 DONE; R11.1 has the values of the record.")
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1 or argv[0] not in ("start", "done", "line"):
        print(__doc__)
        return 1
    try:
        return {"start": cmd_start, "done": cmd_done, "line": cmd_line}[argv[0]]()
    except Stop as e:
        print(f"STOP: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
