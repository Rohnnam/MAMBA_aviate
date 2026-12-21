#!/usr/bin/env python
"""P11.3 (DEC-89). G11.1: each number in docs/results.md has a run ID with a metrics file. Run in the repository root:

    python scripts/trace_results.py [--root DIR] [--json PATH] [--no-git]

It checks, for every block of docs/results.md:
  1. the block is the file docs/results/<id>.md byte for byte, and the sha256 in its begin line is the sha256 of that file;
  2. the block names at least one run ID or data file; every run ID has a metrics file (or its record file) that is in git; every data file exists, is in git and has the sha256 of its begin line;
  3. the numbers of the run tables of B1, E1, E2, P7 and PB0 equal the numbers in the metrics file of that run (a number whose key is missing in the file is listed as unchecked);
  4. every docs/results/*.md has a block, and docs/results.md is what scripts/make_results.py makes now.
The numbers of the other tables are traced to the block, the run IDs and the data files. They are not recomputed (DEC-89 (e)). Exit codes: 0 PASS, 1 FAIL.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_results as M  # noqa: E402
import p11_results_spec as S  # noqa: E402


def trace(root=".", use_git=True):
    root = Path(root)
    fails, notes = [], []
    rep = {"blocks": [], "n_ok": 0, "n_fail": 0, "n_unchecked": 0, "unchecked": []}
    target = root / S.RESULTS_MD
    if not target.is_file():
        return {"pass": False, "fails": [f"{S.RESULTS_MD} does not exist."], "notes": [], **rep}
    text = target.read_text(encoding="utf-8")
    tracked = S.git_tracked(root) if use_git else None
    if tracked is None:
        notes.append("not a git repository (or --no-git): the check that files are in git is skipped.")
    elif S.RESULTS_MD not in tracked:
        notes.append(f"{S.RESULTS_MD} is not in git yet (it is made and committed together with this check).")
    try:
        blocks = S.parse_blocks(text)
    except S.Stop as e:
        return {"pass": False, "fails": [str(e)], "notes": notes, **rep}
    seen = set()
    for info, body in blocks:
        bid = info["id"]
        if bid in seen:
            fails.append(f"block {bid} appears twice.")
        seen.add(bid)
        bl = {"id": bid, "source": info["source"], "runs": info["runs"], "data": [p for p, _ in info["data"]]}
        src = root / (info["source"] or "")
        if not info["source"] or not src.is_file():
            fails.append(f"block {bid}: the source {info['source']} is missing.")
            rep["blocks"].append(bl)
            continue
        if tracked is not None and info["source"] not in tracked:
            fails.append(f"block {bid}: the source {info['source']} is not in git.")
        if S.sha256_file(src) != info["sha256"]:
            fails.append(f"block {bid}: the sha256 of {info['source']} is not the one in the begin line (the file changed after results.md was made).")
        if S.body_of(src) != body:
            fails.append(f"block {bid}: the text of the block is not the text of {info['source']}.")
        if not info["runs"] and not info["data"]:
            fails.append(f"block {bid}: no run ID and no data file.")
        for r in info["runs"]:
            ok, where = S.resolve_run(root, r, tracked)
            if not ok:
                fails.append(f"block {bid}: run ID {r}: {where}")
        for p, sha in info["data"]:
            f = root / p
            if not f.is_file():
                fails.append(f"block {bid}: the data file {p} is missing.")
            elif S.sha256_file(f) != sha:
                fails.append(f"block {bid}: the sha256 of {p} is not the one in the begin line.")
            elif tracked is not None and p not in tracked:
                fails.append(f"block {bid}: the data file {p} is not in git.")
        for status, msg in S.value_checks(bid, body, root):
            if status == "ok":
                rep["n_ok"] += 1
            elif status == "fail":
                rep["n_fail"] += 1
                fails.append(f"block {bid}: {msg}")
            else:
                rep["n_unchecked"] += 1
                rep["unchecked"].append(msg)
        rep["blocks"].append(bl)
    ids = sorted(p.stem for p in (root / S.RESULTS_DIR).glob("*.md"))
    for i in ids:
        if i not in seen:
            fails.append(f"docs/results/{i}.md has no block in {S.RESULTS_MD}.")
    try:
        fresh = M.build(root, use_git=use_git)
        if fresh != text:
            a, b = text.split("\n"), fresh.split("\n")
            k = next((n for n in range(min(len(a), len(b))) if a[n] != b[n]), min(len(a), len(b)))
            fails.append(f"{S.RESULTS_MD} is not what scripts/make_results.py makes now (first difference at line {k + 1}).")
    except S.Stop as e:
        fails.append(f"scripts/make_results.py stops: {e}")
    rep.update({"pass": not fails, "fails": fails, "notes": notes, "n_blocks": len(blocks),
                "results_md_sha256": S.sha256_file(target)})
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--json", default=None, help="write the record to this path")
    ap.add_argument("--no-git", action="store_true")
    a = ap.parse_args(argv)
    rep = trace(a.root, use_git=not a.no_git)
    for b in rep["blocks"]:
        print(f"  {b['id']:<12} runs {len(b['runs']):>3}  data {len(b['data']):>2}")
    for n in rep["notes"]:
        print(f"note: {n}")
    print(f"per-run numbers read again: {rep['n_ok']} equal, {rep['n_fail']} differ, {rep['n_unchecked']} not checked (key missing in the run file).")
    for u in rep["unchecked"][:20]:
        print(f"  not checked: {u}")
    if len(rep["unchecked"]) > 20:
        print(f"  ... and {len(rep['unchecked']) - 20} more")
    for f in rep["fails"]:
        print(f"FAIL: {f}")
    print("G11.1 " + ("PASS" if rep["pass"] else "FAIL") + f": {rep.get('n_blocks', 0)} blocks, {len(rep['fails'])} problems.")
    if a.json:
        keep = {k: rep[k] for k in ("pass", "n_blocks", "n_ok", "n_fail", "n_unchecked", "fails", "notes", "results_md_sha256") if k in rep}
        keep["schema"] = "p11_trace/1"
        keep["decision"] = "DEC-89"
        keep["blocks"] = [{"id": b["id"], "source": b["source"], "n_runs": len(b["runs"]), "n_data": len(b["data"])} for b in rep["blocks"]]
        Path(a.json).write_text(json.dumps(keep, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
