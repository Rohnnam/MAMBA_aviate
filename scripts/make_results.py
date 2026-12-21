#!/usr/bin/env python
"""P11.2 (DEC-89). Writes docs/results.md: every table of docs/results/*.md, each file copied byte for byte into one block, with the run IDs and data files that its numbers depend on.
No number is typed or recomputed here. Run in the repository root:

    python scripts/make_results.py            write docs/results.md
    python scripts/make_results.py --check    stop (exit 1) if docs/results.md is not what this script makes now

Then: python scripts/trace_results.py (G11.1). Exit codes: 0 ok, 1 a stop.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p11_results_spec as S  # noqa: E402

TITLE = {
    "R0.1": "R0.1 loss difference of two runs", "R1": "R1 benchmark subset and splits", "R2": "R2 loader throughput and phase review",
    "B1": "B1 first baselines (P3)", "P3_verify": "P3 verification", "E1": "E1 ablation and final model (P5)", "E2": "E2 N-CMAPSS RUL (P5)",
    "E3": "E3 stream benchmark (P5)", "PB_checks": "PB checks: G6.1 and G6.2", "PB0": "PB0 representations", "PB1": "PB1 probe bench and Rule C1",
    "PB2": "PB2 causal check", "PB3": "PB3 within-flight and between-flight variance", "PB4": "PB4 Rule C1", "P7_checks": "P7 checks G7.1 and G7.2",
    "P7_runs": "P7 runs and extraction", "ER1": "ER1 collateral erasure", "R8_1": "R8.1 calibration on the induced-failure suite",
    "AU1": "AU1 clean audit", "G1": "G1 grounding (P9)", "P11_holdout": "P11.1 HOLDOUT evaluation",
}

HEAD = """# FleetState v1: results

Made by `python scripts/make_results.py` (P11.2, DEC-89). Do not edit by hand. `python scripts/trace_results.py` checks this file (G11.1).

How this file is made:

- Every block below is one file of `docs/results/` copied byte for byte. No number was typed or recomputed. The first line of a block says which file, with its sha256.
- The same line lists the run IDs that the numbers of the block depend on and the data files that they were computed from, with their sha256. A run ID is a folder `runs/<id>/` that has a metrics file in git. Three run IDs have a record file instead (see below).
- `scripts/trace_results.py` reads the blocks again. It checks that each block equals its source, that each run ID has its metrics file, that each data file has its sha256, and that the numbers in the run tables of B1, E1, E2, P7 and PB0 equal the numbers in the metrics file of that run. The numbers of the other tables (PB1, ER1, AU1, G1, the HOLDOUT) are not recomputed by it. They are traced to the block, the run IDs and the data files that made them.
- Tables of data only (R1, R2, E3, PB checks) have no trained run. They list the data file.
- Every block keeps its own notes. Read them with the numbers. The HOLDOUT block is one run on one seed with no spread.

Record files that stand for a run ID: {records}.
"""


def build(root=".", use_git=True) -> str:
    root = Path(root)
    rdir = root / S.RESULTS_DIR
    if not rdir.is_dir():
        raise S.Stop(f"{S.RESULTS_DIR} is missing.")
    ids = sorted(p.stem for p in rdir.glob("*.md"))
    ordered = [i for i in S.ORDER if i in ids] + [i for i in ids if i not in S.ORDER]
    missing = [i for i in S.ORDER if i not in ids]
    if missing:
        raise S.Stop(f"docs/results/ has no file for: {', '.join(missing)}.")
    tracked = S.git_tracked(root) if use_git else None
    names = S.candidate_run_ids(root, tracked)
    out, index, blocks, problems = [], [], [], []
    for bid in ordered:
        src = rdir / f"{bid}.md"
        body = S.body_of(src)
        runs, data = S.block_deps(bid, body, root, names)
        if not runs and not data:
            problems.append(f"block {bid}: the text names no run ID and no run or data file is listed for it (scripts/p11_results_spec.py).")
            continue
        dd = []
        for d in data:
            if not (root / d).is_file():
                problems.append(f"block {bid}: the data file {d} is missing.")
                continue
            dd.append((d, S.sha256_file(root / d)))
        rel = f"{S.RESULTS_DIR}/{bid}.md"
        blocks.append("\n".join([S.begin_line(bid, rel, S.sha256_file(src), runs, dd), body.rstrip("\n"), S.end_line(bid)]))
        index.append(f"| {bid} | {TITLE.get(bid, bid)} | `{rel}` | {len(runs)} | {len(dd)} |")
    if problems:
        raise S.Stop("\n  ".join(problems))
    recs = "; ".join(f"`{k}` is `{v[0]}`" for k, v in sorted(S.RECORD_FILES.items()))
    out.append(HEAD.format(records=recs))
    out.append("## Blocks\n\n| Block | Content | Source | Run IDs | Data files |\n|---|---|---|---|---|\n" + "\n".join(index) + "\n")
    out.append("\n\n".join(blocks) + "\n")
    app = ["## Appendix: the other record files of docs/results/\n",
           "Machine-readable records, with their sha256 as the files were when this file was made. `P11_trace.json` and `P11_claims.json` are made after this file and are not listed.\n",
           "| File | Bytes | sha256 |", "|---|---|---|"]
    for p in sorted(rdir.iterdir()):
        if p.is_file() and p.suffix != ".md" and p.name not in S.APPENDIX_SKIP:
            app.append(f"| `{S.RESULTS_DIR}/{p.name}` | {p.stat().st_size} | `{S.sha256_file(p)}` |")
    out.append("\n".join(app) + "\n")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.root)
    try:
        text = build(root)
    except S.Stop as e:
        print(f"STOP: {e}")
        return 1
    target = root / S.RESULTS_MD
    if a.check:
        if not target.is_file():
            print(f"STOP: {S.RESULTS_MD} does not exist.")
            return 1
        if target.read_text(encoding="utf-8") != text:
            print(f"STOP: {S.RESULTS_MD} is not what scripts/make_results.py makes now.")
            return 1
        print(f"{S.RESULTS_MD} is what scripts/make_results.py makes now.")
        return 0
    target.write_text(text, encoding="utf-8")
    n = text.count("<!-- begin block")
    print(f"{S.RESULTS_MD}: {n} blocks, {len(text.splitlines())} lines.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
