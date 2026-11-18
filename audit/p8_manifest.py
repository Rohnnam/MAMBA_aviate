"""The weights manifest of P8a (PLAN, P8a lock list: "the P8a weights manifest"; DEC-63). NumPy-free, torch-free.

    python -m audit.p8_manifest            # writes docs/results/P8a_weights.sha256
    python -m audit.p8_manifest --check    # makes it again and compares it with the file on disk (exit 0 equal, 1 not)

One line per model that the P8a numbers come from, "sha256  runs/<run id>/best.pt" (two spaces, as sha256sum prints it):
  the 4 F* runs of DEV folds 0 to 3 (seed 0): the out-of-fold file of P8.1;
  the 4 control runs (P8.2, P8.3);
  the 7 suite runs (P8.9).
The hash is also compared with the one in the record that was made from the same weights (docs/results/P8_oof.json, P8B_controls.json, P8C_suite.json).
A difference means that the weights file is not the one the record was made from: exit 1, nothing is written.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from audit.p8_model import fstar_spec, run_id, sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = "docs/results/P8a_weights.sha256"
OOF = "docs/results/P8_oof.json"
CONTROLS = "docs/results/P8B_controls.json"
SUITE = "docs/results/P8C_suite.json"


def _load(root, rel):
    p = Path(root) / rel
    if not p.is_file():
        raise FileNotFoundError(f"{rel} is missing")
    return json.loads(p.read_text(encoding="utf-8"))


def entries(root):
    """[(group, run id, hash recorded earlier or None)] in the order of the manifest."""
    root = Path(root)
    spec = fstar_spec(root)
    oof = _load(root, OOF)
    ctl = _load(root, CONTROLS)
    suite = _load(root, SUITE)
    out = []
    by_fold = {int(r["fold"]): r.get("best_pt_sha256") for r in oof["per_fold"]}
    for k in range(4):
        if k not in by_fold:
            raise ValueError(f"{OOF} has no record of fold {k}")
        out.append(("F*", run_id(spec, k), by_fold[k]))
    for r in ctl["runs"]:
        out.append(("control", r["run_id"], r.get("best_pt_sha256")))
    for name, d in suite["detail"].items():
        out.append(("suite", d["run"], d.get("best_pt_sha256")))
    if len(out) != 15:
        raise ValueError(f"expected 15 models (4 F*, 4 controls, 7 suite), found {len(out)}")
    if len({e[1] for e in out}) != 15:
        raise ValueError("a run id appears twice")
    return out


def build(root=ROOT):
    """(text of the manifest, list of problems)."""
    root = Path(root)
    lines, problems = [], []
    for group, rid, recorded in entries(root):
        p = root / "runs" / rid / "best.pt"
        if not p.is_file():
            problems.append(f"{group} {rid}: best.pt is missing")
            continue
        h = sha256_file(p)
        if recorded is None:
            problems.append(f"{group} {rid}: the record has no best.pt hash to compare with")
        elif recorded != h:
            problems.append(f"{group} {rid}: best.pt sha256 {h[:12]} differs from the record ({str(recorded)[:12]})")
        lines.append(f"{h}  runs/{rid}/best.pt")
    return "\n".join(lines) + "\n", problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.root)
    try:
        text, problems = build(root)
    except (OSError, ValueError, KeyError) as e:
        print(f"STOP: {e}")
        return 2
    if problems:
        for p in problems:
            print(f"STOP: {p}")
        return 1
    out = root / OUT
    if a.check:
        same = out.is_file() and out.read_text(encoding="utf-8") == text
        print(f"weights manifest {'equals' if same else 'DIFFERS from or is missing as'} {OUT}")
        return 0 if same else 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {OUT}: {len(text.splitlines())} models (4 F*, 4 controls, 7 suite); every hash equals the one in its record")
    return 0


if __name__ == "__main__":
    sys.exit(main())
