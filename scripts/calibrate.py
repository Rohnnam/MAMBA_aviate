#!/usr/bin/env python
"""P8.12, P8.13. Choose the five thresholds of Table P8-A on the induced-failure instances. NumPy-free. DEC-59 (h).

Input   docs/results/P8_instances.json   {"schema": "p8_instances/1", "instances": [{id, included, expected, z, r_eff, loudness,
                                          mp_drop, n_before, m, ...}, ...]}   (P8.11; written by audit/p8_instances.py)
Output  configs/audit_thresholds.yaml    the selected thresholds (P8.13)
        docs/results/P8_calibration.json  the score of every combination of the grid (the record)

Rule (PLAN P8.12), nothing else:
  1. every combination of Z_GRID x REFF_GRID x LOUD_GRID x DELTA_GRID x TAU_GRID, in that order (Z is the outermost loop);
  2. the verdict of an included instance = the status of Table P8-A with that combination;
  3. score = sum over included instances: +1 verdict equals expected, -1 verdict is another status than expected and not
     INCONCLUSIVE, 0 INCONCLUSIVE;
  4. take the maximum score; on a tie the combination with more INCONCLUSIVE verdicts; on a tie the first in grid order.
FB8.1: fewer than 2 included instances: no calibration. The file holds DEFAULT_THRESHOLDS, calibrated: false, claim3: NOT SUPPORTED.

`--check` makes the output again from the input and compares it with the file on disk (G8.6). Exit 0 if equal, 1 if not, 2 on an error.

`--grids FILE` (DEC-63) widens the grids of the PLAN with a file of schema p8_grids/1. A grid in the file must be strictly ascending and must contain every value of the
PLAN grid (a grid can only grow); the rule above and the grid order (Z outermost, TAU fastest) do not change. Without `--grids` the output is exactly that of the PLAN grids.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit import p8_constants as pc  # noqa: E402
from audit import status as st  # noqa: E402

MIN_INCLUDED = 2  # FB8.1


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def verdict(inst, th, c):
    return st.table_p8a(
        inst["z"], inst["mp_drop"], inst["r_eff"], inst["loudness"], inst["n_before"], inst["m"], th, c["MIN_CLASS_FLIGHTS"], c["ATTR_BAND"]
    )["status"]


def score_of(instances, th, c):
    """(score, n_inconclusive, n_correct, n_wrong, verdicts)"""
    score = inc = ok = bad = 0
    verdicts = []
    for inst in instances:
        v = verdict(inst, th, c)
        verdicts.append(v)
        if v == st.INCONCLUSIVE:
            inc += 1
        elif v == inst["expected"]:
            score += 1
            ok += 1
        else:
            score -= 1
            bad += 1
    return score, inc, ok, bad, verdicts


def grid(c):
    """The combinations in grid order as dicts of the five thresholds."""
    for z, r, l, d, t in itertools.product(*(c[k] for k in pc.GRID_KEYS)):
        yield dict(zip(pc.THRESHOLD_KEYS, (z, r, l, d, t)))


GRIDS_SCHEMA = "p8_grids/1"


def load_grids(path, c):
    """DEC-63. The PLAN constants `c` with some grids widened by the file `path`. Returns (c2, info). ValueError on anything that is not a widening."""
    import yaml

    p = Path(path)
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(d, dict) or d.get("schema") != GRIDS_SCHEMA:
        raise ValueError(f"{p}: not a {GRIDS_SCHEMA} file")
    label = d.get("label")
    if not isinstance(label, str) or not label:
        raise ValueError(f"{p}: label is missing")
    c2 = dict(c)
    widened = {}
    for k in pc.GRID_KEYS:
        if k not in d:
            continue
        g = d[k]
        if not isinstance(g, list) or not g or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in g):
            raise ValueError(f"{p}: {k} must be a list of numbers")
        if any(b <= a for a, b in zip(g, g[1:])):
            raise ValueError(f"{p}: {k} must be strictly ascending")
        missing = [v for v in c[k] if v not in g]
        if missing:
            raise ValueError(f"{p}: {k} must contain every value of the PLAN grid; missing {missing}")
        c2[k] = list(g)
        widened[k] = list(g)
    unknown = sorted(set(d) - set(pc.GRID_KEYS) - {"schema", "label", "decision", "rule"})
    if unknown:
        raise ValueError(f"{p}: unknown keys {unknown}")
    if not widened:
        raise ValueError(f"{p}: no grid in the file")
    return c2, {"label": label, "file": p.name, "sha256": sha256_file(p), "grids": widened}


def calibrate(instances, c):
    """Returns (selected thresholds dict, table of all combinations, calibrated flag, included instances)."""
    inc = [i for i in instances if i.get("included")]
    for i in inc:
        if i["expected"] not in (st.VALIDATED, st.CONTEXT_DRIVEN):
            raise ValueError(f"instance {i.get('id')}: expected must be VALIDATED or CONTEXT-DRIVEN")
    if len(inc) < MIN_INCLUDED:
        return dict(c["DEFAULT_THRESHOLDS"]), [], False, inc
    table = []
    best = None
    for idx, th in enumerate(grid(c)):
        score, n_inc, ok, bad, _ = score_of(inc, th, c)
        table.append({"index": idx, **th, "score": score, "n_inconclusive": n_inc, "n_correct": ok, "n_wrong": bad})
        key = (score, n_inc)
        if best is None or key > best[0]:  # strict: the first in grid order wins a full tie
            best = (key, idx, th)
    return dict(best[2]), table, True, inc


def yaml_text(th, calibrated, n_included, ids, score, n_inc, src_sha, grids=None):
    def num(v):
        return repr(float(v)) if isinstance(v, float) else str(v)

    lines = [
        "# configs/audit_thresholds.yaml. Written by scripts/calibrate.py (P8.13). Do not edit by hand.",
        "schema: audit_thresholds/1",
        f"calibrated: {'true' if calibrated else 'false'}",
    ]
    for k in pc.THRESHOLD_KEYS:
        lines.append(f"{k}: {num(th[k])}")
    lines.append(f"n_included: {n_included}")
    lines.append("included_ids: [" + ", ".join(ids) + "]")
    lines.append(f"score: {score}")
    lines.append(f"n_inconclusive: {n_inc}")
    lines.append(f"instances_sha256: {src_sha}")
    if grids is not None:
        lines.append(f"grids: {grids['label']}   # DEC-63: widened grids of {grids['file']}")
        lines.append(f"grids_sha256: {grids['sha256']}")
    if not calibrated:
        lines.append("claim3: NOT SUPPORTED   # FB8.1: fewer than 2 included instances, DEFAULT_THRESHOLDS, uncalibrated")
    return "\n".join(lines) + "\n"


def build(instances_path, c, grids=None):
    data = json.loads(Path(instances_path).read_text(encoding="utf-8"))
    if data.get("schema") != "p8_instances/1":
        raise ValueError(f"{instances_path}: schema is {data.get('schema')!r}, expected 'p8_instances/1'")
    th, table, calibrated, inc = calibrate(data["instances"], c)
    if calibrated:
        score, n_inc, _, _, _ = score_of(inc, th, c)
    else:
        score, n_inc = 0, 0
    text = yaml_text(th, calibrated, len(inc), [i["id"] for i in inc], score, n_inc, sha256_file(instances_path), grids)
    record = {
        "schema": "p8_calibration/1",
        "instances_sha256": sha256_file(instances_path),
        "calibrated": calibrated,
        "selected": th,
        "n_included": len(inc),
        "included_ids": [i["id"] for i in inc],
        "excluded_ids": [i["id"] for i in data["instances"] if not i.get("included")],
        "score": score,
        "n_inconclusive": n_inc,
        "n_combinations": len(table),
        "table": table,
    }
    if grids is not None:
        record["grids"] = grids
    return text, record


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--instances", default=str(ROOT / "docs" / "results" / "P8_instances.json"))
    ap.add_argument("--out", default=str(ROOT / "configs" / "audit_thresholds.yaml"))
    ap.add_argument("--record", default=str(ROOT / "docs" / "results" / "P8_calibration.json"))
    ap.add_argument("--constants", default=None)
    ap.add_argument("--grids", default=None, help="DEC-63: a p8_grids/1 file that widens the grids of the PLAN")
    ap.add_argument("--check", action="store_true", help="G8.6: make the output again and compare it with the file on disk")
    a = ap.parse_args(argv)
    try:
        c = pc.constants(a.constants)
        info = None
        if a.grids:
            c, info = load_grids(a.grids, c)
        text, record = build(a.instances, c, info)
    except (OSError, ValueError, KeyError) as e:
        print(f"STOP: {e}")
        return 2
    rec_text = json.dumps(record, indent=1) + "\n"
    out, rec = Path(a.out), Path(a.record)
    if a.check:
        if not out.is_file() or not rec.is_file():
            print("G8.6 FAIL: the thresholds file or the calibration record is missing.")
            return 1
        same = out.read_text(encoding="utf-8") == text and rec.read_text(encoding="utf-8") == rec_text
        print("G8.6 " + ("PASS" if same else "FAIL") + f": calibrate.py output {'equals' if same else 'differs from'} {out.name} and {rec.name}.")
        return 0 if same else 1
    out.parent.mkdir(parents=True, exist_ok=True)
    rec.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    rec.write_text(rec_text, encoding="utf-8")
    t = record["selected"]
    print(f"grids: {record['grids']['label'] if 'grids' in record else 'the PLAN grids'}  ({record['n_combinations']} combinations)")
    print(f"calibrated={record['calibrated']}  included={record['n_included']}  score={record['score']}  inconclusive={record['n_inconclusive']}")
    print("thresholds: " + "  ".join(f"{k}={t[k]}" for k in pc.THRESHOLD_KEYS))
    print(f"wrote {out} and {rec}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
