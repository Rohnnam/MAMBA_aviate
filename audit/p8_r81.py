"""R8.1. The record of the calibration on the induced-failure suite (PLAN R8.1, DEC-63). NumPy-free.

    python -m audit.p8_r81        # reads the three files below, writes docs/results/R8_1.json and docs/results/R8_1.md

Input   docs/results/P8_instances.json            the 7 instances (P8.10 and P8.11)
        docs/results/P8_calibration_aswritten.json   scripts/calibrate.py on the grids of the PLAN (324 combinations)
        docs/results/P8_calibration.json              scripts/calibrate.py --grids configs/p8_grids_widened.yaml (5616 combinations); the thresholds of the lock

For each of the two calibrations (the second one is the one that is locked):
  - the included and the excluded instances (the excluded ones with their removal-test numbers);
  - the verdict of every included instance with the selected thresholds, and the confusion matrix expected x verdict;
  - recall on the shortcut instances = (shortcut instances with the verdict CONTEXT-DRIVEN) / (included shortcut instances). INCONCLUSIVE is not a hit and is counted on its own.
    A shortcut instance is one whose expected verdict is CONTEXT-DRIVEN (F5a, F5b, F5c, F6);
  - false-alarm rate on the genuine instances = (genuine instances with the verdict CONTEXT-DRIVEN) / (included genuine instances). A genuine instance is one whose expected
    verdict is VALIDATED (F7a, F7b, F7c). INCONCLUSIVE is not a false alarm and is counted on its own;
  - how arbitrary the choice is: the number of combinations with the same (score, number of INCONCLUSIVE) as the selected one, and the lowest and highest value of each threshold among them.
No number here is a gate (D13). F8 (the clean F* run) is not part of the calibration; it is audited in P8b.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from audit import p8_constants as pc
from audit import status as st

ROOT = Path(__file__).resolve().parents[1]
INSTANCES = "docs/results/P8_instances.json"
ASWRITTEN = "docs/results/P8_calibration_aswritten.json"
WIDENED = "docs/results/P8_calibration.json"
OUT_JSON = "docs/results/R8_1.json"
OUT_MD = "docs/results/R8_1.md"
SCHEMA = "p8_r81/1"
VERDICTS = [st.VALIDATED, st.CONTEXT_DRIVEN, st.INCONCLUSIVE]


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def verdict_of(inst, th, c):
    return st.table_p8a(inst["z"], inst["mp_drop"], inst["r_eff"], inst["loudness"], inst["n_before"], inst["m"], th, c["MIN_CLASS_FLIGHTS"], c["ATTR_BAND"])


def tied_best(record):
    """The combinations with the same (score, n_inconclusive) as the selected one, and the lowest and highest value of each threshold among them."""
    tab = record.get("table") or []
    if not tab:
        return {"n_tied": 0, "range": {}}
    sel_key = None
    for r in tab:
        if all(r[k] == record["selected"][k] for k in pc.THRESHOLD_KEYS):
            sel_key = (r["score"], r["n_inconclusive"])
            break
    if sel_key is None:
        raise ValueError("the selected thresholds are not in the table of the record")
    tied = [r for r in tab if (r["score"], r["n_inconclusive"]) == sel_key]
    return {"n_tied": len(tied), "range": {k: [min(r[k] for r in tied), max(r[k] for r in tied)] for k in pc.THRESHOLD_KEYS}}


def summarize(label, record, instances, c):
    """The R8.1 block of one calibration."""
    inc = [i for i in instances if i.get("included")]
    exc = [i for i in instances if not i.get("included")]
    sel = record["selected"]
    rows = []
    for i in inc:
        r = verdict_of(i, sel, c)
        rows.append({"id": i["id"], "expected": i["expected"], "verdict": r["status"], "class_audit": r["class_audit"], "step": r["step"],
                     "z": i["z"], "r_eff": i["r_eff"], "loudness": i["loudness"], "mp_drop": i["mp_drop"], "n_before": i["n_before"], "m": i["m"]})
    conf = {e: {v: 0 for v in VERDICTS} for e in (st.CONTEXT_DRIVEN, st.VALIDATED)}
    for r in rows:
        conf[r["expected"]][r["verdict"]] += 1
    sc = [r for r in rows if r["expected"] == st.CONTEXT_DRIVEN]
    ge = [r for r in rows if r["expected"] == st.VALIDATED]

    def rate(a, b):
        return (a / b) if b else None

    out = {
        "label": label, "calibrated": bool(record["calibrated"]), "selected": sel, "score": record["score"], "n_inconclusive": record["n_inconclusive"],
        "n_combinations": record["n_combinations"], "instances": rows, "confusion": conf,
        "shortcut": {"n": len(sc), "hit": sum(r["verdict"] == st.CONTEXT_DRIVEN for r in sc), "abstained": sum(r["verdict"] == st.INCONCLUSIVE for r in sc),
                     "called_validated": sum(r["verdict"] == st.VALIDATED for r in sc)},
        "genuine": {"n": len(ge), "false_alarm": sum(r["verdict"] == st.CONTEXT_DRIVEN for r in ge), "abstained": sum(r["verdict"] == st.INCONCLUSIVE for r in ge),
                    "called_validated": sum(r["verdict"] == st.VALIDATED for r in ge)},
        "excluded": [{"id": i["id"], "expected": i.get("expected"), "drop": i.get("drop"), "reason": i.get("reason")} for i in exc],
        "arbitrariness": tied_best(record),
    }
    out["recall_shortcut"] = rate(out["shortcut"]["hit"], len(sc))
    out["false_alarm_rate_genuine"] = rate(out["genuine"]["false_alarm"], len(ge))
    if "grids" in record:
        out["grids"] = record["grids"]
    return out


def build(root=ROOT):
    root = Path(root)
    c = pc.constants()
    inst_path, a_path, w_path = root / INSTANCES, root / ASWRITTEN, root / WIDENED
    for p in (inst_path, a_path, w_path):
        if not p.is_file():
            raise FileNotFoundError(f"{p} is missing")
    data = json.loads(inst_path.read_text(encoding="utf-8"))
    if data.get("schema") != "p8_instances/1":
        raise ValueError(f"{INSTANCES}: schema is {data.get('schema')!r}")
    a = json.loads(a_path.read_text(encoding="utf-8"))
    w = json.loads(w_path.read_text(encoding="utf-8"))
    ish = sha256_file(inst_path)
    for name, rec in (("as written", a), ("widened", w)):
        if rec.get("schema") != "p8_calibration/1":
            raise ValueError(f"the {name} record has schema {rec.get('schema')!r}")
        if rec.get("instances_sha256") != ish:
            raise ValueError(f"the {name} record was made from other instances (sha256 differs from {INSTANCES})")
    if "grids" in a or "grids" not in w:
        raise ValueError("the as-written record must have the grids of the PLAN and the widened one must name its grids file")
    return {
        "schema": SCHEMA, "instances_sha256": ish, "n_instances": len(data["instances"]),
        "as_written": summarize("as written (the grids of the PLAN)", a, data["instances"], c),
        "widened": summarize("widened grids (DEC-63), the thresholds of the lock", w, data["instances"], c),
        "note": "F8 is not part of the calibration. No number here is a gate (D13). The widened grids were chosen after the instance statistics were known (DEC-63).",
    }


def _f(v, nd=4):
    return "-" if v is None else (f"{v:.{nd}g}" if isinstance(v, float) else str(v))


def block_md(b):
    th = b["selected"]
    L = [f"### {b['label']}", "",
         f"{b['n_combinations']} combinations. Selected: " + ", ".join(f"{k} = {th[k]}" for k in pc.THRESHOLD_KEYS) + f". Score {b['score']}, {b['n_inconclusive']} INCONCLUSIVE.",
         f"Combinations with the same (score, INCONCLUSIVE count) as the selected one: {b['arbitrariness']['n_tied']}"
         + ("; range of each threshold among them: " + ", ".join(f"{k} {v[0]} to {v[1]}" for k, v in b["arbitrariness"]["range"].items()) if b["arbitrariness"]["range"] else "") + ".", "",
         "| instance | expected | verdict | step | z | R_eff | loudness | matched-pair drop | m |", "|---|---|---|---|---|---|---|---|---|"]
    for r in b["instances"]:
        L.append(f"| {r['id']} | {r['expected']} | {r['verdict']} | {r['step']} | {_f(r['z'])} | {_f(r['r_eff'])} | {_f(r['loudness'])} | {_f(r['mp_drop'])} | {_f(r['m'])} |")
    L += ["", "Confusion matrix (rows: expected, columns: verdict):", "", "| expected | VALIDATED | CONTEXT-DRIVEN | INCONCLUSIVE |", "|---|---|---|---|"]
    for e in (st.CONTEXT_DRIVEN, st.VALIDATED):
        L.append(f"| {e} | " + " | ".join(str(b["confusion"][e][v]) for v in VERDICTS) + " |")
    s, g = b["shortcut"], b["genuine"]
    L += ["", f"Recall on the shortcut instances: {s['hit']} of {s['n']} ({_f(b['recall_shortcut'])}); abstained {s['abstained']}; missed (called VALIDATED) {s['called_validated']}.",
          f"False-alarm rate on the genuine instances: {g['false_alarm']} of {g['n']} ({_f(b['false_alarm_rate_genuine'])}); abstained {g['abstained']}; correctly called VALIDATED {g['called_validated']}.", ""]
    if b["excluded"]:
        L.append("Excluded: " + "; ".join(f"{e['id']} (drop {_f(e['drop'])}: {e['reason']})" for e in b["excluded"]) + ".")
        L.append("")
    return L


def to_markdown(rec):
    L = ["# R8.1. Calibration on the induced-failure suite", "", f"Instances file sha256 {rec['instances_sha256']}. {rec['n_instances']} instances.", "",
         "Two calibrations of the same 7 instances with the same rule (PLAN P8.12). The first uses the grids of the PLAN as written; the second widens the z and the loudness grids (DEC-63) and is the one that is locked.", ""]
    L += block_md(rec["as_written"]) + block_md(rec["widened"])
    L += [rec["note"], ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(ROOT))
    a = ap.parse_args(argv)
    try:
        rec = build(a.root)
    except (OSError, ValueError, KeyError) as e:
        print(f"STOP: {e}")
        return 2
    root = Path(a.root)
    (root / OUT_JSON).write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    (root / OUT_MD).write_text(to_markdown(rec), encoding="utf-8")
    for k in ("as_written", "widened"):
        b = rec[k]
        print(f"{b['label']}: score {b['score']}, recall on shortcut instances {b['shortcut']['hit']} of {b['shortcut']['n']}, "
              f"false alarms on genuine instances {b['genuine']['false_alarm']} of {b['genuine']['n']}, abstained {b['shortcut']['abstained'] + b['genuine']['abstained']} of {len(b['instances'])}")
    print(f"wrote {OUT_JSON} and {OUT_MD}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
