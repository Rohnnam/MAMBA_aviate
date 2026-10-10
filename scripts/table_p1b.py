#!/usr/bin/env python
"""P1.15. Apply Table P1-B (PLAN) to the N-CMAPSS release and select the primary subset.

Table P1-B:
  1. For each subset in SUBSET_ORDER, find the varying theta components: variance over dev cycles > THETA_VAR_MIN.
  2. For each varying component, ratio = Var(theta_tilde) / Var(theta) on dev units. Use audit/residualize.py.
  3. Select the first subset where one or more ratios are >= THETA_VAR_RATIO_MIN.
  4. If no subset agrees with step 3, select DS02. Record "low theta_tilde variance".

Reads   dev arrays only: A_dev, W_dev, T_dev, and the A_var, W_var, T_var names (PLAN R15: no EVAL array is read).
        configs/plan_constants.yaml, data/raw/ncmapss.sha256, docs/inspect_ncmapss.json (P1.6)
Writes  docs/table_p1b.json
Then    "decide" appends the decision record (PLAN 5.5) to docs/decisions.md.

One row = one cycle of one unit (dev units only). The script builds these columns for each row:
  theta  the mean of the rows of the cycle, for each varying component (the same value as in P1.6)
  c      the cycle number
  Fc     the flight class (the script stops if Fc changes inside a cycle)
  W      the W_SUMMARIES of the cycle: the mean or the maximum of the rows of the cycle, for alt, Mach, TRA, T2
The residualizer is fitted on all dev cycles of the subset. theta_tilde is its residual on the same cycles.
Var is the population variance (ddof 0) over these cycles. The ratio is therefore an in-sample value.

The walk goes through SUBSET_ORDER and stops at the first subset that agrees with step 3. Later subsets are not read.
The entry "DS08" in SUBSET_ORDER stands for DS08a, DS08c, and DS08d in this release (there is no DS08b, and DS08d
cannot be opened by HDF5, DEC-07). The PLAN does not say which one to use. If the walk reaches this entry, the script
stops and the user decides.

A file that is not in --raw-dir is unpacked from --zip, checked against the checksum list, read, and, with
--drop-extracted, removed again. Only files that this run unpacked are removed.

Run from the repository root:

    python scripts/table_p1b.py run --zip "<...>/data_set.zip" --drop-extracted
    python scripts/table_p1b.py decide --commit <hash of the commit that holds this script and docs/table_p1b.json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import inspect_ncmapss as ins  # noqa: E402
import ncmapss_checksums as cks  # noqa: E402
from audit.residualize import SPLINE_KNOTS, W_SUMMARIES, Residualizer, variance_ratio  # noqa: E402

die = ins.die
SUMMARY_RE = re.compile(r"^([a-z0-9]+)_(mean|max)$")
RATIO_REL_TOL = 1e-9
METHOD = (
    "One row per (unit, cycle) of the dev units. theta = mean of the rows of the cycle. c = cycle number. Fc = flight class. "
    "W = W_SUMMARIES of the cycle (mean or maximum of the rows). The residualizer (audit/residualize.py) is fitted on all dev cycles "
    "of the subset and theta_tilde is its residual on the same cycles. ratio = Var(theta_tilde) / Var(theta), population variance. "
    "Only the varying components (variance over dev cycles > THETA_VAR_MIN) get a ratio."
)


def constants(path=ROOT / "configs" / "plan_constants.yaml"):
    pb = yaml.safe_load(Path(path).read_text())["probe_bench"]
    return {
        "THETA_VAR_MIN": float(pb["THETA_VAR_MIN"]),
        "THETA_VAR_RATIO_MIN": float(pb["THETA_VAR_RATIO_MIN"]),
        "SUBSET_ORDER": [str(s) for s in pb["SUBSET_ORDER"]],
        "W_SUMMARIES": [str(s) for s in pb["W_SUMMARIES"]],
        "SPLINE_KNOTS": int(pb["SPLINE_KNOTS"]),
    }


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------- one row per cycle


def summary_spec(names, w_names):
    """[(summary name, column of W, 'mean' or 'max')]. A summary name is <W name in lower case>_<mean or max>."""
    lower = {n.lower(): i for i, n in enumerate(w_names)}
    spec = []
    for s in names:
        m = SUMMARY_RE.match(s)
        if not m or m.group(1) not in lower:
            die(f"W summary {s!r} does not match the W names {w_names}. Expected <name in lower case>_mean or _max")
        spec.append((s, lower[m.group(1)], m.group(2)))
    return spec


def cycle_table(a, t, w, spec):
    """One row per (unit, cycle), sorted by unit and then cycle."""
    unit = ins.int_valued(a[:, 0], "A unit")
    cyc = ins.int_valued(a[:, 1], "A cycle")
    fc = ins.int_valued(a[:, 2], "A Fc")
    if cyc.max() >= ins.MAX_CYCLE or cyc.min() < 0:
        die("cycle numbers are outside 0 to 999999")
    key = unit * ins.MAX_CYCLE + cyc
    uniq, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    fc_cycle = np.bincount(inv, weights=fc.astype(float)) / counts
    if not np.array_equal(fc_cycle[inv], fc.astype(float)):
        die("Fc changes inside a cycle")
    theta = np.column_stack([np.bincount(inv, weights=t[:, j]) / counts for j in range(t.shape[1])])
    order = np.argsort(inv, kind="stable")
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    cols = []
    for _, col, how in spec:
        if how == "mean":
            cols.append(np.bincount(inv, weights=w[:, col]) / counts)
        else:
            cols.append(np.maximum.reduceat(w[order, col], starts))
    return {
        "unit": uniq // ins.MAX_CYCLE,
        "c": (uniq % ins.MAX_CYCLE).astype(float),
        "fc": fc_cycle.astype(np.int64),
        "theta": theta,
        "wsum": np.column_stack(cols),
    }


# ---------------------------------------------------------------------------------------------- one subset


def read_dev(path):
    """Open one file and read the dev arrays and the variable names. Nothing else is read."""
    try:
        f = h5py.File(path, "r")
    except OSError as exc:
        die(f"HDF5 cannot open {path}: {exc}")
    with f:
        names = {}
        for k in ("W", "T", "A"):
            if f"{k}_var" not in f:
                die(f"{path}: no {k}_var")
            names[k] = ins.as_text(f[f"{k}_var"])
        if names["A"] != ins.A_NAMES:
            die(f"{path}: A_var is {names['A']}, expected {ins.A_NAMES}")
        a = np.asarray(f["A_dev"][()], dtype=float)
        t = np.asarray(f["T_dev"][()], dtype=float)
        w = np.asarray(f["W_dev"][()], dtype=float)
    if a.ndim != 2 or a.shape[1] != 4:
        die(f"{path}: A_dev has shape {a.shape}")
    if t.shape != (a.shape[0], len(names["T"])) or w.shape != (a.shape[0], len(names["W"])):
        die(f"{path}: T_dev has shape {t.shape} and W_dev has shape {w.shape}. A_dev has {a.shape[0]} rows, T_var {len(names['T'])} names, W_var {len(names['W'])} names")
    if not (np.isfinite(a).all() and np.isfinite(t).all() and np.isfinite(w).all()):
        die(f"{path}: A_dev, T_dev, or W_dev has values that are not finite")
    return names, a, t, w


def check_against_p16(subset, names, tab, var, varying, p16):
    """The numbers of this script must agree with docs/inspect_ncmapss.json (P1.6), made by other code."""
    if p16 is None:
        die(f"{subset} is not in the P1.6 JSON")
    if "error" in p16:
        die(f"{subset} has an error entry in the P1.6 JSON")
    if p16["var_names"]["T"] != names["T"] or p16["var_names"]["W"] != names["W"]:
        die(f"{subset}: variable names differ from the P1.6 JSON")
    if p16["n_dev_cycles"] != len(tab["c"]):
        die(f"{subset}: {len(tab['c'])} dev cycles here, {p16['n_dev_cycles']} in the P1.6 JSON")
    if sorted(set(tab["unit"].tolist())) != p16["dev_units"]:
        die(f"{subset}: dev units differ from the P1.6 JSON")
    comps = p16["theta_over_dev_cycles"]["components"]
    for j, c in enumerate(comps):
        if c["name"] != names["T"][j] or not math.isclose(c["variance"], float(var[j]), rel_tol=RATIO_REL_TOL, abs_tol=1e-300):
            die(f"{subset}: variance of {c['name']} is {var[j]!r} here and {c['variance']!r} in the P1.6 JSON")
    if p16["varying_components"] != [names["T"][j] for j in varying]:
        die(f"{subset}: varying components differ from the P1.6 JSON")


def evaluate(path, subset, consts, p16):
    names, a, t, w = read_dev(path)
    spec = summary_spec(consts["W_SUMMARIES"], names["W"])
    if consts["W_SUMMARIES"] != list(W_SUMMARIES) or consts["SPLINE_KNOTS"] != SPLINE_KNOTS:
        die("audit/residualize.py and configs/plan_constants.yaml disagree on W_SUMMARIES or SPLINE_KNOTS")
    tab = cycle_table(a, t, w, spec)
    var = tab["theta"].var(axis=0)
    varying = [j for j, v in enumerate(var) if v > consts["THETA_VAR_MIN"]]
    check_against_p16(subset, names, tab, var, varying, p16)

    dev_units = sorted(set(tab["unit"].tolist()))
    comps = [{"name": names["T"][j], "variance_theta": float(var[j]), "varying": j in varying,
              "variance_theta_tilde": None, "ratio": None, "agrees": None} for j in range(len(names["T"]))]  # fmt: skip
    n_fit = n_columns = None
    if varying:
        rz = Residualizer(consts["SPLINE_KNOTS"])
        rz.fit(tab["theta"][:, varying], tab["c"], tab["fc"], tab["wsum"], tab["unit"], dev_units)
        tilde = rz.residual(tab["theta"][:, varying], tab["c"], tab["fc"], tab["wsum"])
        ratio = variance_ratio(tab["theta"][:, varying], tilde)
        var_tilde = tilde.var(axis=0)
        for k, j in enumerate(varying):
            comps[j]["variance_theta_tilde"] = float(var_tilde[k])
            comps[j]["ratio"] = float(ratio[k])
            comps[j]["agrees"] = bool(ratio[k] >= consts["THETA_VAR_RATIO_MIN"])
        n_fit, n_columns = int(rz.n_fit_), int(rz.n_columns_)
    return {
        "dev_units": dev_units,
        "dev_fc_values": [int(x) for x in np.unique(tab["fc"])],
        "n_dev_cycles": int(len(tab["c"])),
        "n_fit_rows": n_fit,
        "n_design_columns": n_columns,
        "components": comps,
        "varying_components": [names["T"][j] for j in varying],
        "agrees": any(c["agrees"] for c in comps if c["agrees"] is not None),
    }


# ---------------------------------------------------------------------------------------------- the walk


def run(argv):
    ap = argparse.ArgumentParser(prog="table_p1b.py run")
    ap.add_argument("--raw-dir", default=str(ROOT / "data" / "raw" / "ncmapss"))
    ap.add_argument("--list", default=str(ROOT / "data" / "raw" / "ncmapss.sha256"))
    ap.add_argument("--zip", help="data_set.zip; needed for files that are not unpacked")
    ap.add_argument("--inspect", default=str(ROOT / "docs" / "inspect_ncmapss.json"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "table_p1b.json"))
    ap.add_argument("--drop-extracted", action="store_true", help="remove the files that this run unpacked, after reading them")
    args = ap.parse_args(argv)

    consts = constants()
    try:
        listed = cks.read_list(args.list)
    except cks.Stop as exc:
        die(str(exc))
    files = ins.subset_files(listed, consts["SUBSET_ORDER"])
    p16 = json.loads(Path(args.inspect).read_text())
    p16_by = {s["subset"]: s for s in p16["subsets"]}
    if p16["constants"]["THETA_VAR_MIN"] != consts["THETA_VAR_MIN"]:
        die("THETA_VAR_MIN in the P1.6 JSON differs from configs/plan_constants.yaml")

    results, selected = [], None
    for entry in consts["SUBSET_ORDER"]:
        if entry == "DS08":
            die("Table P1-B reached the DS08 entry of SUBSET_ORDER. This release has DS08a, DS08c, and DS08d (DS08d cannot be opened, DEC-07). "
                "The PLAN does not say which one to use. Ask the user. Nothing is written.")
        if entry not in files:
            die(f"{entry} is not in {args.list}")
        name = files[entry]
        path = Path(args.raw_dir) / name
        extracted_here = False
        try:
            if path.exists():
                if cks.hash_file(path) != listed[name]:
                    die(f"{path} differs from {args.list}. It was not touched.")
                print(f"{entry}: {name} is unpacked, checksum agrees", flush=True)
            else:
                if not args.zip:
                    die(f"{path} is missing and --zip was not given")
                print(f"{entry}: unpacking {name}", flush=True)
                ins.unpack(args.zip, name, args.raw_dir, listed[name])
                extracted_here = True
            print(f"{entry}: reading A_dev, W_dev, T_dev", flush=True)
            res = evaluate(path, entry, consts, p16_by.get(entry))
        finally:
            if extracted_here and args.drop_extracted and path.exists():
                path.unlink()
                print(f"{entry}: removed the copy that this run unpacked", flush=True)
        res = {"subset": entry, "file": name, "sha256": listed[name], "bytes": p16_by[entry]["bytes"], **res}
        results.append(res)
        shown = ", ".join(f"{c['name']} {c['ratio']:.4g}" for c in res["components"] if c["varying"]) or "none"
        print(f"{entry}: dev units {res['dev_units']}, dev Fc {res['dev_fc_values']}, {res['n_dev_cycles']} dev cycles. "
              f"Varying components and ratios: {shown}", flush=True)  # fmt: skip
        if res["agrees"]:
            selected, rule = entry, "step 3"
            print(f"{entry}: one or more ratios are >= {consts['THETA_VAR_RATIO_MIN']}. Selected.", flush=True)
            break
        print(f"{entry}: no ratio is >= {consts['THETA_VAR_RATIO_MIN']}", flush=True)
    note = ""
    if selected is None:
        selected, rule, note = "DS02", "step 4", "low theta_tilde variance"
        print("No subset agrees with step 3. Step 4: DS02, low theta_tilde variance.", flush=True)

    not_read = consts["SUBSET_ORDER"][consts["SUBSET_ORDER"].index(results[-1]["subset"]) + 1:] if rule == "step 3" else []
    out = {
        "schema": "table_p1b/1",
        "task": "P1.15",
        "constants": consts,
        "method": METHOD,
        "residualizer": {"file": "audit/residualize.py", "sha256": sha256_of(ROOT / "audit" / "residualize.py")},
        "source": {
            "inspect_json": str(Path(args.inspect).name), "inspect_json_sha256": sha256_of(args.inspect),
            "checksum_list": str(Path(args.list).name), "checksum_list_sha256": sha256_of(args.list),
        },  # fmt: skip
        "subsets": results,
        "selected": selected,
        "rule": rule,
        "note": note,
        "not_evaluated": not_read,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(args.out).with_suffix(".json.part")
    tmp.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    print(f"wrote {args.out}. Primary subset: {selected} ({rule}{', ' + note if note else ''})")
    return 0


# ---------------------------------------------------------------------------------------------- the decision record


def fc_note(selected_p16, dev_fc):
    """A sentence about Fc, when the EVAL units have Fc values that the dev units do not have. Taken from the P1.6 JSON."""
    test_fc = sorted({v for u in selected_p16["units"] if u["split"] == "test" for v in u["fc_values"]})
    missing = [v for v in test_fc if v not in dev_fc]
    if not missing:
        return ""
    n_test = sum(u["n_cycles"] for u in selected_p16["units"] if u["split"] == "test")
    n_miss = sum(u["n_cycles"] for u in selected_p16["units"] if u["split"] == "test" and any(v in missing for v in u["fc_values"]))
    return (f" The dev units have Fc values {dev_fc}. The EVAL units have Fc values {test_fc}. {n_miss} of {n_test} EVAL cycles have an Fc "
            f"that is not in the dev units. `audit/residualize.py` stops with an error for such a cycle. This is not decided here.")


def decision_text(table, p16, number, commit):
    c = table["constants"]
    lines = []
    for s in table["subsets"]:
        comps = [x for x in s["components"] if x["varying"]]
        if comps:
            shown = ", ".join(f"{x['name']} {x['ratio']:.4g}" for x in comps)
            tail = "At least one ratio is >= the limit." if s["agrees"] else "No ratio is >= the limit."
            lines.append(f"{s['subset']} has {len(comps)} varying components and {s['n_dev_cycles']} dev cycles. Ratios: {shown}. {tail}")
        else:
            lines.append(f"{s['subset']} has no varying component. {s['n_dev_cycles']} dev cycles.")
    sel = table["selected"]
    if table["rule"] == "step 3":
        result = f"Primary N-CMAPSS subset: {sel} (Table P1-B step 3)."
        later = table["not_evaluated"]
        notes = (f"The subsets after {sel} in SUBSET_ORDER were not read: {', '.join(later)}." if later else f"{sel} is the last entry of SUBSET_ORDER.")
    else:
        result = f"Primary N-CMAPSS subset: {sel} (Table P1-B step 4). Low θ̃ variance."
        notes = "No subset agrees with step 3."
    sel_p16 = next(s for s in p16["subsets"] if s["subset"] == sel)
    dev_fc = sorted({v for u in sel_p16["units"] if u["split"] == "dev" for v in u["fc_values"]})
    notes += (" The ratio is an in-sample value: the residualizer is fitted on the same dev cycles. The W summaries are the mean or maximum of "
              "the rows of a cycle." + fc_note(sel_p16, dev_fc))
    varying = ", ".join(next(s for s in table["subsets"] if s["subset"] == sel)["varying_components"]) or "none"
    return (
        f"\n## DEC-{number:02d}\n"
        f"Phase/task: P1.15\n"
        f"Rule: Table P1-B\n"
        f"Inputs: THETA_VAR_MIN {c['THETA_VAR_MIN']:g}. THETA_VAR_RATIO_MIN {c['THETA_VAR_RATIO_MIN']:g}. SUBSET_ORDER {', '.join(c['SUBSET_ORDER'])}. "
        + " ".join(lines) + "\n"
        f"Result: {result} Varying θ components of {sel}: {varying}.\n"
        f"Notes: {notes}\n"
        f"Script: `scripts/table_p1b.py` and `docs/table_p1b.json` (commit: {commit}).\n"
    )


def decide(argv):
    ap = argparse.ArgumentParser(prog="table_p1b.py decide")
    ap.add_argument("--commit", required=True)
    ap.add_argument("--table", default=str(ROOT / "docs" / "table_p1b.json"))
    ap.add_argument("--inspect", default=str(ROOT / "docs" / "inspect_ncmapss.json"))
    ap.add_argument("--decisions", default=str(ROOT / "docs" / "decisions.md"))
    args = ap.parse_args(argv)
    table = json.loads(Path(args.table).read_text())
    p16 = json.loads(Path(args.inspect).read_text())
    text = Path(args.decisions).read_text(encoding="utf-8")
    if "Phase/task: P1.15" in text:
        die("docs/decisions.md already has a record for P1.15")
    nums = [int(x) for x in re.findall(r"^## DEC-(\d+)", text, re.M)]
    number = max(nums, default=0) + 1
    with open(args.decisions, "a", encoding="utf-8") as f:
        f.write(decision_text(table, p16, number, args.commit))
    print(f"DEC-{number:02d}")
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("run", "decide"):
        die("usage: table_p1b.py run [...] | table_p1b.py decide --commit <hash>")
    return {"run": run, "decide": decide}[argv[0]](argv[1:])


if __name__ == "__main__":
    sys.exit(main())
