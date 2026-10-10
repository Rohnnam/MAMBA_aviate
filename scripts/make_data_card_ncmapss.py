#!/usr/bin/env python
"""P1.19, N-CMAPSS half. Write docs/data_card_ncmapss.md.

Inputs (the only sources of any number in the card):
    docs/inspect_ncmapss.json         P1.6   variables, units, flight classes, cycles, theta variance, per file
    docs/table_p1b.json               P1.15  the primary subset and the theta-tilde variance ratios
    data/splits/ncmapss_splits.json   P1.16 and P1.17  TRAIN, VAL, and EVAL units

G1.5: the card gives the primary subset, the varying theta components, and the TRAIN, VAL, and EVAL units.
The card has these sections:
    0  summary (the G1.5 items)
    1  selection of the primary subset (Table P1-B)
    2  theta components of the primary subset
    3  variables and arrays of the primary subset
    4  units, flight classes (Fc), and cycles
    5  selection of the VAL units
    6  all files that P1.6 read
    7  what the JSON files do not contain

Before it writes anything, the script checks that the three files belong together: the same primary subset, the same file
checksum, the same units, the same theta components, and the checksums of the files that the later files name as their source.
It stops if they do not. The card is a pure function of the three inputs. It has no date and no host name.

The script does not overwrite a different existing card without --force.
--check writes nothing. It exits with 1 if the card on disk differs from the regenerated card.

Run from the repository root:

    python scripts/make_data_card_ncmapss.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CARD_REL = "docs/data_card_ncmapss.md"
SCHEMAS = {"inspect": "inspect_ncmapss/1", "table": "table_p1b/1", "splits": "ncmapss_splits/1"}
VAR_GROUPS = ["W", "X_s", "X_v", "T", "A"]
VARIANCE_REL_TOL = 1e-6  # the two JSON files are made by different code. This is the same kind of check that P1.15 made at run time


def die(msg: str) -> None:
    print(f"STOP: {msg}", file=sys.stderr)
    sys.exit(1)


# --------------------------------------------------------------------------- formatting


def num(x) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return str(x).lower()
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return str(int(x)) if x.is_integer() else f"{x:.6g}"
    return str(x)


def code(x) -> str:
    return f"`{x}`"


def names(xs) -> str:
    return ", ".join(code(x) for x in xs) if xs else "none"


def ints(xs) -> str:
    return "[" + ", ".join(str(x) for x in xs) + "]" if xs else "[]"


def cell(x) -> str:
    """A pipe inside a cell (for example the dtype |S5) would start a new column."""
    return re.sub(r"(?<!\\)\|", r"\\|", str(x))


def table(head: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(cell(h) for h in head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(cell(c) for c in r) + " |" for r in rows]
    return out


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- reading the inputs


def load_inputs(inspect_p: Path, table_p: Path, splits_p: Path) -> dict:
    for p in (inspect_p, table_p, splits_p):
        if not p.is_file():
            die(f"{p} not found")
    d = {
        "insp": json.loads(inspect_p.read_text()),
        "table": json.loads(table_p.read_text()),
        "splits": json.loads(splits_p.read_text()),
        "digests": {
            "docs/inspect_ncmapss.json": sha256_of(inspect_p),
            "docs/table_p1b.json": sha256_of(table_p),
            "data/splits/ncmapss_splits.json": sha256_of(splits_p),
        },
    }
    check_inputs(d)
    return d


def primary(d: dict) -> tuple[dict, dict]:
    """(entry in the P1.6 JSON, entry in the P1.15 JSON) of the primary subset."""
    sel = d["table"]["selected"]
    insp = next((s for s in d["insp"]["subsets"] if s["subset"] == sel), None)
    tb = next((s for s in d["table"]["subsets"] if s["subset"] == sel), None)
    if insp is None or tb is None:
        die(f"the primary subset {sel} is not in both the P1.6 JSON and the P1.15 JSON")
    return insp, tb


def check_inputs(d: dict) -> None:
    """The three files must describe the same subset, file, units, and theta components."""
    insp_j, table_j, splits_j, dg = d["insp"], d["table"], d["splits"], d["digests"]

    def bad(msg):
        die(f"the three JSON files do not belong together: {msg}")

    for key, doc in (("inspect", insp_j), ("table", table_j), ("splits", splits_j)):
        if doc.get("schema") != SCHEMAS[key]:
            bad(f"the {key} file has schema {doc.get('schema')!r}, expected {SCHEMAS[key]!r}")
    sel = table_j["selected"]
    if splits_j["subset"] != sel:
        bad(f"the primary subset is {sel} in docs/table_p1b.json and {splits_j['subset']} in the splits file")
    insp, tb = primary(d)
    if "error" in insp:
        bad(f"{sel} has an error entry in docs/inspect_ncmapss.json")

    if not (splits_j["file"] == insp["file"] == tb["file"]):
        bad("the file name of the primary subset differs")
    if not (splits_j["sha256"] == insp["sha256"] == tb["sha256"]):
        bad("the file checksum of the primary subset differs")
    if table_j["source"]["inspect_json_sha256"] != dg["docs/inspect_ncmapss.json"]:
        bad("docs/table_p1b.json was made from another docs/inspect_ncmapss.json")
    if splits_j["source"]["inspect_json_sha256"] != dg["docs/inspect_ncmapss.json"]:
        bad("the splits file was made from another docs/inspect_ncmapss.json")
    if splits_j["source"]["table_p1b_json_sha256"] != dg["docs/table_p1b.json"]:
        bad("the splits file was made from another docs/table_p1b.json")

    if not (splits_j["dev_units"] == insp["dev_units"] == tb["dev_units"]):
        bad("the dev units differ")
    if splits_j["eval_units"] != insp["test_units"]:
        bad("the EVAL units are not the test units of docs/inspect_ncmapss.json")
    parts = {"train": splits_j["train_units"], "val": splits_j["val_units"], "eval": splits_j["eval_units"]}
    listed = {u["unit"]: u for u in splits_j["units"]}
    if sorted(listed) != sorted(sum(parts.values(), [])) or len(listed) != len(splits_j["units"]):
        bad("the unit table of the splits file does not list each TRAIN, VAL, and EVAL unit once")
    by_unit = {u["unit"]: u for u in insp["units"]}
    for part, units in parts.items():
        for u in units:
            row, src = listed[u], by_unit.get(u)
            if row["part"] != part:
                bad(f"unit {u} is in the {part} list and has part {row['part']} in the unit table")
            if src is None or row["fc_values"] != src["fc_values"] or row["n_cycles"] != src["n_cycles"]:
                bad(f"unit {u}: Fc values or cycle count differ from docs/inspect_ncmapss.json")

    comps = insp["theta_over_dev_cycles"]["components"]
    t_names = insp["var_names"]["T"]
    if [c["name"] for c in comps] != t_names or [c["name"] for c in tb["components"]] != t_names:
        bad("the theta component names differ")
    for ci, ct in zip(comps, tb["components"]):
        if ci["varying"] != ct["varying"]:
            bad(f"{ci['name']}: varying in one file and not in the other")
        if not math.isclose(ci["variance"], ct["variance_theta"], rel_tol=VARIANCE_REL_TOL, abs_tol=1e-300):
            bad(f"{ci['name']}: Var(theta) is {ci['variance']!r} in the P1.6 JSON and {ct['variance_theta']!r} in the P1.15 JSON")
    if insp["varying_components"] != tb["varying_components"]:
        bad("the varying components differ")
    if insp["n_dev_cycles"] != tb["n_dev_cycles"]:
        bad("the number of dev cycles differs")


# --------------------------------------------------------------------------- sections


def fc_sets(d: dict) -> tuple[list, list]:
    units = d["splits"]["units"]
    dev = sorted({v for u in units if u["part"] in ("train", "val") for v in u["fc_values"]})
    ev = sorted({v for u in units if u["part"] == "eval" for v in u["fc_values"]})
    return dev, ev


def eval_cycles_outside_dev_fc(d: dict) -> tuple[int, int, list]:
    """(EVAL cycles whose unit has an Fc that no dev unit has, all EVAL cycles, the missing Fc values).
    The JSON gives Fc for each unit, not for each cycle. A unit with several Fc values counts completely when one of them is missing."""
    dev, ev = fc_sets(d)
    missing = [v for v in ev if v not in dev]
    ev_units = [u for u in d["splits"]["units"] if u["part"] == "eval"]
    n_all = sum(u["n_cycles"] for u in ev_units)
    n_miss = sum(u["n_cycles"] for u in ev_units if any(v in missing for v in u["fc_values"]))
    return n_miss, n_all, missing


def part_totals(d: dict, insp: dict) -> dict:
    by_unit = {u["unit"]: u for u in insp["units"]}
    out = {}
    for part in ("train", "val", "eval"):
        us = [u for u in d["splits"]["units"] if u["part"] == part]
        rows = [by_unit[u["unit"]].get("n_rows") for u in us]
        out[part] = {
            "units": len(us),
            "cycles": sum(u["n_cycles"] for u in us),
            "rows": None if any(r is None for r in rows) else sum(rows),
            "fc": sorted({v for u in us for v in u["fc_values"]}),
        }
    return out


def section_summary(d: dict) -> list[str]:
    insp, tb = primary(d)
    t, sp = d["table"], d["splits"]
    dev_fc, ev_fc = fc_sets(d)
    tot = part_totals(d, insp)
    rule = "Table P1-B step 3" if t["rule"] == "step 3" else "Table P1-B step 4 (low \u03b8\u0303 variance)"
    arrays = insp["arrays"]
    rows = [
        ["Primary subset", f"**{t['selected']}**"],
        ["Selected by", f"{rule}. Ratios \u2265 {num(t['constants']['THETA_VAR_RATIO_MIN'])}: {names([c['name'] for c in tb['components'] if c['agrees']])}"],
        ["File", f"{code(insp['file'])} ({num(insp['bytes'])} bytes)"],
        ["File SHA-256", code(insp["sha256"])],
        ["Varying \u03b8 components", f"{len(insp['varying_components'])} of {len(insp['var_names']['T'])}: {names(insp['varying_components'])}"],
        ["Constant \u03b8 components", names([c["name"] for c in tb["components"] if not c["varying"]])],
        ["TRAIN units", ints(sp["train_units"])],
        ["VAL units", ints(sp["val_units"])],
        ["EVAL units (the official test units)", ints(sp["eval_units"])],
        ["Dev units", f"{len(sp['dev_units'])} {ints(sp['dev_units'])}"],
        ["Cycles", f"TRAIN {num(tot['train']['cycles'])}, VAL {num(tot['val']['cycles'])}, EVAL {num(tot['eval']['cycles'])}"],
        ["Rows in the file", f"A_dev {num(arrays['A_dev']['shape'][0])}, A_test {num(arrays['A_test']['shape'][0])}"],
        ["Fc values", f"dev units {ints(dev_fc)}, EVAL units {ints(ev_fc)}"],
        ["VAL selection", f"{sp['selection']['rule']}. {sp['selection']['n_val']} of {sp['selection']['n_dev_units']} dev units"],
    ]
    return ["## 0. Summary", "", *table(["Item", "Value"], rows), ""]


def section_selection(d: dict) -> list[str]:
    t = d["table"]
    c = t["constants"]
    walk = []
    for s in t["subsets"]:
        ratios = [x for x in s["components"] if x["varying"]]
        walk.append([
            s["subset"], num(len(ratios)), ", ".join(f"{x['name']} {x['ratio']:.4g}" for x in ratios) or "none",
            "yes" if s["agrees"] else "no",
        ])  # fmt: skip
    out = [
        "## 1. Selection of the primary subset (Table P1-B)",
        "",
        "Constants: " + ", ".join(
            f"{k} {v}" if not isinstance(v, list) else f"{k} [{', '.join(str(x) for x in v)}]" for k, v in c.items()
        ) + ".",
        "",
        f"Method (from `docs/table_p1b.json`): {t['method']}",
        "",
        "### The walk",
        "",
        *table(["Subset", "Varying components", "Ratio = Var(\u03b8\u0303) / Var(\u03b8) of each", f"Any ratio \u2265 {num(c['THETA_VAR_RATIO_MIN'])}"], walk),
        "",
        f"Not read (they come after the selected subset in SUBSET_ORDER): {', '.join(t['not_evaluated']) if t['not_evaluated'] else 'none'}.",
        "",
        f"Selected: **{t['selected']}**, {t['rule']}." + (f" {t['note']}" if t["note"] else ""),
        "",
        f"Residualizer: {code(t['residualizer']['file'])}, SHA-256 {code(t['residualizer']['sha256'][:16])} (first 16).",
        "",
    ]
    return out


def section_theta(d: dict) -> list[str]:
    insp, tb = primary(d)
    c = d["table"]["constants"]
    rows = []
    for ci, ct in zip(insp["theta_over_dev_cycles"]["components"], tb["components"]):
        rows.append([
            code(ci["name"]), num(ci["mean"]), num(ci["min"]), num(ci["max"]), num(ci["max_abs_deviation_from_cycle_mean"]),
            num(ct["variance_theta"]), "yes" if ct["varying"] else "no",
            num(ct["variance_theta_tilde"]), "n/a" if ct["ratio"] is None else f"{ct['ratio']:.4g}",
            "n/a" if ct["agrees"] is None else ("yes" if ct["agrees"] else "no"),
        ])  # fmt: skip
    return [
        f"## 2. \u03b8 components of {d['table']['selected']}",
        "",
        f"Definition (from `docs/inspect_ncmapss.json`): {insp['theta_over_dev_cycles']['definition']}. "
        f"A component varies when its variance is above THETA_VAR_MIN ({num(c['THETA_VAR_MIN'])}). "
        f"Dev cycles: {num(insp['n_dev_cycles'])}. Residualizer fit rows: {num(tb['n_fit_rows'])}, design columns: {num(tb['n_design_columns'])}.",
        "",
        *table(
            ["Component", "Mean", "Min", "Max", "Max |\u03b8 \u2212 cycle mean|", "Var(\u03b8)", "Varies",
             "Var(\u03b8\u0303)", "Ratio", f"Ratio \u2265 {num(c['THETA_VAR_RATIO_MIN'])}"],
            rows,
        ),  # fmt: skip
        "",
        "The ratio is an in-sample value: the residualizer is fitted on the same dev cycles. "
        "\"Max |\u03b8 \u2212 cycle mean|\" is the largest difference between a row value of \u03b8 and the mean of \u03b8 over its cycle.",
        "",
    ]


def section_variables(d: dict) -> list[str]:
    insp, _ = primary(d)
    vn = insp["var_names"]
    rows = [[g, len(vn[g]), names(vn[g])] for g in VAR_GROUPS if g in vn]
    arr = [[code(k), ints(v["shape"]), v["dtype"]] for k, v in insp["arrays"].items()]
    return [
        f"## 3. Variables and arrays of {d['table']['selected']}",
        "",
        *table(["Group", "Count", "Names (in file order)"], rows),
        "",
        "### Arrays in the file",
        "",
        *table(["Array", "Shape", "dtype"], arr),
        "",
    ]


def section_units(d: dict) -> list[str]:
    insp, _ = primary(d)
    sp = d["splits"]
    by_unit = {u["unit"]: u for u in insp["units"]}
    rows = []
    for u in sp["units"]:
        src = by_unit[u["unit"]]
        rows.append([
            u["unit"], u["part"].upper(), ints(u["fc_values"]), num(u["n_cycles"]), num(src.get("n_rows")),
            num(src.get("cycles_are_1_to_n")),
        ])  # fmt: skip
    tot = part_totals(d, insp)
    trows = [[p.upper(), num(v["units"]), num(v["cycles"]), num(v["rows"]), ints(v["fc"])] for p, v in tot.items()]
    dev_fc, ev_fc = fc_sets(d)
    n_miss, n_all, missing = eval_cycles_outside_dev_fc(d)
    ev_rows = [[u["unit"], ints(u["fc_values"]), "yes" if all(v in dev_fc for v in u["fc_values"]) else "no", num(u["n_cycles"])]
               for u in sp["units"] if u["part"] == "eval"]  # fmt: skip
    out = [
        f"## 4. Units, flight classes (Fc), and cycles of {d['table']['selected']}",
        "",
        *table(["Unit", "Part", "Fc values", "Cycles", "Rows", "Cycles numbered 1..n"], rows),
        "",
        "### By part",
        "",
        *table(["Part", "Units", "Cycles", "Rows", "Fc values"], trows),
        "",
        "### Fc of the EVAL units against the Fc of the dev units",
        "",
        f"Fc values of the dev units (TRAIN and VAL): {ints(dev_fc)}. Fc values of the EVAL units: {ints(ev_fc)}.",
        "",
        *table(["EVAL unit", "Fc values", "All Fc values are in the dev units", "Cycles"], ev_rows),
        "",
    ]
    if missing:
        out += [f"{n_miss} of {n_all} EVAL cycles belong to a unit with an Fc that is not in the dev units (Fc {', '.join(str(v) for v in missing)}).", ""]
    else:
        out += ["Every Fc value of the EVAL units is also an Fc value of the dev units.", ""]
    if any(len(u["fc_values"]) > 1 for u in sp["units"] if u["part"] == "eval"):
        out += ["The JSON gives Fc for each unit, not for each cycle. A unit with several Fc values is counted completely when one of them is missing.", ""]
    return out


def section_val(d: dict) -> list[str]:
    sp = d["splits"]
    s = sp["selection"]
    rows = [
        ["Rule", s["rule"]],
        ["Seed", num(s["seed"])],
        ["Method", s["method"]],
        ["numpy version", s["numpy"]],
        ["Dev units", f"{num(s['n_dev_units'])} {ints(sp['dev_units'])}"],
        ["VAL units", f"{num(s['n_val'])} {ints(sp['val_units'])}"],
        ["TRAIN units", ints(sp["train_units"])],
        ["EVAL units", ints(sp["eval_units"])],
    ]
    return [
        "## 5. Selection of the VAL units (P1.16, P1.17)",
        "",
        *table(["Item", "Value"], rows),
        "",
        "The draw uses the dev unit IDs only. The EVAL units play no part in it (PLAN R15). "
        f"The units are in `data/splits/ncmapss_splits.json` (SHA-256 {code(d['digests']['data/splits/ncmapss_splits.json'][:16])}, first 16).",
        "",
    ]


def section_all_files(d: dict) -> list[str]:
    insp_j, table_j = d["insp"], d["table"]
    read = {s["subset"]: s for s in table_j["subsets"]}
    rows, errors = [], []
    for s in insp_j["subsets"]:
        walk = "not read" if s["subset"] not in read else ("read, agrees" if read[s["subset"]]["agrees"] else "read, does not agree")
        if "error" in s:
            rows.append([s["subset"], code(s["file"]), num(s["bytes"]), "n/a", "n/a", "n/a", "n/a", f"error: {s['error'].get('kind', 'n/a')}", walk])
            errors.append(s)
            continue
        dev_fc = sorted({v for u in s["units"] if u["split"] == "dev" for v in u["fc_values"]})
        ev_fc = sorted({v for u in s["units"] if u["split"] == "test" for v in u["fc_values"]})
        rows.append([
            s["subset"], code(s["file"]), num(s["bytes"]), ints(s["dev_units"]), ints(s["test_units"]), ints(dev_fc), ints(ev_fc),
            f"{len(s['varying_components'])}: {', '.join(s['varying_components']) or 'none'}", walk,
        ])  # fmt: skip
    out = [
        "## 6. All files that P1.6 read",
        "",
        "Bytes are the sizes of the files as read by `scripts/inspect_ncmapss.py`. \"Table P1-B\" says whether the walk of P1.15 read the file.",
        "",
        *table(["Subset", "File", "Bytes", "Dev units", "Test units", "Dev Fc", "Test Fc", "Varying \u03b8 components", "Table P1-B"], rows),
        "",
    ]
    if errors:
        out += ["### Files that could not be read", ""]
        for s in errors:
            out += [f"**{s['subset']}** {code(s['file'])}, SHA-256 {code(s['sha256'])}.", ""]
            out += [f"- {k}: {num(v)}" for k, v in s["error"].items()]
            out += [""]
    return out


def section_limits(d: dict) -> list[str]:
    insp, _ = primary(d)
    t = d["table"]
    items = [
        "The JSON files have the names of the variables, not their units. The units of W, X_s, X_v, \u03b8, and Y are not in the card.",
        "The JSON files do not describe Y, the health state `hs`, or the sampling rate. The card gives their array shapes only.",
        "The ratios of section 2 are in-sample values. There is no out-of-sample ratio.",
    ]
    if t["not_evaluated"]:
        items.append(f"Table P1-B did not read {', '.join(t['not_evaluated'])}. The JSON files have no ratios for them.")
    unreadable = [s["subset"] for s in d["insp"]["subsets"] if "error" in s]
    if unreadable:
        items.append(f"No variable, unit, or \u03b8 value is available for {', '.join(unreadable)} (section 6).")
    if not all("n_rows" in u for u in insp["units"]):
        items.append("The JSON has no row count for some units.")
    return ["## 7. What the JSON files do not contain", "", *[f"- {x}" for x in items], ""]


# --------------------------------------------------------------------------- the card


def render(d: dict) -> str:
    dg = d["digests"]
    out = [
        "# Data card: N-CMAPSS (primary subset " + d["table"]["selected"] + ")",
        "",
        "Written by `scripts/make_data_card_ncmapss.py` (PLAN P1.19). Do not edit by hand.",
        "Every number comes from the three files below. The files were checked against each other before this card was written.",
        "",
        *table(["Input", "SHA-256 (first 16)"], [[code(k), v[:16]] for k, v in dg.items()]),
        "",
        *section_summary(d),
        *section_selection(d),
        *section_theta(d),
        *section_variables(d),
        *section_units(d),
        *section_val(d),
        *section_all_files(d),
        *section_limits(d),
    ]
    return "\n".join(out).rstrip("\n") + "\n"


def write_guarded(path: Path, text: str, force: bool) -> str:
    if path.exists() and path.stat().st_size > 0:
        old = path.read_text()
        if old == text:
            return "unchanged"
        if not force:
            die(f"{path} exists and differs from the new card. Nothing written. Use --force only if you intend to replace it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return "written"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inspect", default=str(ROOT / "docs/inspect_ncmapss.json"))
    ap.add_argument("--table", default=str(ROOT / "docs/table_p1b.json"))
    ap.add_argument("--splits", default=str(ROOT / "data/splits/ncmapss_splits.json"))
    ap.add_argument("--out", default=str(ROOT / CARD_REL))
    ap.add_argument("--force", action="store_true", help="replace an existing card that differs")
    ap.add_argument("--check", action="store_true", help="write nothing. Exit 1 if the card on disk differs")
    a = ap.parse_args(argv)

    text = render(load_inputs(Path(a.inspect), Path(a.table), Path(a.splits)))
    out = Path(a.out)
    if a.check:
        if not out.is_file() or out.read_text() != text:
            print(f"{out} differs from the regenerated card", file=sys.stderr)
            return 1
        print(f"{out} matches the regenerated card")
        return 0
    print(f"{out}: {write_guarded(out, text, a.force)} ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
