"""P9 results table: docs/results/G1.md.  (DEC-72.)

    python -m grounding.g1                  # makes docs/results/G1.md
    python -m grounding.g1 --out PATH
    python -m grounding.g1 --check          # exit 1 if docs/results/G1.md is not what the records and files give now

Every number in G1.md is read, when this runs, from a record under docs/results/ or from a file of grounding/. No number is typed in here, and the fixed text
between the numbers has none. G9.4 is the one gate without a record: it is the test file tests/test_p9a_report_fields.py, which is run here (one pytest process).
No POH text is read or written (PLAN R18): the POH appears as section and page only. No data file is opened and the HOLDOUT cannot be reached from here.
The output has no date and no time, so the same inputs give the same bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

from grounding import envelopes as ev
from grounding import issue_map as im

ROOT = Path(__file__).resolve().parents[1]
OUT = "docs/results/G1.md"
G94_TEST = "tests/test_p9a_report_fields.py"
REC_G91 = "docs/results/P9_g91.json"
REC_SCORES = "docs/results/P9_issue_scores.json"
REC_CONF = "docs/results/P9_conformal.json"
REC_NTSB = "docs/results/P9_ntsb.json"
FILE_MAP = "grounding/issue_map.yaml"
FILE_ENV = "grounding/envelopes_c172s.yaml"
FILE_COUNTS = "grounding/ntsb_counts.json"
FILE_CAL = "grounding/calibration.json"
FILE_CHANNELS = "configs/channels_ngafid.yaml"
INPUTS = (REC_G91, REC_SCORES, REC_CONF, REC_NTSB, FILE_CAL, FILE_COUNTS, FILE_MAP, FILE_ENV, FILE_CHANNELS)


class Stop(Exception):
    """A record or file is missing or does not have the shape this script reads. Nothing is written."""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_json(root, rel):
    p = Path(root) / rel
    if not p.is_file():
        raise Stop(f"{rel} is missing. G1.md is made from the records of P9B and P9C-2; run their run scripts first.")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except ValueError as e:
        raise Stop(f"{rel} is not valid JSON: {e}")


def get(d, rel, *path):
    cur = d
    for k in path:
        try:
            cur = cur[k]
        except (KeyError, IndexError, TypeError):
            raise Stop(f"{rel}: the key {'/'.join(str(x) for x in path)} is missing; this script reads the record as P9B and P9C-2 write it.")
    return cur


def f4(x):
    return f"{x:.4f}"


def f3(x):
    return f"{x:.3f}"


def pct(x):
    return f"{100 * x:.1f}%"


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return out


def yn(b):
    return "yes" if b else "no"


def passfail(problems):
    return "PASS" if not problems else "FAIL"


def run_g94(root):
    """G9.4 = the test file of the grounding fields of the FlightReport. Returns (ok, text). One pytest process, no cache file."""
    p = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", G94_TEST], cwd=str(root), capture_output=True, text=True)
    last = [ln for ln in p.stdout.strip().splitlines() if ln.strip()][-1:] or [""]
    m = re.search(r"(\d+) passed", last[0])
    n_failed = re.search(r"(\d+) failed", last[0])
    ok = p.returncode == 0 and m is not None and n_failed is None
    return ok, (f"{m.group(1)} passed" if ok else f"not passed (exit code {p.returncode})")


def ata_number(ata):
    m = re.match(r"\s*(\d+)\b", ata or "")
    return m.group(1) if m else None


def code_chapter(code):
    """'F:01.05.71.60' -> '71'; 'F:01.04.61' -> '61'; an occurrence code (O:...) has no chapter."""
    if not code.startswith("F:"):
        return None
    parts = code[2:].split(".")
    return parts[2] if len(parts) >= 3 else None


def ata_vs_ntsb(entries):
    """Classes whose ATA chapter is not the chapter of any of their finding codes (classes with no ATA chapter or no finding code are left out)."""
    out = []
    for k, e in enumerate(entries, start=1):
        a = ata_number(e["ata_chapter"])
        ch = [code_chapter(c) for c in e["ntsb_codes"]]
        ch = [c for c in ch if c is not None]
        if a is not None and ch and a not in ch:
            out.append((k, e["class"], e["ata_chapter"], ", ".join(e["ntsb_codes"])))
    return out


def build(root=ROOT, g94=None):
    """The text of G1.md. `g94` = (ok, text); when it is None the test file is run."""
    root = Path(root)
    rec = {name: read_json(root, rel) for name, rel in (("g91", REC_G91), ("scores", REC_SCORES), ("conf", REC_CONF), ("ntsb", REC_NTSB), ("cal", FILE_CAL))}
    for rel in (FILE_COUNTS, FILE_MAP, FILE_ENV, FILE_CHANNELS):
        if not (root / rel).is_file():
            raise Stop(f"{rel} is missing.")
    entries = im.load(root / FILE_MAP)
    cfg = ev.load(root / FILE_ENV)
    groups = im.channel_groups(root / FILE_CHANNELS)
    chinfo = ev.channel_info(root / FILE_CHANNELS)
    shape = im.validate(entries, groups)
    if shape:
        raise Stop("grounding/issue_map.yaml does not have the right shape: " + "; ".join(shape[:3]))
    eshape = ev.validate(cfg, chinfo)
    if eshape:
        raise Stop("grounding/envelopes_c172s.yaml does not have the right shape: " + "; ".join(eshape[:3]))
    if g94 is None:
        g94 = run_g94(root)

    g91, sc, conf, nt, cal = rec["g91"], rec["scores"], rec["conf"], rec["ntsb"], rec["cal"]
    # consistency between the NTSB record, the counts file and the issue map (R8: the codes are not changed after the counts)
    counts_sha = sha256_file(root / FILE_COUNTS)
    if get(nt, REC_NTSB, "counts_file_sha256") != counts_sha:
        raise Stop(f"{FILE_COUNTS} has another sha256 than the one in {REC_NTSB}: the counts file was changed after the record.")
    nt_classes = get(nt, REC_NTSB, "classes")
    if len(nt_classes) != im.N_CLASSES:
        raise Stop(f"{REC_NTSB}: {len(nt_classes)} classes, expected {im.N_CLASSES}.")
    for k, (e, c) in enumerate(zip(entries, nt_classes), start=1):
        if c["class"] != e["class"] or list(c["ntsb_codes"]) != list(e["ntsb_codes"]):
            raise Stop(f"class {k}: the name or the ntsb_codes in {FILE_MAP} differ from {REC_NTSB}. The codes are fixed before the counts (DEC-71, R8).")

    L = []
    A = L.append
    AL = L.extend
    A("# G1: grounding results (P9)")
    A("")
    A("Made by `python -m grounding.g1`. Read DEC-68 to DEC-72 before reading a number. Every number below was read from the records and files listed in section 9 when this file was made. "
      "The fixed text has no numbers in it. No POH text is copied here (PLAN R18); the POH appears as section and page.")
    A("")

    # 1. gates
    cells = get(g91, REC_G91, "cells")
    cov = [c["mean_coverage"] for c in cells]
    lo, hi = get(g91, REC_G91, "window")
    p92 = im.gate_g92(entries)
    p93 = ev.gate_g93(cfg, chinfo)
    n_ver = sum(1 for e in entries if e["verified"] is True)
    n_poh = sum(1 for e in entries if e["poh_section"].strip())
    g91_ok = bool(get(g91, REC_G91, "ok"))
    A("## 1. Gates and records")
    A("")
    AL(table(["Check", "Result", "What it rests on"], [
        ["G9.1", "PASS" if g91_ok else "FAIL",
         f"{REC_G91}: {len(cells)} cells, mean coverage {f4(min(cov))} to {f4(max(cov))}, window [{lo}, {hi}], {get(g91, REC_G91, 'n_trials')} trials per cell"],
        ["G9.2", passfail(p92), f"{FILE_MAP}: {n_ver} of {len(entries)} entries have verified: true; {n_poh} entries have a POH section and page; shape problems: {len(shape)}"
                              + ("" if not p92 else "; " + "; ".join(p92))],
        ["G9.3", passfail(p93), f"{FILE_ENV}: enabled {str(cfg['enabled']).lower()}, {len(cfg['limits'])} limits" + ("" if not p93 else "; " + "; ".join(p93))],
        ["G9.4", "PASS" if g94[0] else "FAIL", f"{G94_TEST}: {g94[1]}"],
        ["R9.1", "on file", f"{REC_CONF}: section 3"],
        ["R9.2", "on file", f"{REC_NTSB}: section 5"],
    ]))
    A("")
    A(f"Fallbacks: FB9.1 (envelopes disabled) is {'used' if cfg['enabled'] is False else 'not used'}; FB9.2 (NTSB counts omitted) is not used, the counts exist.")
    A("")

    # 2. G9.1
    A("## 2. G9.1: the synthetic conformal check")
    A("")
    AL(table(["Procedure", "Variant", "Mean coverage", "SD", "Min", "Max", "In window"],
             [[c["procedure"], c["variant"], f4(c["mean_coverage"]), f4(c["sd_coverage"]), f3(c["min_coverage"]), f3(c["max_coverage"]), yn(c["in_window"])] for c in cells]))
    A("")

    # 3. R9.1
    r = get(conf, REC_CONF, "ncmapss_eval_R9_1")
    A("## 3. R9.1: N-CMAPSS RUL, split conformal on the EVAL units")
    A("")
    A(f"Target coverage {f3(r['target_coverage'])} (alpha {get(conf, REC_CONF, 'alpha')}). EVAL coverage {f4(r['coverage_eval'])} over {r['n_eval']} cycles of units "
      f"{', '.join(str(u) for u in r['eval_units'])}; mean interval width {f3(r['mean_interval_width'])}; RMSE on EVAL {f3(r['rmse_eval'])}, on VAL {f3(r['rmse_val'])}. "
      f"EVAL coverage is {'below' if r['coverage_eval'] < r['target_coverage'] else 'at or above'} the target. Record note: {r['note']}.")
    A("")
    AL(table(["Unit", "Cycles", "Coverage", "Mean width"], [[u["unit"], u["n"], f4(u["coverage"]), f3(u["mean_width"])] for u in r["per_unit"]]))
    A("")

    # 4. NGAFID conformal
    ng = get(conf, REC_CONF, "ngafid_leave_one_fold_out_dev")
    lac, aps = ng["lac_binary"], ng["aps_issue"]
    A("## 4. NGAFID conformal sets (record values, not gates)")
    A("")
    A(f"Leave-one-fold-out on DEV. {get(conf, REC_CONF, 'reading')}")
    A("")
    A("Binary flag (LAC):")
    A("")
    AL(table(["Fold", "Flights", "qhat", "Coverage", "Both classes", "Single class", "Empty"],
             [[p["fold"], p["n"], f4(p["qhat"]), f4(p["coverage"]), pct(p["both_rate"]), pct(p["single_rate"]), pct(p["empty_rate"])] for p in lac["per_fold"]]
             + [["pooled", lac["pooled"]["n"], "", f4(lac["pooled"]["coverage"]), pct(lac["pooled"]["both_rate"]), pct(lac["pooled"]["single_rate"]), pct(lac["pooled"]["empty_rate"])]]))
    A("")
    A("Issue class on the before-flights (randomized APS):")
    A("")
    AL(table(["Fold", "Flights", "qhat", "Coverage", "Mean set size", "Single class", "Empty"],
             [[p["fold"], p["n"], f4(p["qhat"]), f4(p["coverage"]), f3(p["mean_size"]), pct(p["single_rate"]), pct(p["empty_rate"])] for p in aps["per_fold"]]
             + [["pooled", aps["pooled"]["n"], "", f4(aps["pooled"]["coverage"]), f3(aps["pooled"]["mean_size"]), pct(aps["pooled"]["single_rate"]), pct(aps["pooled"]["empty_rate"])]]))
    A("")
    A(f"The mean set size is {f3(aps['pooled']['mean_size'])} of {im.N_CLASSES} classes.")
    A("")
    A("APS coverage by true class:")
    A("")
    AL(table(["Class", "Flights", "Coverage"], [[p["class"], p["n"], f4(p["coverage"])] for p in aps["per_class"]]))
    A("")
    A("Issue-head scores of F* seed 0 (the forward passes behind the APS sets), checked against the out-of-fold file of P8.1:")
    A("")
    AL(table(["Fold", "Before-flights", "Top-1 accuracy", "Max abs dlogit", "Max abs dR", "Reproduces P8.1"],
             [[p["fold"], p["issue_head_on_before_flights"]["n_before"], f4(p["issue_head_on_before_flights"]["top1_accuracy"]),
               p["reproduction"]["max_abs_dlogit"], p["reproduction"]["max_abs_dR"], yn(p["ok"])] for p in get(sc, REC_SCORES, "per_fold")]))
    A("")

    A("The quantiles that the service will use (" + FILE_CAL + "; alpha " + str(get(cal, FILE_CAL, "alpha")) + "):")
    A("")
    AL(table(["Procedure", "qhat", "Calibration size"],
             [[name, f4(get(cal, FILE_CAL, *path, "qhat")), get(cal, FILE_CAL, *path, "n_cal")]
              for name, path in (("LAC binary flag", ("ngafid", "lac_binary")), ("APS issue class", ("ngafid", "aps_issue")), ("RUL absolute residual", ("ncmapss_rul",)))]))
    A("")

    # 5. R9.2
    db = get(nt, REC_NTSB, "database")
    rule = get(nt, REC_NTSB, "rule")
    A("## 5. R9.2: NTSB event counts per issue class")
    A("")
    A(f"Database: {db['file']} ({db['bytes']} bytes, sha256 {db['sha256']}); the .mdb inside is dated {db['zip_member_date']}; downloaded {db['downloaded']}; "
      f"page date {db['page_date'] if db['page_date'] else 'not given'}; events {db['event_years_in_file'][0]} to {db['event_years_in_file'][1]}.")
    A("")
    A(f"Rule {rule['id']}: {rule['text']} It selects {rule['n_aircraft_records']} aircraft records in {rule['n_events']} events. "
      f"The counts file {FILE_COUNTS} has sha256 {counts_sha}, as in the record. The codes of the classes are those of DEC-71; they were fixed before any count (R8).")
    A("")
    ev_by = {c["target_class"]: c["n_events"] for c in nt_classes}
    AL(table(["Class", "Name", "NTSB codes", "Events"], [[c["target_class"], c["class"], ", ".join(c["ntsb_codes"]) if c["ntsb_codes"] else "none", c["n_events"]] for c in nt_classes]))
    A("")
    A("A count is the number of distinct events of the selected aircraft records that have a finding or occurrence matching a code of the class. It says how many events involve the "
      "same NTSB system node, not how often that part issue happened. Classes with the same codes have the same count; a class without codes has the count 0.")
    A("")
    A("Sensitivity to the rule (events per class, class 1 to " + str(im.N_CLASSES) + "):")
    A("")
    sens = get(nt, REC_NTSB, "sensitivity_to_the_rule")
    AL(table(["Variant", "Aircraft records", "Events"] + [str(k) for k in range(1, im.N_CLASSES + 1)],
             [[name, s["n_aircraft_records"], s["n_events"]] + list(s["events_per_class"]) for name, s in sens.items()]))
    A("")
    un = get(nt, REC_NTSB, "unmapped_power_plant_and_propeller_nodes")["nodes"]
    A("Power-plant and propeller finding nodes that no class code covers (aircraft records):")
    A("")
    AL(table(["Node", "Aircraft records"], [[n, v["n_aircraft_records"]] for n, v in un.items()]) if un else ["none"])
    A("")

    # 6. issue map
    A("## 6. Issue map: " + FILE_MAP)
    A("")
    AL(table(["#", "Class", "ATA chapter", "POH section", "POH page", "Expected channels", "NTSB codes", "NTSB events", "Verified"],
             [[k, e["class"], e["ata_chapter"] if e["ata_chapter"] else "none", e["poh_section"] or "none", e["poh_page"] or "none", len(e["expected_channels"]),
               ", ".join(e["ntsb_codes"]) if e["ntsb_codes"] else "none", ev_by[k], yn(e["verified"])] for k, e in enumerate(entries, start=1)]))
    A("")
    mm = ata_vs_ntsb(entries)
    if mm:
        A("Classes whose ATA chapter is not the chapter of any of their NTSB finding codes (a known mismatch, not changed):")
        A("")
        AL(table(["#", "Class", "ATA chapter", "NTSB codes"], [list(m) for m in mm]))
    else:
        A("Every class that has an ATA chapter and a finding code has the same chapter in both.")
    A("")

    # 7. envelopes
    A("## 7. Envelope limits: " + FILE_ENV)
    A("")
    A(f"Enabled: {str(cfg['enabled']).lower()}. Source document, as written in the file: {cfg['source_document']!r}.")
    A("")
    if cfg["limits"]:
        AL(table(["Channel", "Kind", "Value", "Unit", "POH section", "POH page", "Min duration (s)"],
                 [[l["channel"], l["kind"], f"{l['value']:g}", l["unit"], l["poh_section"], l["poh_page"], l.get("min_duration_s", ev.DEFAULT_MIN_DURATION_S)] for l in cfg["limits"]]))
        A("")
        A("A limit is compared with the raw channel values in the unit of configs/channels_ngafid.yaml, without a phase condition. A min duration that is not written in the file is the default.")
    else:
        A("No limit is entered.")
    A("")

    # 8. who did what
    A("## 8. How the grounding files were filled")
    A("")
    A("The POH section and page of the issue map, and the source document and the limits of the envelope file, were entered by Claude Code runs whose prompts Claude wrote, at the user's explicit "
      "request (DEC-72). `verified` was set by the user by hand. The user approved the set of limits. The ATA chapters, the expected channels and the first form of the NTSB codes are Claude's drafts "
      "from general knowledge; they were not checked against a Cessna maintenance document. `verified: true` means that the user looked at the POH page named in the entry and found the system "
      "of the class on it; it does not say more.")
    A("")

    # 9. inputs
    A("## 9. Inputs")
    A("")
    AL(table(["File", "sha256"], [[rel, sha256_file(root / rel)] for rel in INPUTS]))
    A("")

    # 10. disclosures
    A("## 10. What this does not say")
    A("")
    for s in (
        "The NGAFID coverage numbers are on DEV by leave-one-fold-out. They are not HOLDOUT numbers. The out-of-fold scores come from models whose best epoch was chosen on the same VAL part, so they are optimistic.",
        "The N-CMAPSS RUL coverage on EVAL is measured on a few units; the per-unit numbers are the honest ones (the record note says that exchangeability across the cycles of a unit does not hold).",
        "The APS sets are large for the number of classes. The issue head is weak; a large set is the price of the stated coverage.",
        "The NTSB counts are system-node counts. Several classes share one count, and the Cessna 172 rule is Claude's reading of 'Cessna 172 models'; the sensitivity table shows what other readings give. The database covers the years shown in section 5 only.",
        "The POH copy says on its first page that it is not kept current, and it is the basic analog manual. It may not match the aircraft behind the NGAFID flights; that was not checked.",
        "NGAFID does not state units. The unit of each channel comes from the units row of the Garmin G1000 datalog format, as written in configs/channels_ngafid.yaml, so the dataset itself does not establish it. The envelope checker compares raw numbers.",
        "An envelope limit has no phase condition and, unless the file says otherwise, a duration of one sample at 1 Hz. A limit can fire in a phase where the value is normal; that is a question for the service phase.",
    ):
        A("- " + s)
    A("")
    return "\n".join(L)


def main(argv=None, root=ROOT):
    ap = argparse.ArgumentParser(description="Make docs/results/G1.md from the P9 records.")
    ap.add_argument("--out", default=None)
    ap.add_argument("--check", action="store_true", help="compare docs/results/G1.md with what the records give now; exit 1 if they differ")
    a = ap.parse_args(argv)
    try:
        text = build(root)
    except Stop as e:
        print("STOP:", e)
        return 1
    except (KeyError, TypeError, IndexError, ValueError) as e:
        print(f"STOP: a record does not have the shape this script reads ({type(e).__name__}: {e}). Nothing was written.")
        return 1
    out = Path(a.out) if a.out else Path(root) / OUT
    if a.check:
        same = out.is_file() and out.read_text(encoding="utf-8") == text
        print(f"{out}: {'the same as the records give now' if same else 'DIFFERENT from what the records give now (or missing)'}")
        return 0 if same else 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    first = [ln for ln in text.splitlines() if ln.startswith("| G9.") or ln.startswith("| R9.")]
    print(f"wrote {out} ({len(text.splitlines())} lines)")
    for ln in first:
        print("  " + ln)
    return 0


if __name__ == "__main__":
    sys.exit(main())
