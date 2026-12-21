"""P8.18, R8.3: Table AU1 as Markdown (docs/results/AU1.md), from the record of audit.p8e_core.run_clean_audit and the context rows. No number is made here.

The fixed reading notes at the end were written before any clean number existed (DEC-65 (l)); they do not depend on the numbers.
"""
from __future__ import annotations

import math

from audit import status as st

STATUS_ORDER = (st.VALIDATED, st.CONTEXT_DRIVEN, st.INCONCLUSIVE)

# The leakage gap of R3.2 (Table B1, AUROC RANDOM minus DEV; the phase 3 status record of the build (not in this tree)). Not parsed or recomputed (DEC-65 (i)); the four spellings are looked for in docs/results/B1.md.
P3_LEAKAGE = {
    "A0": {"dev": "0.8120", "random": "0.8220", "gap": "+0.0100"},
    "InceptionTime": {"dev": "0.8067", "random": "0.8200", "gap": "+0.0132"},
}

NOTES = [
    "A verdict in this table is the output of the locked procedure (Table P8-A with the thresholds of lock-P8a) on clean flights. There is no ground truth for these flights. It is not an accuracy of the audit.",
    "The thresholds were fitted in sample on 7 planted instances of 3 kinds. With them the z test and the loudness precondition do not act; the matched-pair drop (against 0.02) and m (against 0.7, band 0.05) do (DEC-64 d, DEC-65 l 2).",
    "The matched-pair drop is a difference of two balanced accuracies on about half the flights. In the calibration the unplanted-profile instances had drops with a sample sd of 0.0114 (DEC-65 l 3). A pass or a fail at 0.02 can come from sampling. Classes with few before-flights are noisier still; a class verdict that comes from the drop alone is weak evidence.",
    "A median m close to 0.65 or 0.75 is a fragile call: the cut-offs sat in small gaps between the calibration instances (DEC-65 l 4).",
    "A matched pair is two similar-looking flights of one VAL part, not two flights of one aircraft (DEC-59 b). The identity probe is not available.",
    "The four folds are four models with different R spaces, trained on overlapping TRAIN flights, seed 0. The number of folds with a status is a count, not an independent replication. The pooled row mixes R spaces, is a summary, and no rule reads it.",
    "The status of a flight combines its fold's binary-task class audit with its own m. A validity status is meaningful for a flagged flight; the groupings by label and by flag are shown for that reason.",
    "Nothing here is rerun to get another verdict (R7), and nothing is recalibrated from it (DEC-65 m).",
]


def _f(v, nd=4, sign=False):
    if v is None:
        return "-"
    if isinstance(v, float) and math.isnan(v):
        return "nan"
    if isinstance(v, float) and math.isinf(v):
        return "+inf" if v > 0 else "-inf"
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def _g(v, nd=3):
    """z and the like: fixed decimals, or inf."""
    return _f(v, nd)


def _counts(c):
    return " / ".join(str(c[k]) for k in STATUS_ORDER)


def _verdict_cell(e):
    return f"{e['class_audit']} (step {e['step']})"


def _binary_row(r):
    e = r["binary_task"]
    s, m = e["stats"], e["m"]
    if not e["audited"]:
        return f"| {r['fold']} | {r['n']} | {r['n_before']} | {_f(r['auroc'])} | {_f(r['ba'])} | not run | | | | | | {_verdict_cell(e)} | {e['status']} |"
    q = f"{_f(m['median'], 3)} ({_f(m['q25'], 3)} to {_f(m['q75'], 3)})"
    return (f"| {r['fold']} | {r['n']} | {r['n_before']} | {_f(r['auroc'])} | {_f(r['ba'])} | {_g(s['z'], 2)} | {_f(s['r_eff'], 2)} | {_f(s['loudness'], 4)} | "
            f"{_f(s['mp_drop'], 4, True)} ({s['matched']['n_pairs']} pairs) | {m['n_undefined']} | {q} | {_verdict_cell(e)} | {e['status']} |")


def _class_row(fold, e):
    if not e["audited"]:
        return f"| {e['class']} | {fold} | {e['n_before_raw']} | {e['n_before']} | not run | | | | | | {_verdict_cell(e)} | {e['status']} |"
    s, m = e["stats"], e["m"]
    return (f"| {e['class']} | {fold} | {e['n_before_raw']} | {e['n_before']} | {_g(s['z'], 2)} | {_f(s['r_eff'], 2)} | {_f(s['loudness'], 4)} | "
            f"{_f(s['mp_drop'], 4, True)} ({s['matched']['n_pairs']}) | {_f(m['median'], 3)} | {m['n_undefined']} | {_verdict_cell(e)} | {e['status']} |")


def _controls_lines(ctrl):
    if not ctrl:
        return ["- Operational-only ceiling and monitoring-only AUROC: the controls record could not be read."]
    out = []
    names = {"oponly": "Operational-only AUROC (the confound ceiling, R8.2)", "mononly": "Monitoring-only AUROC (R8.2)"}
    for k in ("oponly", "mononly"):
        s = ctrl["r8_2"].get(k)
        if not s:
            out.append(f"- {names[k]}: not in the record.")
            continue
        folds = ", ".join(f"fold {f}: {_f(v)}" for f, v in s["auroc_by_fold"].items())
        out.append(f"- {names[k]}: mean {_f(s['auroc_mean'])}, sd {_f(s['auroc_sd'])} over {s['n_folds']} folds ({folds}).")
    f = ctrl.get("fstar_reference") or {}
    if f:
        out.append(f"- F* on the same folds: mean {_f(f.get('auroc_mean'))}, sd {_f(f.get('auroc_sd'))} ("
                   + ", ".join(f"fold {k}: {_f(v)}" for k, v in (f.get("auroc_by_fold") or {}).items()) + ").")
    out.append("- These are AUROC on the VAL parts (development numbers, one seed; VAL also picks the best epoch). The record has no balanced accuracy for the control runs.")
    return out


def _leak_lines(b1):
    out = []
    for name, v in P3_LEAKAGE.items():
        out.append(f"- {name}: RANDOM {v['random']} minus DEV {v['dev']} = {v['gap']} AUROC (R3.2, Table B1, mean over 4 folds).")
    out.append("- F*: not measured (R5.3 was not produced; the F* RANDOM leakage runs were removed by DEC-43).")
    if b1 is None:
        out.append("- Check against docs/results/B1.md: not done.")
    elif b1["missing"]:
        out.append(f"- Check against docs/results/B1.md: found {', '.join(b1['found']) or 'none'}; NOT found: {', '.join(b1['missing'])}. These numbers are from the phase 3 status record of the build (not in this tree) and were not matched in full.")
    else:
        out.append("- Check against docs/results/B1.md: all four AUROC spellings (0.8120, 0.8220, 0.8067, 0.8200) are in the file. The gaps are as in the phase 3 status record of the build (not in this tree) and are not recomputed here.")
    return out


def to_markdown(rec, ctx):
    L = []
    th = ctx["thresholds"]
    L += ["# AU1: clean audit of the F* out-of-fold data (R8.3, DEC-65)", "",
          "Made by `python -m audit.run_clean`. Read DEC-65 before reading a number here. No threshold, statistic, class list or grouping was chosen after these numbers were seen.", "",
          "## Thresholds and settings (locked in lock-P8a)", "",
          f"Z_STAR {th['Z_STAR']}, REFF_STAR {th['REFF_STAR']}, LOUD_STAR {th['LOUD_STAR']}, DELTA_STAR {th['DELTA_STAR']}, TAU_STAR {th['TAU_STAR']}; "
          f"MIN_CLASS_FLIGHTS {ctx['constants']['MIN_CLASS_FLIGHTS']}, ATTR_BAND {ctx['constants']['ATTR_BAND']}. Thresholds file sha256 {th['sha256']}, listed in {th['locked_in']}.", "",
          f"Integrated gradients: {ctx['ig']['rule']}, {ctx['ig']['nodes']} nodes, baseline 0, fp32. The R and the probabilities are the fp32 pass of runs/P8_oof (P8.1).", "",
          "## 1. Context rows", ""]
    L += ["Leakage gap (from P3; F* was not measured):", ""] + _leak_lines(ctx.get("b1_check")) + ["", "Confound ceiling and monitoring-only model:", ""] + _controls_lines(ctx.get("controls")) + [""]
    L += ["## 2. Binary-task class audit, per fold (primary)", "",
          "Status order in the last counts: VALIDATED / CONTEXT-DRIVEN / INCONCLUSIVE. m is the median of the per-flight monitoring share over the before-flights, with the quartiles; the column before it counts flights with an undefined m.", "",
          "| Fold | Flights | Before | AUROC | BA | z | R_eff | Loudness | Matched-pair drop | m undefined | m median (q25 to q75) | Class audit | Status |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    L += [_binary_row(r) for r in rec["folds"]]
    L += ["", f"Folds by status (VALIDATED / CONTEXT-DRIVEN / INCONCLUSIVE): {_counts(rec['binary_task_folds'])} of {rec['binary_task_folds']['n']}. No combined verdict over the folds is defined.", ""]
    L += ["## 3. Issue-class audits, per fold (primary)", "",
          "A class is audited against all after-flights of its fold when it has at least MIN_CLASS_FLIGHTS before-flights among the audit rows; otherwise it is INCONCLUSIVE at step 1 and \"not run\". "
          "The matched-pair drop column shows the number of pairs in brackets.", "",
          "| Class | Fold | Before (all) | Before (audit rows) | z | R_eff | Loudness | Matched-pair drop | m median | m undefined | Class audit | Status |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = sorted(((e["class"], r["fold"], e) for r in rec["folds"] for e in r["classes"]), key=lambda t: (t[0], t[1]))
    L += [_class_row(f, e) for _, f, e in rows]
    L += ["", "Folds by status per class (VALIDATED / CONTEXT-DRIVEN / INCONCLUSIVE):", "", "| Class | Folds with the class | Folds audited | VALIDATED / CONTEXT-DRIVEN / INCONCLUSIVE |", "|---|---|---|---|"]
    for cl, v in rec["by_class"].items():
        L.append(f"| {cl} | {v['n_folds_present']} | {v['n_folds_audited']} | {_counts(v['verdicts'])} |")
    p = rec["pooled"]
    ps, pm_ = p["stats"], p["m"]
    L += ["", "## 4. Pooled over four fold models (secondary; a summary, no rule reads it)", "",
          "| Audit | Audit rows | Before | z | R_eff | Loudness | Matched-pair drop | m median (q25 to q75) | Class audit | Status |", "|---|---|---|---|---|---|---|---|---|---|",
          f"| {p['label']} | {ps['n_rows']} | {ps['n_before']} | {_g(ps['z'], 2)} | {_f(ps['r_eff'], 2)} | {_f(ps['loudness'], 4)} | {_f(ps['mp_drop'], 4, True)} ({ps['n_pairs']} pairs) | "
          f"{_f(pm_['median'], 3)} ({_f(pm_['q25'], 3)} to {_f(pm_['q75'], 3)}) | {_verdict_cell(p)} | {p['status']} |", "",
          p["note"] + ".", "", "## 5. Status of each DEV flight", "",
          "Table P8-A steps 4 to 6 with the flight's own m after the binary-task class audit of its fold. Every one of the DEV flights has a status (docs/results/P8_flight_status.csv).", "",
          "| Group | Flights | VALIDATED | CONTEXT-DRIVEN | INCONCLUSIVE |", "|---|---|---|---|---|"]
    sc = rec["status_counts"]

    def srow(name, c):
        return f"| {name} | {c['n']} | {c[st.VALIDATED]} | {c[st.CONTEXT_DRIVEN]} | {c[st.INCONCLUSIVE]} |"

    L.append(srow("all", sc["all"]))
    L += [srow(f"fold {k}", c) for k, c in sc["by_fold"].items()]
    L += [srow("before-flights", sc["by_label"]["before"]), srow("after-flights", sc["by_label"]["after"]), srow("flagged (probability >= 0.5)", sc["by_flag"]["flagged"]),
          srow("not flagged", sc["by_flag"]["not_flagged"])]
    ip = rec["identity_probe"]
    L += ["", "## 6. Identity probe (P8.17)", "", "Not available. " + ip["reason"] + ".", "", "## 7. How to read this (written before the numbers, DEC-65 l)", ""]
    L += [f"- {n}" for n in NOTES]
    L.append("")
    return "\n".join(L)
