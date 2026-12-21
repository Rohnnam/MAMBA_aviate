"""P6.10, P6.13 (R6.1, R6.4). Table PB1 and Rule C1. PLAN P6, DEC-50 (e), (f), (g), DEC-53.

    python -m audit.pb1

For each of the 9 models (F*-N seeds 0 to 2, A0-N seeds 0 to 2, C1, F1, F2) and each tap (ctx, h1..h4, R; A0-N has no ctx) the probe of audit.probes is fitted
on the 6 dev units (LOUO penalty) and scored on the EVAL cycles, against 13 targets: theta_j (3), theta_tilde_j (3), c, the 6 W summaries. The headline
R2_theta_tilde is the mean of the 3 theta_tilde_j R2, with the joint permutation p (DEC-50 e). Fc accuracy: n/a (the dev units have one flight class).
Two EVAL rows for every cell (AMD-8): "eval" = the 3 EVAL units (headline), "secondary" = unit 11 only.
Next to every R2 the file shows the median and the 95th percentile of its permutation null (reporting only: R2 has no lower bound on EVAL, so the
reader needs to see where "no signal" sits). p-values are per cell and are NOT corrected for the number of cells.

Rule C1 (Table P6, DEC-50 f) on the R tap: condition 1 = headline p < P_SIG for F*-N seeds 0, 1, 2; condition 2 = mean headline R2 of F*-N minus the largest
headline R2 of C1, F1, F2 >= CLAIM1_MARGIN. The same rule on the unit-11 row is R6.4b. The value is a finding, not a claim status.

Also written: docs/results/PB2_plan.json, the inputs of the causal check (block, direction, sigma, expected sign), made here because this process holds
theta; audit/causal.py never loads theta (G6.3).

No probe of a model is run unless docs/results/PB_checks.json says G6.1 and G6.2 passed (the order of DEC-50 j).
NumPy and PyYAML only (R10). No torch.

Exit code 0: done. 2: STOP (a file is missing or disagrees with another, or G6.1 / G6.2 are not on record as passed).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from audit import controls, targets
from audit.probes import Probe, constants
from audit.synthetic import eval_groups

ROOT = Path(__file__).resolve().parents[1]
REPS_DIR = "runs/P6_reps"
EVAL_CODE = 2  # data.ncmapss.SPLIT_CODE["eval"]; TRAIN 0 and VAL 1 are dev
TAP_ORDER = ["ctx", "h1", "h2", "h3", "h4", "R"]
MODELS = [  # (model id, kind): the order of audit.extract.all_specs()
    ("FstarN_ds02_s0", "fstar"), ("FstarN_ds02_s1", "fstar"), ("FstarN_ds02_s2", "fstar"),
    ("A0N_ds02_s0", "a0"), ("A0N_ds02_s1", "a0"), ("A0N_ds02_s2", "a0"),
    ("C1_ds02_s0", "c1"), ("F1_ds02_s0", "f1"), ("F2_ds02_s0", "f2"),
]  # fmt: skip
TAPS_OF_KIND = {"fstar": TAP_ORDER, "c1": TAP_ORDER, "f1": TAP_ORDER, "f2": TAP_ORDER, "a0": TAP_ORDER[1:]}
FSTAR_SEEDS = ["FstarN_ds02_s0", "FstarN_ds02_s1", "FstarN_ds02_s2"]
COMPARATORS = ["C1_ds02_s0", "F1_ds02_s0", "F2_ds02_s0"]
CAUSAL_MODEL = "FstarN_ds02_s0"
CAUSAL_BLOCKS = ["h1", "h2", "h3"]  # the non-final health blocks (D18)
GROUPS = ("eval", "secondary")
GROUP_LABEL = {"eval": "3 EVAL units (headline row)", "secondary": "unit 11 only (secondary row)"}
FC_NOTE = "n/a: the dev units have one flight class, a classifier cannot be fit (AMD-8)"
PLAN_NAME = "PB2_plan.json"


# ---------------------------------------------------------------------------------------------- files


def read_rep_manifest(path):
    """{file name: SHA-256} of docs/results/P6_representations.sha256."""
    if not Path(path).is_file():
        raise targets.InputMismatch(f"{path} is missing. The P6b run (scripts/run_p6b.sh at tag v1.0.1) must have been done first.")
    return targets.read_manifest(path)


def load_rep(model_id, kind, reps_dir, digests, data):
    """The arrays of one representation file. Its SHA-256 must be the one in the manifest, and its cycles must be those of the targets."""
    path = Path(reps_dir) / f"{model_id}.npz"
    if not path.is_file():
        raise targets.InputMismatch(f"{path} is missing. The P6b run (scripts/run_p6b.sh at tag v1.0.1) must have been done first.")
    want = digests.get(path.name)
    if want is None:
        raise targets.InputMismatch(f"{path.name} is not in the representation manifest")
    got = targets.sha256_file(path)
    if got != want:
        raise targets.InputMismatch(f"{path} differs from the representation manifest (SHA-256 {got[:12]}..., manifest {want[:12]}...)")
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files if k != "meta"}
        meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
    for k in ("unit", "cycle", "fc"):
        if k not in arrays or not np.array_equal(arrays[k], getattr(data, k)):
            raise targets.InputMismatch(f"{path.name}: '{k}' differs from the targets (another order, or another model file)")
    if "split" not in arrays or not np.array_equal(arrays["split"] != EVAL_CODE, data.dev):
        raise targets.InputMismatch(f"{path.name}: the split differs from the dev / EVAL rows of the targets")
    taps = {t: np.asarray(arrays[t], dtype=np.float64) for t in TAPS_OF_KIND[kind] if t in arrays}
    if sorted(taps) != sorted(TAPS_OF_KIND[kind]):
        raise targets.InputMismatch(f"{path.name}: taps {sorted(t for t in TAP_ORDER if t in arrays)}, expected {TAPS_OF_KIND[kind]}")
    for t, a in taps.items():
        if a.shape != (data.n, a.shape[1]) or a.shape[1] != 64 or not np.isfinite(a).all():
            raise targets.InputMismatch(f"{path.name}: tap {t} has shape {a.shape} or values that are not finite")
    return {"taps": taps, "y": np.asarray(arrays["y"], dtype=np.float64), "rul": np.asarray(arrays["rul"], dtype=np.float64), "sha256": got, "meta": meta}


def check_gates(path, inp):
    """No probe of a model before G6.1 and G6.2 are on record as passed, with the W-summary file that is used now (DEC-50 j)."""
    p = Path(path)
    if not p.is_file():
        raise targets.InputMismatch(f"{p} is missing. G6.1 and G6.2 must be run first (the P6c run, scripts/run_p6c.sh at tag v1.0.1).")
    d = json.loads(p.read_text(encoding="utf-8"))
    if not (d.get("g62", {}).get("pass") is True and d.get("g61", {}).get("pass") is True):
        raise targets.InputMismatch(f"{p} does not say that G6.1 and G6.2 passed. P6 stops; no model is probed (R6).")
    if d.get("wsum_sha256") != inp["wsum_sha256"]:
        raise targets.InputMismatch(f"{p} was made with another W-summary file than the one in use")


# ---------------------------------------------------------------------------------------------- the cells


def run_cell(rep, data, y_cols, perms, groups):
    """One representation, all 13 targets, both EVAL rows. Returns {group: record}."""
    probe = Probe(rep, data.unit, data.dev_units)
    if not np.array_equal(probe.dev, data.dev):
        raise AssertionError("the dev rows of the probe differ from the dev rows of the targets")
    res = controls.permutation_test(probe, y_cols[data.dev], y_cols[~data.dev], groups, perms)
    out = {}
    for g, r in res.items():
        hl_r2, hl_p = controls.headline(r, targets.TILDE_COLS)
        hl_null = r["null"][:, targets.TILDE_COLS].mean(axis=1)
        out[g] = {
            "r2": r["r2"].tolist(), "p": r["p"].tolist(),
            "null_median": np.median(r["null"], axis=0).tolist(), "null_q95": np.quantile(r["null"], 0.95, axis=0).tolist(),
            "headline": {"r2": hl_r2, "p": hl_p, "null_median": float(np.median(hl_null)), "null_q95": float(np.quantile(hl_null, 0.95))},
        }  # fmt: skip
    return out


def rule_c1(headlines, p_sig=None, margin=None):
    """Rule C1 on the R tap. headlines: {model id: {group: {"r2", "p"}}}. Returns {group: record}; ['eval'] is C1 (R6.4), ['secondary'] is R6.4b."""
    c = constants()
    p_sig = c["P_SIG"] if p_sig is None else p_sig
    margin = c["CLAIM1_MARGIN"] if margin is None else margin
    out = {}
    for g in GROUPS:
        p_by_seed = {m: float(headlines[m][g]["p"]) for m in FSTAR_SEEDS}
        mean_f = float(np.mean([headlines[m][g]["r2"] for m in FSTAR_SEEDS]))
        comp = {m: float(headlines[m][g]["r2"]) for m in COMPARATORS}
        best = max(comp, key=comp.get)
        diff = mean_f - comp[best]
        cond1 = all(p < p_sig for p in p_by_seed.values())
        cond2 = bool(diff >= margin)
        out[g] = {
            "p_by_seed": p_by_seed, "cond1": bool(cond1), "mean_r2_fstar": mean_f, "r2_by_seed": {m: float(headlines[m][g]["r2"]) for m in FSTAR_SEEDS},
            "comparator_r2": comp, "max_comparator": best, "difference": float(diff), "margin": float(margin), "cond2": cond2, "c1": bool(cond1 and cond2),
        }  # fmt: skip
    return out


# ---------------------------------------------------------------------------------------------- the plan of the causal check (DEC-50 g)


def round_floats(obj, nd=6):
    """Records are written with 6 decimals so that a re-run gives the same bytes."""
    if isinstance(obj, dict):
        return {k: round_floats(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [round_floats(v, nd) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), nd)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def sig_floats(obj, digits=10):
    """Numbers of the plan keep 10 significant digits (a dimension with a small deviation must not be rounded to 6 decimals)."""
    if isinstance(obj, dict):
        return {k: sig_floats(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sig_floats(v, digits) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(f"{float(obj):.{digits}g}")
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def causal_plan(cell_results, reps, data, y):
    """For each varying component j: the block among h1..h3 of F*-N seed 0 with the highest EVAL R2 of theta_tilde_j (first on a tie), the unit direction u of
    its probe (standardized space), sigma, and the expected sign sign(corr(theta_j, Y)) on the dev cycles. Everything is a function of dev and EVAL
    representations and targets; the model is not touched here."""
    consts = constants()
    comps = []
    for j, name in enumerate(data.theta_names):
        col = targets.TILDE_COLS[j]
        r2_by_block = {b: float(cell_results[CAUSAL_MODEL][b]["eval"]["r2"][col]) for b in CAUSAL_BLOCKS}
        best = max(CAUSAL_BLOCKS, key=lambda b: r2_by_block[b])
        probe = Probe(reps[CAUSAL_MODEL]["taps"][best], data.unit, data.dev_units)
        coef, _, ridge_alpha = probe.fit_coef(data.theta_tilde[data.dev][:, j])
        norm = float(np.linalg.norm(coef))
        if not np.isfinite(norm) or norm <= 0:
            raise targets.InputMismatch(f"the probe of {name} on {best} has a zero coefficient vector, there is no direction to add")
        u = np.round(coef / norm, 12)
        sigma = float((probe.z_dev @ u).std())  # standard deviation over the dev cycles of the standardized block output projected on u
        corr = float(np.corrcoef(data.theta[data.dev][:, j], y[data.dev])[0, 1])
        if not np.isfinite(corr) or corr == 0.0:
            raise targets.InputMismatch(f"corr(theta_{name}, Y) on the dev cycles is {corr}: there is no expected sign")
        comps.append({
            "component": str(name), "block": best, "r2_theta_tilde_by_block": r2_by_block, "highest_r2_is_negative": bool(r2_by_block[best] < 0),
            "ridge_alpha": float(ridge_alpha), "u": u.tolist(), "dev_mean": probe.mean_.tolist(), "dev_std": probe.std_.tolist(), "sigma": sigma,
            "corr_theta_y_dev": corr, "expected_sign": int(np.sign(corr)),
        })  # fmt: skip
    return {"model_id": CAUSAL_MODEL, "rep_sha256": reps[CAUSAL_MODEL]["sha256"], "alphas": list(consts["CAUSAL_ALPHAS"]), "components": comps}


# ---------------------------------------------------------------------------------------------- records


def _cell(r2, p):
    s = f"{r2:.3f} ({p:.3f})"
    return f"**{s}**" if p < 0.05 else s


def _table(info, group, cols, title):
    names = info["target_names"]
    head = "| Model | Tap | " + " | ".join(names[c] for c in cols) + " |"
    lines = [f"#### {title}", "", head, "|---|---|" + "---|" * len(cols)]
    for mid, rec in info["models"].items():
        for tap, cells in rec["taps"].items():
            g = cells[group]
            lines.append(f"| {mid} | {tap} | " + " | ".join(_cell(g["r2"][c], g["p"][c]) for c in cols) + " |")
    return lines + [""]


def pb1_markdown(info):
    cols_theta, cols_tilde = targets.THETA_COLS, targets.TILDE_COLS
    cols_cw = [targets.C_COL] + targets.W_COLS
    L = [
        "# PB1: probe bench, Table PB1 (R6.1) and Rule C1 (R6.4)", "",
        "Written by `python -m audit.pb1` (DEC-50, DEC-53). RECORD values. Nothing here was changed to get a result (R6). "
        f"Ridge probe on 6 dev units (LOUO penalty), scored on EVAL cycles. N_PERM {info['n_perm']}. A cell is `R2 (p)`; **bold** = p < 0.05.", "",
        "How to read this table:", "",
        "- p-values are per cell and are NOT corrected for the number of cells (about 1,400 cells in this file).",
        "- R2 is computed around the mean of the EVAL rows it is scored on and has no lower bound. A representation with no signal scores clearly below 0 on EVAL "
        "(DEC-52 / PB_checks.md). The null median and the null 95th percentile next to every headline R2 show where \"no signal\" sits.",
        "- The headline R2 of theta_tilde is the mean of the 3 component R2, with the joint permutation p. One component can pull the mean down.",
        "- theta_tilde is health beyond elapsed cycles and the flight profile (the 6 W summaries), not beyond flight class (AMD-8). Unit 14 is outside the dev "
        "range of the W summaries on every cycle (PB_checks.md): part of its theta_tilde may be extrapolation, not health. Unit 11 is the only EVAL unit inside "
        "the dev range. The unit-11 row has little power (PB_checks.md, S1).",
        f"- Fc accuracy: {FC_NOTE}.",
        "- The dev cycles of the 4 TRAIN units are cycles the models were trained on (DEC-50 a).", "",
        "## Rule C1 (R6.4) and R6.4b", "",
    ]  # fmt: skip
    for g, label in (("eval", "R6.4, 3 EVAL units (headline row)"), ("secondary", "R6.4b, unit 11 only")):
        r = info["rule_c1"][g]
        L += [
            f"### {label}: C1 = **{str(r['c1']).upper()}**", "",
            f"- Condition 1 (headline p < {info['p_sig']} for F*-N seeds 0, 1, 2): {str(r['cond1']).upper()}. p by seed: "
            + ", ".join(f"{m.split('_')[-1]} {p:.3f}" for m, p in r["p_by_seed"].items()) + ".",
            f"- Condition 2 (mean F*-N R2 minus the largest R2 of C1, F1, F2 >= {r['margin']}): {str(r['cond2']).upper()}. "
            f"F*-N R2 by seed " + ", ".join(f"{v:.3f}" for v in r["r2_by_seed"].values()) + f", mean {r['mean_r2_fstar']:.3f}. "
            f"Comparators: " + ", ".join(f"{m.split('_')[0]} {v:.3f}" for m, v in r["comparator_r2"].items())
            + f". Largest: {r['max_comparator'].split('_')[0]}. Difference {r['difference']:.3f}.", "",
        ]  # fmt: skip
    L += [
        "Rule C1 is a finding. It does not change the status of Claim 1 (PLAN P11). Condition 2 compares R2 values that may all be negative: "
        "it can be TRUE with every R2 below 0, because the comparators sit on a lower floor. Condition 1 is the test against the permutation null.", "",
        "## Headline: R2 of theta_tilde (mean of the 3 components), both EVAL rows", "",
        "| Model | Tap | R2 (3 EVAL units) | p | null median / 95th pct | R2 (unit 11) | p (unit 11) | null median / 95th pct (unit 11) |",
        "|---|---|---|---|---|---|---|---|",
    ]  # fmt: skip
    for mid, rec in info["models"].items():
        for tap, cells in rec["taps"].items():
            a, b = cells["eval"]["headline"], cells["secondary"]["headline"]
            sa = "**" if a["p"] < info["p_sig"] else ""
            sb = "**" if b["p"] < info["p_sig"] else ""
            L.append(f"| {mid} | {tap} | {sa}{a['r2']:.3f}{sa} | {sa}{a['p']:.3f}{sa} | {a['null_median']:.3f} / {a['null_q95']:.3f} | "
                     f"{sb}{b['r2']:.3f}{sb} | {sb}{b['p']:.3f}{sb} | {b['null_median']:.3f} / {b['null_q95']:.3f} |")  # fmt: skip
    L.append("")
    L += ["## Inputs of the causal check (R6.2, F*-N seed 0)", "",
          "The block of each component is the one among h1 to h3 with the highest EVAL R2 of theta_tilde_j (3 EVAL units). The check in PB2.md is run also when that R2 is negative.", "",
          "| Component | Block | R2 h1 / h2 / h3 | Highest R2 negative | Ridge penalty | Expected sign |", "|---|---|---|---|---|---|"]  # fmt: skip
    for c in info["causal_inputs"]:
        r2 = c["r2_theta_tilde_by_block"]
        L.append(f"| {c['component']} | {c['block']} | {r2['h1']:.3f} / {r2['h2']:.3f} / {r2['h3']:.3f} | {'YES' if c['highest_r2_is_negative'] else 'no'} | {c['ridge_alpha']:.4g} | {c['expected_sign']:+d} |")
    L.append("")
    for g in GROUPS:
        L += [f"## Components and other targets: {GROUP_LABEL[g]}", ""]
        L += _table(info, g, cols_tilde, "theta_tilde_j (beyond cycles and flight profile)")
        L += _table(info, g, cols_theta, "theta_j (raw health parameter)")
        L += _table(info, g, cols_cw, "c (cycle number) and the 6 W summaries")
    return "\n".join(L)


def pb4_markdown(info):
    L = ["# PB4: Rule C1 (R6.4)", "", "Written by `python -m audit.pb1` (DEC-53). RECORD. The numbers are in PB1.md/json.", ""]
    for g, label in (("eval", "R6.4, 3 EVAL units"), ("secondary", "R6.4b, unit 11 only")):
        r = info["rule_c1"][g]
        L.append(f"- {label}: C1 = {str(r['c1']).upper()} (condition 1 {str(r['cond1']).upper()}, condition 2 {str(r['cond2']).upper()}; difference {r['difference']:.3f}, margin {r['margin']}).")
    L += ["", "Rule C1 is a finding. It does not change the status of Claim 1 (PLAN P11).", ""]
    return "\n".join(L)


def _write(path, text):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")


def write_json(path, obj, plan=False, compact=False):
    obj = sig_floats(obj) if plan else round_floats(obj)
    _write(path, json.dumps(obj, separators=(",", ":")) + "\n" if compact else json.dumps(obj, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------- main


def run_all(data, reps, perms, groups, say=print):
    """Cells of all models and taps: {model: {tap: {group: record}}}."""
    _, y_cols = data.columns()
    results = {}
    for mid, kind in MODELS:
        t0 = time.time()
        results[mid] = {tap: run_cell(reps[mid]["taps"][tap], data, y_cols, perms, groups) for tap in TAPS_OF_KIND[kind]}
        say(f"  {mid}: {len(results[mid])} taps, {time.time() - t0:.0f} s")
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(prog="audit.pb1")
    ap.add_argument("--cache-dir")
    ap.add_argument("--splits")
    ap.add_argument("--wsum")
    ap.add_argument("--manifest", default=str(ROOT / "docs" / "results" / "P6_inputs.sha256"))
    ap.add_argument("--reps-dir", default=str(ROOT / REPS_DIR))
    ap.add_argument("--reps-manifest", default=str(ROOT / "docs" / "results" / "P6_representations.sha256"))
    ap.add_argument("--checks", default=str(ROOT / "docs" / "results" / "PB_checks.json"))
    ap.add_argument("--out-dir", default=str(ROOT / "docs" / "results"))
    args = ap.parse_args(argv)

    t0 = time.time()
    try:
        inp = targets.load_inputs(args.cache_dir, args.splits, args.wsum, args.manifest)
        check_gates(args.checks, inp)  # before any representation is read
        data = targets.build_targets(inp)
        groups, sec_unit = eval_groups(data)
        digests = read_rep_manifest(args.reps_manifest)
        reps = {mid: load_rep(mid, kind, args.reps_dir, digests, data) for mid, kind in MODELS}
        y = reps[CAUSAL_MODEL]["y"]
    except (targets.InputMismatch, FileNotFoundError, AssertionError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"STOP: {exc}")
        return 2
    consts = constants()
    print(f"G6.1 and G6.2 are on record as passed. {len(reps)} representation files read, SHA-256 equal to the manifest. {data.n} cycles, EVAL units {data.eval_units}, secondary row = unit {sec_unit}.")
    perms = controls.make_permutations(data.unit[data.dev], consts["N_PERM"])
    names, _ = data.columns()
    try:
        results = run_all(data, reps, perms, groups)
        c1 = rule_c1({mid: {g: results[mid]["R"][g]["headline"] for g in GROUPS} for mid, _ in MODELS})
        plan = causal_plan(results, reps, data, y)
    except (targets.InputMismatch, AssertionError, ValueError) as exc:
        print(f"STOP: {exc}")
        return 2
    info = {
        "n_perm": consts["N_PERM"], "p_sig": consts["P_SIG"], "secondary_unit": sec_unit, "target_names": names, "fc_accuracy": FC_NOTE,
        "wsum_sha256": inp["wsum_sha256"], "rep_sha256": {mid: reps[mid]["sha256"] for mid, _ in MODELS},
        "models": {mid: {"kind": kind, "taps": results[mid]} for mid, kind in MODELS}, "rule_c1": c1,
        "causal_inputs": [{k: c[k] for k in ("component", "block", "r2_theta_tilde_by_block", "highest_r2_is_negative", "ridge_alpha", "expected_sign")} for c in plan["components"]],
    }  # fmt: skip
    out = Path(args.out_dir)
    _write(out / "PB1.md", pb1_markdown(info))
    write_json(out / "PB1.json", info, compact=True)
    _write(out / "PB4.md", pb4_markdown(info))
    write_json(out / "PB4.json", {"rule_c1": c1})
    write_json(out / PLAN_NAME, plan, plan=True)

    print("\nHeadline R2 of theta_tilde on the R tap (mean of the 3 components): R2 (p), null median | unit 11: R2 (p), null median")
    for mid, _ in MODELS:
        a, b = results[mid]["R"]["eval"]["headline"], results[mid]["R"]["secondary"]["headline"]
        print(f"  {mid:16s} {a['r2']:7.3f} ({a['p']:.3f}), null {a['null_median']:6.3f} | {b['r2']:7.3f} ({b['p']:.3f}), null {b['null_median']:6.3f}")
    for g, label in (("eval", "Rule C1 (3 EVAL units)"), ("secondary", "R6.4b (unit 11)")):
        r = c1[g]
        print(f"{label}: C1 = {str(r['c1']).upper()}  (condition 1 {str(r['cond1']).upper()}, condition 2 {str(r['cond2']).upper()}, difference {r['difference']:.3f}, margin {r['margin']})")
    for comp in plan["components"]:
        print(f"causal plan {comp['component']}: block {comp['block']} (R2 {comp['r2_theta_tilde_by_block']}), expected sign {comp['expected_sign']:+d}")
    print(f"\nPB1 done. Records in {out}. {time.time() - t0:.0f} s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
