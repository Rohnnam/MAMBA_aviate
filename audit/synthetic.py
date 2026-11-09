"""P6.9, G6.1, G6.2. Synthetic checks of the probe bench. PLAN P6 Table P6-A as changed by AMD-7 (DEC-50), DEC-50 (i), DEC-52.

No model output is used. The representations are made of a real target and noise, d = 64 (d_model of F*), one row per cycle of the model file.

    v          unit vector, numpy default_rng(0).standard_normal(64) / norm
    noise k    default_rng(1000 + k).standard_normal((n_cycles, 64))
    z()        z-score with the mean and the standard deviation of the dev cycles
    a          sqrt(SYNTH_R2_TARGET / (1 - SYNTH_R2_TARGET))

    S1  for each varying component j, ONE draw (k = 0): z(theta_tilde_j) * a * v + noise. Target: theta_tilde_j. EVAL p < P_SIG for all 3.
    S2  20 draws (k = 1..20): z(c) * v + noise.         Target: headline theta_tilde. Pass if p < P_SIG in at most 4 of the 20 draws.
    S3  20 draws (k = 21..40): z(alt_mean) * v + noise. Target: headline theta_tilde. Pass if p < P_SIG in at most 4 of the 20 draws.
    S4  20 draws (k = 101..120): noise only. 14 targets (theta_j x3, theta_tilde_j x3, headline theta_tilde, c, the 6 W summaries).
        For EVERY target, p < P_SIG in at most 4 of the 20 draws.
    G6.1 passes if S1, S2, S3 and S4 all pass. A draw is never repeated to rescue a failure (AMD-7).

Judged on the 3 EVAL units (the headline row of PB1). The unit-11-only values are recorded next to them and are not judged.
G6.2: 446 dev rows and 202 EVAL rows (the unit structure of the model file), d = 64. Linear target: EVAL R2 >= 0.9. Noise target: EVAL R2 <= 0.05.

`python -m audit.synthetic` runs the target checks, G6.2 and G6.1 on the real files and writes docs/results/PB_checks.md and .json.
Exit code 0: G6.1 and G6.2 pass. 1: one of them fails. 2: STOP (an input disagrees with the data card, a file is missing).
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

ROOT = Path(__file__).resolve().parents[1]

D_MODEL = 64
N_DRAWS = 20  # my choice (AMD-7)
MAX_ALARMS = 4  # my choice (AMD-7)
K_S1 = 0
K_S2 = list(range(1, 21))
K_S3 = list(range(21, 41))
K_S4 = list(range(101, 121))
G62_TOLERANCE = {"linear_min": 0.9, "noise_max": 0.05}


# ---------------------------------------------------------------------------------------------- pieces


def direction(d=D_MODEL):
    v = np.random.default_rng(0).standard_normal(d)
    return v / np.linalg.norm(v)


def noise_draw(k, n, d=D_MODEL):
    return np.random.default_rng(1000 + int(k)).standard_normal((n, d))


def z_dev(values, dev):
    values = np.asarray(values, dtype=np.float64)
    return (values - values[dev].mean()) / values[dev].std()


def signal_amplitude(r2_target=None):
    r = constants()["SYNTH_R2_TARGET"] if r2_target is None else r2_target
    return float(np.sqrt(r / (1.0 - r)))


def eval_groups(data):
    """{'eval': all EVAL rows, 'secondary': the EVAL unit whose flight class is in the dev units (AMD-8: unit 11)} as masks over the EVAL rows, and that unit."""
    unit_eval = data.unit[~data.dev]
    dev_fc = set(np.unique(data.fc[data.dev]).tolist())
    inside = [u for u in data.eval_units if set(np.unique(data.fc[data.unit == u]).tolist()) <= dev_fc]
    if len(inside) != 1:
        raise targets.InputMismatch(f"expected exactly one EVAL unit whose flight class is in the dev units, found {inside}")
    return {"eval": np.ones(unit_eval.shape[0], dtype=bool), "secondary": unit_eval == inside[0]}, int(inside[0])


def _test_rep(rep, data, y_cols, perms, groups):
    """Permutation test of the columns y_cols (n, m) on the representation rep. Returns the result dict of controls.permutation_test."""
    probe = Probe(rep, data.unit, data.dev_units)
    if not np.array_equal(probe.dev, data.dev):
        raise AssertionError("the dev rows of the probe differ from the dev rows of the targets")
    return controls.permutation_test(probe, y_cols[data.dev], y_cols[~data.dev], groups, perms)


# ---------------------------------------------------------------------------------------------- G6.2


def check_g62(unit, dev_units, d=D_MODEL, seed=0):
    """Probe unit check on made-up data with the unit structure of the model file. Draw order from default_rng(seed): x, beta, e, y_noise."""
    unit = np.asarray(unit)
    n = unit.shape[0]
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, d))
    beta = rng.standard_normal(d) / np.sqrt(d)
    e = rng.standard_normal(n)
    y_noise = rng.standard_normal(n)
    signal = x @ beta
    y_lin = signal + 0.1 * signal.std() * e
    probe = Probe(x, unit, dev_units)
    dev = probe.dev
    r2_lin = float(probe.r2_eval(y_lin[dev], y_lin[~dev])[0])
    r2_noise = float(probe.r2_eval(y_noise[dev], y_noise[~dev])[0])
    return {
        "n_dev": int(dev.sum()), "n_eval": int((~dev).sum()), "d": int(d),
        "linear_r2_eval": r2_lin, "noise_r2_eval": r2_noise,
        "linear_ok": bool(r2_lin >= G62_TOLERANCE["linear_min"]), "noise_ok": bool(r2_noise <= G62_TOLERANCE["noise_max"]),
        "pass": bool(r2_lin >= G62_TOLERANCE["linear_min"] and r2_noise <= G62_TOLERANCE["noise_max"]),
    }  # fmt: skip


# ---------------------------------------------------------------------------------------------- G6.1


def targets_headline(res_group, cols):
    return controls.headline(res_group, cols)


def run_g61(data, perms, d=D_MODEL, say=print):
    """S1 to S4 on the real targets. Returns the record dict; ['pass'] is G6.1."""
    p_sig = constants()["P_SIG"]
    groups, sec_unit = eval_groups(data)
    n = data.n
    v = direction(d)
    a = signal_amplitude()
    names, mat = data.columns()
    tilde = data.theta_tilde
    out = {"secondary_unit": sec_unit, "p_sig": p_sig, "n_draws": N_DRAWS, "max_alarms": MAX_ALARMS, "a": a}

    # S1: one draw, one representation per component, its own target
    t0 = time.time()
    s1 = []
    for j, comp in enumerate(data.theta_names):
        rep = a * z_dev(tilde[:, j], data.dev)[:, None] * v[None, :] + noise_draw(K_S1, n, d)
        r = _test_rep(rep, data, tilde[:, [j]], perms, groups)
        s1.append({"component": comp, "r2": float(r["eval"]["r2"][0]), "p": float(r["eval"]["p"][0]),
                   "r2_secondary": float(r["secondary"]["r2"][0]), "p_secondary": float(r["secondary"]["p"][0])})  # fmt: skip
    out["S1"] = {"items": s1, "pass": bool(all(x["p"] < p_sig for x in s1))}
    say(f"S1: p = {[round(x['p'], 4) for x in s1]} -> {'PASS' if out['S1']['pass'] else 'FAIL'} ({time.time() - t0:.0f} s)")

    # S2 and S3: 20 draws each, target = headline theta_tilde
    for label, ks, signal in (("S2", K_S2, z_dev(data.c, data.dev)), ("S3", K_S3, z_dev(data.wsum[:, data.w_names.index("alt_mean")], data.dev))):
        t0 = time.time()
        draws = []
        for k in ks:
            rep = signal[:, None] * v[None, :] + noise_draw(k, n, d)
            r = _test_rep(rep, data, tilde, perms, groups)
            h, ph = targets_headline(r["eval"], range(tilde.shape[1]))
            hs, phs = targets_headline(r["secondary"], range(tilde.shape[1]))
            draws.append({"k": int(k), "r2": h, "p": ph, "r2_secondary": hs, "p_secondary": phs})
        alarms = int(sum(x["p"] < p_sig for x in draws))
        out[label] = {"draws": draws, "alarms": alarms, "alarms_secondary": int(sum(x["p_secondary"] < p_sig for x in draws)), "pass": bool(alarms <= MAX_ALARMS)}
        say(f"{label}: p < {p_sig} in {alarms} of {len(draws)} draws -> {'PASS' if out[label]['pass'] else 'FAIL'} ({time.time() - t0:.0f} s)")

    # S4: 20 draws of noise, 14 targets (13 columns plus the headline)
    t0 = time.time()
    target_names = list(names) + ["headline theta_tilde"]
    draws = []
    for k in K_S4:
        rep = noise_draw(k, n, d)
        r = _test_rep(rep, data, mat, perms, groups)
        rec = {"k": int(k), "p": {}, "p_secondary": {}, "r2": {}, "r2_secondary": {}}
        for g, key in (("eval", ""), ("secondary", "_secondary")):
            for i, nm in enumerate(names):
                rec["p" + key][nm] = float(r[g]["p"][i])
                rec["r2" + key][nm] = float(r[g]["r2"][i])
            h, ph = targets_headline(r[g], targets.TILDE_COLS)
            rec["p" + key]["headline theta_tilde"], rec["r2" + key]["headline theta_tilde"] = ph, h
        draws.append(rec)
    per_target = {
        nm: {"alarms": int(sum(x["p"][nm] < p_sig for x in draws)), "alarms_secondary": int(sum(x["p_secondary"][nm] < p_sig for x in draws))}
        for nm in target_names
    }  # fmt: skip
    out["S4"] = {"draws": draws, "targets": per_target, "pass": bool(all(v_["alarms"] <= MAX_ALARMS for v_ in per_target.values()))}
    worst = max(v_["alarms"] for v_ in per_target.values())
    say(f"S4: largest number of alarms for one target {worst} of {len(draws)} -> {'PASS' if out['S4']['pass'] else 'FAIL'} ({time.time() - t0:.0f} s)")
    out["pass"] = bool(out["S1"]["pass"] and out["S2"]["pass"] and out["S3"]["pass"] and out["S4"]["pass"])
    return out


# ---------------------------------------------------------------------------------------------- record


def _pass(b):
    return "PASS" if b else "FAIL"


def record_markdown(info: dict) -> str:
    g61, g62, wr = info["g61"], info["g62"], info["w_range"]
    eu = info["eval_units"]
    ratios = ", ".join(f"{k} {v:.4g}" for k, v in info["ratios"].items())
    L = [
        "# PB checks: targets, G6.2 and G6.1 (P6.7, P6.9)", "",
        "Written by `python -m audit.synthetic` (DEC-50, DEC-52). RECORD values. No model output was used. Nothing here was changed to get a result (R6).", "",
        f"**G6.2: {_pass(g62['pass'])}.  G6.1: {_pass(g61['pass'])}.**", "",
        "## Inputs", "",
        f"- Cycles: {info['n_cycles']} ({info['n_dev']} dev, {info['n_eval']} EVAL). Dev units {info['dev_units']}, EVAL units {eu}.",
        f"- W-summary file `{info['wsum_file']}`, SHA-256 `{info['wsum_sha256']}` (raw file SHA-256 `{info['wsum_source_sha256']}`).",
        f"- theta_tilde: residualizer fitted on the dev cycles, {info['n_fit']} rows, {info['n_design_columns']} design columns. EVAL cycles by option A (AMD-8): Fc label set to the one dev level.",
        f"- Check against the data card (STOP if it fails; it passed): Var(theta_tilde) / Var(theta) = {ratios}.", "",
        "## W-summary ranges (RECORD, AMD-8)", "", "Dev range of each W summary against each EVAL unit, and the share of EVAL cycles outside the dev range.", "",
        *targets.w_range_markdown(wr, eu), "",
        "## G6.2: probe unit check", "",
        f"Made-up data with the unit structure of the model file: {g62['n_dev']} dev rows, {g62['n_eval']} EVAL rows, d = {g62['d']}, default_rng(0).", "",
        "| Target | EVAL R2 | Rule | Result |", "|---|---|---|---|",
        f"| linear, y = X beta + e (population R2 0.99) | {g62['linear_r2_eval']:.4f} | >= {G62_TOLERANCE['linear_min']} | {_pass(g62['linear_ok'])} |",
        f"| noise | {g62['noise_r2_eval']:.4f} | <= {G62_TOLERANCE['noise_max']} | {_pass(g62['noise_ok'])} |", "",
        "## G6.1: synthetic checks (AMD-7)", "",
        f"Judged on the 3 EVAL units. p < {g61['p_sig']} is an alarm. The unit-{g61['secondary_unit']}-only columns are recorded, not judged. "
        f"{g61['n_draws']} draws per noise check, at most {g61['max_alarms']} alarms (my numbers, AMD-7). N_PERM {info['n_perm']}.", "",
        f"### S1: signal in theta_tilde_j (a = {g61['a']:.4f}), one draw each: {_pass(g61['S1']['pass'])}", "",
        f"| Component | R2 (3 EVAL units) | p | R2 (unit {g61['secondary_unit']}) | p (unit {g61['secondary_unit']}) |", "|---|---|---|---|---|",
        *[f"| {x['component']} | {x['r2']:.4f} | {x['p']:.4f} | {x['r2_secondary']:.4f} | {x['p_secondary']:.4f} |" for x in g61["S1"]["items"]], "",
    ]  # fmt: skip
    for label, what in (("S2", "z(c) * v + noise"), ("S3", "z(alt_mean) * v + noise")):
        s = g61[label]
        ps = sorted(x["p"] for x in s["draws"])
        L += [
            f"### {label}: {what}, target headline theta_tilde: {_pass(s['pass'])}", "",
            f"Alarms: {s['alarms']} of {len(s['draws'])} draws (unit {g61['secondary_unit']} only: {s['alarms_secondary']}). "
            f"Smallest p {ps[0]:.4f}, median p {float(np.median(ps)):.4f}. Largest headline R2 {max(x['r2'] for x in s['draws']):.4f}.", "",
        ]  # fmt: skip
    s4 = g61["S4"]
    L += [
        f"### S4: noise only, 14 targets: {_pass(s4['pass'])}", "",
        f"| Target | alarms of {len(s4['draws'])} (3 EVAL units) | alarms (unit {g61['secondary_unit']}) |", "|---|---|---|",
        *[f"| {nm} | {v['alarms']} | {v['alarms_secondary']} |" for nm, v in s4["targets"].items()], "",
        "## How to read this", "",
        "- A valid bench gives about 1 alarm in 20 draws per target. 5 or more in 20 has probability 0.0025 for a valid bench (AMD-7). "
        "A bench with 30 % false alarms passes with probability 0.24.",
        "- The check catches a broken bench. It does not catch a slightly liberal one.",
        "- Nothing was redrawn. If a check fails, P6 stops and the options go to the user (DEC-50).", "",
    ]  # fmt: skip
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------- main


def main(argv=None):
    ap = argparse.ArgumentParser(prog="audit.synthetic")
    ap.add_argument("--cache-dir")
    ap.add_argument("--splits")
    ap.add_argument("--wsum")
    ap.add_argument("--manifest", default=str(ROOT / "docs" / "results" / "P6_inputs.sha256"))
    ap.add_argument("--out-md", default=str(ROOT / "docs" / "results" / "PB_checks.md"))
    ap.add_argument("--out-json", default=str(ROOT / "docs" / "results" / "PB_checks.json"))
    args = ap.parse_args(argv)

    t0 = time.time()
    try:
        inp = targets.load_inputs(args.cache_dir, args.splits, args.wsum, args.manifest)
        data = targets.build_targets(inp)
        eval_groups(data)  # STOP now, not later, if the EVAL units do not have the expected flight classes
    except (targets.InputMismatch, FileNotFoundError, AssertionError, ValueError) as exc:
        print(f"STOP: {exc}")
        return 2
    print(f"targets built: {data.n} cycles, {int(data.dev.sum())} dev ({data.dev_units}), EVAL units {data.eval_units}. Ratios {data.ratios} agree with the data card.")
    consts = constants()
    perms = controls.make_permutations(data.unit[data.dev], consts["N_PERM"])
    w_range = targets.w_range_record(data)
    print("W-summary ranges: share of EVAL cycles with a summary outside the dev range:", {u: round(s, 3) for u, s in w_range["any_outside_by_unit"].items()})
    g62 = check_g62(data.unit, data.dev_units)
    print(f"G6.2: linear EVAL R2 {g62['linear_r2_eval']:.4f} (>= 0.9), noise EVAL R2 {g62['noise_r2_eval']:.4f} (<= 0.05) -> {_pass(g62['pass'])}")
    g61 = run_g61(data, perms)
    info = {
        "n_cycles": data.n, "n_dev": int(data.dev.sum()), "n_eval": int((~data.dev).sum()), "dev_units": data.dev_units, "eval_units": data.eval_units,
        "wsum_file": inp["wsum_file"], "wsum_sha256": inp["wsum_sha256"], "wsum_source_sha256": inp["wsum_source_sha256"],
        "n_fit": data.n_fit, "n_design_columns": data.n_design_columns, "ratios": data.ratios, "n_perm": consts["N_PERM"],
        "w_range": w_range, "g62": g62, "g61": g61,
    }  # fmt: skip
    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).write_text(record_markdown(info), encoding="utf-8")
    Path(args.out_json).write_text(json.dumps(info, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    ok = bool(g62["pass"] and g61["pass"])
    print(f"\nG6.2 {_pass(g62['pass'])}. G6.1 {_pass(g61['pass'])}. Records: {args.out_md}, {args.out_json}. {time.time() - t0:.0f} s.")
    if not ok:
        print("A check failed. P6 stops here. Nothing is redrawn or tuned (AMD-7, R6). The options go to the user.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
