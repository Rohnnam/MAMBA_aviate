"""P7.6 to P7.9 (R7.1, R7.2). Table ER1 and the plot R7.2. PLAN P7, DEC-57 (with DEC-55 a, b, d, g and DEC-56).

    python -m audit.er1

For F*-N seed 0 ("before"), the five GRL runs, F4, the regime run and the LEACE row (the eraser fit on dev R of F*-N seed 0, applied to dev and EVAL R):
    the P6 probe cell (13 targets, 200 within-unit permutations, the 3 EVAL units and unit 11) on the tap R, with the headlines R2_theta_tilde (mean of 3) and R2_W (mean of 6);
    CR, CE (undefined rules of DEC-55 b / AMD-10), delta R2; RMSE of a ridge RUL probe fit on dev R; RMSE of the own head.
Added RECORD columns (mine, not in the PLAN, DEC-57 f): skill above the permutation null and CR_null / CE_null; the F*-N seeds 1 and 2 as a seed reference; a random-concept
control for LEACE (100 draws). Plot R7.2: one SVG file, three panels (DEC-57 g).

STOP (exit 2, nothing written) unless G6.1 / G6.2, G7.1 / G7.2 and G7.3 are on record, every file equals its hash list, the eraser reproduces the G7.2 record, and the cells of
F*-N seeds 0, 1, 2 recomputed here equal docs/results/PB1.json to 1e-5. The baseline check is made before any variant is probed.
This process reads theta (audit.targets.load_inputs imports data.ncmapss_analysis). It opens no model file and builds no model input (G6.3 is about the extraction of P7B).
Probes, permutations and targets are the locked P6 functions. torch and concept-erasure are used for the LEACE row and the control only.
Exit code 0: done. 2: STOP.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from importlib import metadata
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from audit import controls, erasure, p7_checks, pb1, targets
from audit.probes import Probe, constants
from audit.synthetic import eval_groups
from data import ncmapss as nc

ROOT = Path(__file__).resolve().parents[1]
P6_REPS_DIR = "runs/P6_reps"
P7_REPS_DIR = "runs/P7_reps"
BASE_ID = "FstarN_ds02_s0"  # "before"
SEED_IDS = ["FstarN_ds02_s1", "FstarN_ds02_s2"]  # reference only (DEC-57 f2)
P6_IDS = [BASE_ID] + SEED_IDS
LEACE_ID = "LEACE"
K_CONTROL = 100  # DEC-57 f3
CONTROL_SEED = 2000
N_CONCEPT = 6
TOL_PB1 = 1e-5
TOL_G72 = 1e-6
TOL_META_RMSE = 1e-3
GROUPS = pb1.GROUPS  # ("eval", "secondary")
GROUP_LABEL = {"eval": "3 EVAL units (headline row)", "secondary": "unit 11 only (secondary row, not judged)"}
FC_NOTE = "Fc was not erased because the dev units have one flight class."
TRAIN_CODE = nc.SPLIT_CODE["train"]
OUT_NAMES = {"md": "ER1.md", "json": "ER1.json", "svg": "ER1_plot.svg"}
FAMILY_OF = {"grl": "GRL", "f4": "GRL", "regime": "REGN", "leace": "LEACE"}


# ---------------------------------------------------------------------------------------------- the rows


def variant_rows(c=None):
    """The 8 rows of ER1 in the order of the PLAN: [(id, kind, lambda or None, label)]. The seven run ids are those of models.p7_models.planned_runs() (a test compares them)."""
    c = c or erasure.constants()
    rows = [(f"GRL_l{erasure.lam_text(lam)}_ds02_s0", "grl", float(lam), f"GRL lambda {float(lam):g}") for lam in c["GRL_LAMBDAS"]]
    rows.append(("F4_ds02_s0", "f4", float(c["F4_LAMBDA"]), f"F4 (GRL lambda {float(c['F4_LAMBDA']):g})"))
    rows.append(("REGN_ds02_s0", "regime", None, "Regime normalization"))
    rows.append((LEACE_ID, "leace", None, "LEACE on F*-N seed 0"))
    return rows


def run_ids(rows):
    return [r[0] for r in rows if r[1] != "leace"]


# ---------------------------------------------------------------------------------------------- files


def load_rep(model_id, reps_dir, digests, data, manifest_name):
    """R, y and the RUL of one model. The SHA-256 must be the one in the hash list; unit, cycle, Fc and split must be those of the targets."""
    path = Path(reps_dir) / f"{model_id}.npz"
    if not path.is_file():
        raise targets.InputMismatch(f"{path} is missing")
    want = digests.get(path.name)
    if want is None:
        raise targets.InputMismatch(f"{path.name} is not in {manifest_name}")
    got = targets.sha256_file(path)
    if got != want:
        raise targets.InputMismatch(f"{path} differs from {manifest_name} (SHA-256 {got[:12]}..., list {want[:12]}...)")
    with np.load(path, allow_pickle=False) as z:
        missing = [k for k in ("unit", "cycle", "fc", "split", "y", "rul", "R") if k not in z.files]
        if missing:
            raise targets.InputMismatch(f"{path.name}: missing arrays {missing}")
        arrays = {k: z[k] for k in ("unit", "cycle", "fc", "split", "y", "rul", "R")}
        meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
    for k in ("unit", "cycle", "fc"):
        if not np.array_equal(arrays[k], getattr(data, k)):
            raise targets.InputMismatch(f"{path.name}: '{k}' differs from the targets (another order, or another model file)")
    if not np.array_equal(arrays["split"] != pb1.EVAL_CODE, data.dev):
        raise targets.InputMismatch(f"{path.name}: the split differs from the dev / EVAL rows of the targets")
    r = np.asarray(arrays["R"], dtype=np.float64)
    if r.shape != (data.n, 64) or not np.isfinite(r).all():
        raise targets.InputMismatch(f"{path.name}: R has shape {r.shape} or values that are not finite")
    y, rul = np.asarray(arrays["y"], dtype=np.float64), np.asarray(arrays["rul"], dtype=np.float64)
    if y.shape != (data.n,) or rul.shape != (data.n,) or not np.isfinite(y).all() or not np.isfinite(rul).all():
        raise targets.InputMismatch(f"{path.name}: y or rul has the wrong shape or values that are not finite")
    return {"R": r, "y": y, "rul": rul, "split": arrays["split"], "sha256": got, "meta": meta}


def read_runs_record(path):
    """docs/results/P7_runs.json: G7.3 must be on record as passed. Returns {run id: best_pt_sha256 of the extraction}."""
    p = Path(path)
    if not p.is_file():
        raise targets.InputMismatch(f"{p} is missing. The P7b run (scripts/run_p7b.sh at tag v1.0.1) must have been done first.")
    d = json.loads(p.read_text(encoding="utf-8"))
    if d.get("g73", {}).get("pass") is not True:
        raise targets.InputMismatch(f"{p} does not say that G7.3 passed. P7 stops; no variant is probed.")
    return {m["model_id"]: m.get("best_pt_sha256") for m in d.get("extraction", [])}


# ---------------------------------------------------------------------------------------------- the cell (the P6 procedure; pb1.run_cell, plus the W headline and the RUL probe)


def headline_of(result_group, columns):
    r2, p = controls.headline(result_group, columns)
    null = result_group["null"][:, columns].mean(axis=1)
    return {"r2": r2, "p": p, "null_median": float(np.median(null)), "null_q95": float(np.quantile(null, 0.95))}


def rmse_groups(err, groups):
    """RMSE of the EVAL errors `err` (n_eval,) in each group of EVAL rows."""
    return {g: float(np.sqrt(np.mean(err[np.asarray(mk, dtype=bool)] ** 2))) for g, mk in groups.items()}


def cell(x, data, y_cols, perms, groups, y_rul):
    """One representation x (n, 64). Returns {group: record} with the 13 targets (r2, p, null median, null 95th percentile), the headlines of theta_tilde and of the W summaries,
    and {"rul_probe_rmse": {group: RMSE}} of a ridge probe for the RUL fit on the dev rows."""
    probe = Probe(x, data.unit, data.dev_units)
    if not np.array_equal(probe.dev, data.dev):
        raise AssertionError("the dev rows of the probe differ from the dev rows of the targets")
    res = controls.permutation_test(probe, y_cols[data.dev], y_cols[~data.dev], groups, perms)
    out = {}
    for g, r in res.items():
        out[g] = {
            "r2": r["r2"].tolist(), "p": r["p"].tolist(),
            "null_median": np.median(r["null"], axis=0).tolist(), "null_q95": np.quantile(r["null"], 0.95, axis=0).tolist(),
            "headline": headline_of(r, targets.TILDE_COLS), "headline_w": headline_of(r, targets.W_COLS),
        }  # fmt: skip
    pred, _ = probe.fit_predict(y_rul[data.dev])
    rul = rmse_groups(y_rul[~data.dev] - pred[:, 0], groups)
    for g in out:
        out[g]["rul_probe_rmse"] = rul[g]
    return out


def own_head(rep, data, groups, tol=TOL_META_RMSE):
    """RMSE of the model's own RUL head on the EVAL rows, from `rul` and `y` of the file. If the meta of the file has the EVAL RMSE it must agree (a difference stops)."""
    err = (rep["rul"] - rep["y"])[~data.dev]
    out = rmse_groups(err, groups)
    saved = (rep["meta"].get("rmse") or {}).get("eval")
    if saved is not None:
        all_eval = float(np.sqrt(np.mean(err**2)))
        if abs(all_eval - float(saved)) > tol:
            raise targets.InputMismatch(f"the EVAL RMSE of the own head is {all_eval:.6f} from the arrays and {float(saved):.6f} in the meta of the file")
    return out


def constant_predictor_rmse(rep, data, groups):
    """RMSE on the EVAL rows of predicting the TRAIN mean of y for every cycle (printed next to the own-head RMSE; no threshold is applied)."""
    mean = rep["y"][rep["split"] == TRAIN_CODE].mean()
    return rmse_groups(rep["y"][~data.dev] - mean, groups)


def check_against_pb1(cells, pb1_path, rep_sha256, ids=P6_IDS, tol=TOL_PB1):
    """The cells of F*-N seeds 0 to 2 recomputed here must equal PB1.json (6 decimals) to `tol`, on both EVAL rows. Returns the largest difference."""
    p = Path(pb1_path)
    if not p.is_file():
        raise targets.InputMismatch(f"{p} is missing")
    d = json.loads(p.read_text(encoding="utf-8"))
    worst = 0.0
    for mid in ids:
        if d["rep_sha256"].get(mid) != rep_sha256[mid]:
            raise targets.InputMismatch(f"{mid}: PB1.json was made with another representation file (SHA-256 {str(d['rep_sha256'].get(mid))[:12]}...)")
        old = d["models"][mid]["taps"]["R"]
        for g in GROUPS:
            for key in ("r2", "p", "null_median", "null_q95"):
                diff = float(np.max(np.abs(np.asarray(cells[mid][g][key]) - np.asarray(old[g][key]))))
                worst = max(worst, diff)
                if diff > tol:
                    raise targets.InputMismatch(f"{mid} {g} {key} differs from PB1.json by {diff:.3g} (limit {tol:g}). The code is deterministic: another file or other code. Nothing is written.")
            for key in ("r2", "p", "null_median", "null_q95"):
                diff = abs(cells[mid][g]["headline"][key] - old[g]["headline"][key])
                worst = max(worst, diff)
                if diff > tol:
                    raise targets.InputMismatch(f"{mid} {g} headline {key} differs from PB1.json by {diff:.3g} (limit {tol:g}). Nothing is written.")
    return {"max_abs_diff": worst, "tolerance": tol, "ids": list(ids)}


# ---------------------------------------------------------------------------------------------- LEACE and the control


def leace_erased(base_r, data):
    """R of F*-N seed 0 after the eraser fit on its dev rows with Z = the 6 W summaries z-scored with the dev rows (DEC-57 e). All 648 rows are erased. Returns (erased R, z_dev)."""
    z_dev = erasure.z_concept(data.wsum[data.dev], data.unit[data.dev], data.dev_units)
    eraser = erasure.fit_leace(base_r[data.dev], z_dev)
    return erasure.apply_leace(eraser, base_r), z_dev


def check_g72_reproduced(base_r, z_dev, data, rec, tol=TOL_G72):
    """The eraser refit here gives the G7.2 record of P7_checks.json (largest in-sample R2 after, the six R2 before). Also the same concept-erasure version."""
    try:
        version = metadata.version("concept-erasure")
    except metadata.PackageNotFoundError:
        version = "not installed"
    if version != rec.get("concept_erasure"):
        raise targets.InputMismatch(f"concept-erasure is {version} here, {rec.get('concept_erasure')} in P7_checks.json")
    g = erasure.check_g72(base_r[data.dev], z_dev, data.unit[data.dev], data.dev_units)
    d_after = abs(g["max_in_sample_r2_after"] - rec["g72"]["max_in_sample_r2_after"])
    d_before = float(np.max(np.abs(np.asarray(g["before"]["r2_in_sample"]) - np.asarray(rec["g72"]["before"]["r2_in_sample"]))))
    if max(d_after, d_before) > tol:
        raise targets.InputMismatch(f"the eraser does not reproduce the G7.2 record (difference {max(d_after, d_before):.3g}, limit {tol:g})")
    return {"concept_erasure": version, "max_in_sample_r2_after": g["max_in_sample_r2_after"], "max_abs_diff_to_record": max(d_after, d_before), "tolerance": tol}


def random_concept_control(base_r, data, y_cols, y_rul, k=K_CONTROL, seed=CONTROL_SEED):
    """DEC-57 f3. For draw i, Z_i = default_rng(seed + i).standard_normal((n_dev, 6)): the eraser is fit on dev R of F*-N seed 0 with Z_i and applied to all rows. Point estimates
    on the 3 EVAL units (no permutation test): R2_W, R2_theta_tilde (means of 6 and 3 columns) and the RMSE of the ridge RUL probe. Returns three arrays of length k."""
    n_dev = int(data.dev.sum())
    cols = list(targets.TILDE_COLS) + list(targets.W_COLS)
    y_dev, y_eval = y_cols[data.dev][:, cols], y_cols[~data.dev][:, cols]
    r2_t, r2_w, rmse = np.empty(k), np.empty(k), np.empty(k)
    for i in range(k):
        z = np.random.default_rng(seed + i).standard_normal((n_dev, N_CONCEPT))
        x = erasure.apply_leace(erasure.fit_leace(base_r[data.dev], z), base_r)
        probe = Probe(x, data.unit, data.dev_units)
        r2 = probe.r2_eval(y_dev, y_eval)
        r2_t[i], r2_w[i] = r2[:3].mean(), r2[3:].mean()
        pred, _ = probe.fit_predict(y_rul[data.dev])
        rmse[i] = float(np.sqrt(np.mean((y_rul[~data.dev] - pred[:, 0]) ** 2)))
    return {"r2_theta_tilde": r2_t, "r2_w": r2_w, "rul_probe_rmse": rmse}


def summarize_control(ctrl, before_w, before_t, leace_dw, leace_dt):
    """Min, 5th percentile, median, 95th percentile and max of delta R2_W, delta R2_theta_tilde and CR over the draws; and the position of the LEACE row."""
    dw, dt = ctrl["r2_w"] - before_w, ctrl["r2_theta_tilde"] - before_t
    cr = (1.0 - ctrl["r2_w"] / before_w) if before_w > 0 else None

    def five(v):
        return {"min": float(v.min()), "p05": float(np.percentile(v, 5)), "median": float(np.median(v)), "p95": float(np.percentile(v, 95)), "max": float(v.max())}

    return {
        "k": int(len(dw)), "seed": CONTROL_SEED, "delta_r2_w": five(dw), "delta_r2_theta_tilde": five(dt), "cr": None if cr is None else five(cr),
        "rul_probe_rmse": five(ctrl["rul_probe_rmse"]),
        "leace_delta_r2_w": float(leace_dw), "leace_delta_r2_theta_tilde": float(leace_dt),
        "n_draws_delta_w_as_small_or_smaller": int(np.sum(dw <= leace_dw)), "n_draws_delta_theta_tilde_as_small_or_smaller": int(np.sum(dt <= leace_dt)),
        "draws": {"delta_r2_w": dw.tolist(), "delta_r2_theta_tilde": dt.tolist(), "cr": None if cr is None else cr.tolist()},
    }  # fmt: skip


# ---------------------------------------------------------------------------------------------- the measures


def skill(h):
    """R2 minus the median of the permutation null of the same headline (DEC-57 f1)."""
    return float(h["r2"] - h["null_median"])


def null_referenced(h_before, h_after, p_sig):
    """CR_null / CE_null (DEC-57 f1): 1 - S(after) / S(before). Undefined unless S(before) > 0 and p(before) < P_SIG."""
    s0, s1 = skill(h_before), skill(h_after)
    reasons = []
    if h_before["p"] >= p_sig:
        reasons.append(f"p of R2(before) = {h_before['p']:.4g} >= P_SIG {p_sig:g}")
    if s0 <= 0:
        reasons.append(f"S(before) = {s0:.4g} <= 0")
    if reasons:
        return {"value": None, "status": "undefined", "reason": "; ".join(reasons), "s_before": s0, "s_after": s1}
    return {"value": float(1.0 - s1 / s0), "status": "defined", "reason": "", "s_before": s0, "s_after": s1}


def measures(before, after, p_sig):
    """Everything computed from the cell of the 'before' row and the cell of an 'after' row, for one group of EVAL rows."""
    tb, ta, wb, wa = before["headline"], after["headline"], before["headline_w"], after["headline_w"]
    return {
        "r2_w": wa["r2"], "p_w": wa["p"], "null_median_w": wa["null_median"], "null_q95_w": wa["null_q95"],
        "r2_theta_tilde": ta["r2"], "p_theta_tilde": ta["p"], "null_median_theta_tilde": ta["null_median"], "null_q95_theta_tilde": ta["null_q95"],
        "delta_r2_w": erasure.delta_r2(wa["r2"], wb["r2"]), "delta_r2_theta_tilde": erasure.delta_r2(ta["r2"], tb["r2"]),
        "cr": erasure.context_removal(wb["r2"], wa["r2"]), "ce": erasure.collateral_erasure(tb["r2"], ta["r2"], tb["p"], p_sig),
        "s_w": skill(wa), "s_theta_tilde": skill(ta),
        "cr_null": null_referenced(wb, wa, p_sig), "ce_null": null_referenced(tb, ta, p_sig),
    }  # fmt: skip


def seed_spread(cells, group):
    """DEC-57 f2: the larger of |R2(seed 1) - R2(seed 0)| and |R2(seed 2) - R2(seed 0)|, for R2_W and for R2_theta_tilde."""
    out = {}
    for name, key in (("w", "headline_w"), ("theta_tilde", "headline")):
        base = cells[BASE_ID][group][key]["r2"]
        out[name] = float(max(abs(cells[s][group][key]["r2"] - base) for s in SEED_IDS))
    return out


def claim2_count(rows):
    """Rows with CR and CE both defined on the 3 EVAL units, and the status that Table P11-A gives for that count as written. ER1 does not set the status of Claim 2."""
    n = sum(1 for r in rows if r["groups"]["eval"]["cr"]["status"] == "defined" and r["groups"]["eval"]["ce"]["status"] == "defined")
    n_null = sum(1 for r in rows if r["groups"]["eval"]["cr_null"]["status"] == "defined" and r["groups"]["eval"]["ce_null"]["status"] == "defined")
    status = "SUPPORTED" if n >= 3 else ("PARTIAL" if n >= 1 else "NOT SUPPORTED")
    return {"n_rows": len(rows), "n_cr_and_ce_defined": n, "status_table_p11a_as_written": status, "n_cr_null_and_ce_null_defined": n_null}


def build(data, cells, extras, p_sig, rows_spec):
    """The records of the rows from the cells. cells: {id: cell}. extras: {id: {"own_head": {...} or None}}."""
    consts_groups = GROUPS
    spread = {g: seed_spread(cells, g) for g in consts_groups}
    rows = []
    for rid, kind, lam, label in rows_spec:
        r = {"id": rid, "kind": kind, "family": FAMILY_OF[kind], "lambda": lam, "label": label, "groups": {}, "own_head_rmse": extras[rid]["own_head"]}
        for g in consts_groups:
            m = measures(cells[BASE_ID][g], cells[rid][g], p_sig)
            m["rul_probe_rmse"] = cells[rid][g]["rul_probe_rmse"]
            m["beyond_seed_spread_w"] = bool(abs(m["delta_r2_w"]) > spread[g]["w"])
            m["beyond_seed_spread_theta_tilde"] = bool(abs(m["delta_r2_theta_tilde"]) > spread[g]["theta_tilde"])
            r["groups"][g] = m
        rows.append(r)
    refs = []
    for sid in [BASE_ID] + SEED_IDS:
        ref = {"id": sid, "label": "F*-N seed 0 (before)" if sid == BASE_ID else f"F*-N seed {sid[-1]} (reference)", "own_head_rmse": extras[sid]["own_head"], "groups": {}}
        for g in consts_groups:
            c = cells[sid][g]
            ref["groups"][g] = {
                "r2_w": c["headline_w"]["r2"], "p_w": c["headline_w"]["p"], "null_median_w": c["headline_w"]["null_median"],
                "r2_theta_tilde": c["headline"]["r2"], "p_theta_tilde": c["headline"]["p"], "null_median_theta_tilde": c["headline"]["null_median"],
                "delta_r2_w": c["headline_w"]["r2"] - cells[BASE_ID][g]["headline_w"]["r2"],
                "delta_r2_theta_tilde": c["headline"]["r2"] - cells[BASE_ID][g]["headline"]["r2"], "rul_probe_rmse": c["rul_probe_rmse"],
            }  # fmt: skip
        refs.append(ref)
    return rows, refs, spread


# ---------------------------------------------------------------------------------------------- markdown


def _fmt(v, nd=3):
    return "n/a" if v is None else f"{v:.{nd}f}"


def _cell_text(r2, p):
    s = f"{r2:.3f} ({p:.3f})"
    return f"**{s}**" if p < 0.05 else s


def _measure_text(m):
    return "undefined" if m["status"] == "undefined" else f"{m['value']:.3f}"


def _own(v, g):
    return "n/a" if v is None else f"{v[g]:.2f}"


def _main_table(info, g):
    L = [
        "| Row | R2_W (p) | R2_theta_tilde (p) | delta R2_W | delta R2_theta_tilde | CR | CE | RUL probe RMSE | Own-head RMSE |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    b = info["references"][0]["groups"][g]
    L.append(f"| {info['references'][0]['label']} | {_cell_text(b['r2_w'], b['p_w'])} | {_cell_text(b['r2_theta_tilde'], b['p_theta_tilde'])} | 0 | 0 | reference | reference | "
             f"{b['rul_probe_rmse']:.2f} | {_own(info['references'][0]['own_head_rmse'], g)} |")  # fmt: skip
    for r in info["rows"]:
        m = r["groups"][g]
        L.append(f"| {r['label']} | {_cell_text(m['r2_w'], m['p_w'])} | {_cell_text(m['r2_theta_tilde'], m['p_theta_tilde'])} | {m['delta_r2_w']:+.3f} | {m['delta_r2_theta_tilde']:+.3f} | "
                 f"{_measure_text(m['cr'])} | {_measure_text(m['ce'])} | {m['rul_probe_rmse']:.2f} | {_own(r['own_head_rmse'], g)} |")  # fmt: skip
    return L


def _added_table(info, g):
    L = [
        "| Row | null median R2_W | null median R2_theta_tilde | S_W | S_theta_tilde | CR_null | CE_null | abs delta R2_W > seed spread | abs delta R2_theta_tilde > seed spread |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in info["rows"]:
        m = r["groups"][g]
        L.append(f"| {r['label']} | {m['null_median_w']:.3f} | {m['null_median_theta_tilde']:.3f} | {m['s_w']:+.3f} | {m['s_theta_tilde']:+.3f} | {_measure_text(m['cr_null'])} | "
                 f"{_measure_text(m['ce_null'])} | {'yes' if m['beyond_seed_spread_w'] else 'no'} | {'yes' if m['beyond_seed_spread_theta_tilde'] else 'no'} |")  # fmt: skip
    return L


def _reference_table(info, g):
    L = ["| Row | R2_W (p) | R2_theta_tilde (p) | delta R2_W | delta R2_theta_tilde | RUL probe RMSE | Own-head RMSE |", "|---|---|---|---|---|---|---|"]
    for ref in info["references"]:
        m = ref["groups"][g]
        L.append(f"| {ref['label']} | {_cell_text(m['r2_w'], m['p_w'])} | {_cell_text(m['r2_theta_tilde'], m['p_theta_tilde'])} | {m['delta_r2_w']:+.3f} | "
                 f"{m['delta_r2_theta_tilde']:+.3f} | {m['rul_probe_rmse']:.2f} | {_own(ref['own_head_rmse'], g)} |")  # fmt: skip
    sp = info["seed_spread"][g]
    L += ["", f"Seed spread (the larger of the two seed-to-seed changes): R2_W {sp['w']:.3f}, R2_theta_tilde {sp['theta_tilde']:.3f}. "
          f"RMSE of predicting the TRAIN mean of the RUL for every EVAL cycle: {info['constant_predictor_rmse'][g]:.2f}."]  # fmt: skip
    return L


def _per_target_table(info, g, cols, per_cell):
    names = info["target_names"]
    L = ["| Row | " + " | ".join(names[c] for c in cols) + " |", "|---|" + "---|" * len(cols)]
    for key, label in per_cell:
        c = info["cells"][key][g]
        L.append(f"| {label} | " + " | ".join(_cell_text(c["r2"][i], c["p"][i]) for i in cols) + " |")
    return L


def _control_lines(info):
    c = info["control"]
    L = [
        f"{c['k']} random concepts (Z_i = default_rng({c['seed']} + i).standard_normal((446, 6))), each erased from R of F*-N seed 0 with the same eraser as the LEACE row. "
        "Point estimates on the 3 EVAL units, no permutation test. Minimum / 5th percentile / median / 95th percentile / maximum:", "",
        "| Quantity | min | 5th pct | median | 95th pct | max | LEACE row |", "|---|---|---|---|---|---|---|",
    ]
    for key, label, leace in (("delta_r2_w", "delta R2_W", c["leace_delta_r2_w"]), ("delta_r2_theta_tilde", "delta R2_theta_tilde", c["leace_delta_r2_theta_tilde"])):
        f = c[key]
        L.append(f"| {label} | {f['min']:+.3f} | {f['p05']:+.3f} | {f['median']:+.3f} | {f['p95']:+.3f} | {f['max']:+.3f} | {leace:+.3f} |")
    if c["cr"] is not None:
        f = c["cr"]
        leace_cr = info["rows"][-1]["groups"]["eval"]["cr"]
        L.append(f"| CR | {f['min']:.3f} | {f['p05']:.3f} | {f['median']:.3f} | {f['p95']:.3f} | {f['max']:.3f} | {_measure_text(leace_cr)} |")
    f = c["rul_probe_rmse"]
    L.append(f"| RUL probe RMSE | {f['min']:.2f} | {f['p05']:.2f} | {f['median']:.2f} | {f['p95']:.2f} | {f['max']:.2f} | {info['rows'][-1]['groups']['eval']['rul_probe_rmse']:.2f} |")
    L += ["", f"Of the {c['k']} draws, {c['n_draws_delta_w_as_small_or_smaller']} lost at least as much R2_W as the LEACE row (delta R2_W as small or smaller), and "
          f"{c['n_draws_delta_theta_tilde_as_small_or_smaller']} lost at least as much R2_theta_tilde (delta R2_theta_tilde as small or smaller)."]  # fmt: skip
    return L


def markdown(info):
    eb = info["references"][0]["groups"]["eval"]
    c2 = info["claim2"]
    L = [
        "# ER1: collateral erasure on N-CMAPSS DS02 (R7.1) and the plot R7.2", "",
        "Written by `python -m audit.er1` (DEC-57; DEC-55 a, b, d, g). RECORD values. Nothing here was changed to get a result (R15). Ridge probe on the 6 dev units (LOUO penalty) "
        f"fit again on the dev R of each row, scored on the EVAL cycles of the tap R. N_PERM {info['n_perm']}. A cell is `R2 (p)`; **bold** = p < {info['p_sig']:g}.", "",
        "How to read this table:", "",
        f"- {FC_NOTE} ER1 says something about erasing the flight profile as the 6 W summaries describe it, not about erasing flight class.",
        "- N-CMAPSS is simulated data. The models were trained only on the downloaded files.",
        "- Every row is one seed. The GRL, F4 and REGN rows differ from F*-N seed 0 by the loss or the inputs AND by training noise. The F*-N seeds 1 and 2 show how much two other seeds move the same numbers; "
        "the comparison is crude (two seeds).",
        f"- R2 is computed around the mean of the EVAL rows it is scored on and has no lower bound. A representation with no signal scores clearly below 0, and the null median next to each R2 shows where "
        f"\"no signal\" sits (F*-N seed 0: R2_theta_tilde {eb['r2_theta_tilde']:.3f}, null median {eb['null_median_theta_tilde']:.3f}). CR and CE can be above 1.",
        "- p-values are per cell and not corrected for the number of cells. No confidence interval is given: 3 EVAL units, dependent cycles.",
        "- EVAL unit 14 is outside the dev range of the W summaries on every cycle (PB_checks.md). Part of any EVAL R2 is extrapolation. The unit-11 row is the only one inside the dev range and has little power.",
        "- A GRL adversary loss is not evidence of erasure. The R2 here comes from a fresh probe fit on the dev R of the row.",
        "- The own head of a row is the model's RUL head. A head whose RMSE is near the RMSE of the constant predictor (below the table) learned little; F4 is read with that in mind. "
        "The regime row has other inputs, so its own-head RMSE is not comparable to F*-N in the way a GRL row is. The LEACE row has no own head.",
        "- Columns marked \"added\" are not in the PLAN (DEC-57 f). They do not enter Table P11-A.", "",
        f"## Table ER1: {GROUP_LABEL['eval']}", "", f"Before = F*-N seed 0 (R2_W {eb['r2_w']:.3f}, R2_theta_tilde {eb['r2_theta_tilde']:.3f}, p {eb['p_theta_tilde']:.3f}). CR = 1 - R2_W(after) / R2_W(before); "
        "CE = 1 - R2_theta_tilde(after) / R2_theta_tilde(before); delta R2 = after - before (DEC-55 b).", "",
    ]  # fmt: skip
    L += _main_table(info, "eval")
    reasons = sorted({r["groups"]["eval"][k]["reason"] for r in info["rows"] for k in ("cr", "ce") if r["groups"]["eval"][k]["status"] == "undefined"})
    if reasons:
        L += ["", "Why a value is undefined: " + " | ".join(reasons) + "."]
    L += [
        "", f"Claim 2 (Table P11-A as written): CR and CE are both defined for {c2['n_cr_and_ce_defined']} of {c2['n_rows']} rows, which gives **{c2['status_table_p11a_as_written']}**. "
        "ER1 does not set the status of Claim 2 (scripts/claims.py does, at P11)."
        + (" The count follows from the rule of AMD-10; it is not a finding about erasure." if c2["n_cr_and_ce_defined"] == 0 else ""), "",
        "## Added columns: skill above the permutation null, and the seed reference (not in the PLAN)", "",
        "S = headline R2 minus the median of its own permutation null. CR_null = 1 - S_W(after) / S_W(before) and CE_null = 1 - S_theta_tilde(after) / S_theta_tilde(before), "
        "defined when S(before) > 0 and p(before) < P_SIG. They move the zero of the formulas from R2 = 0 to the level of \"no signal\". Last two columns: is the change larger than the seed spread.", "",
    ]  # fmt: skip
    L += _added_table(info, "eval")
    L += ["", f"Rows with CR_null and CE_null both defined: {c2['n_cr_null_and_ce_null_defined']} of {c2['n_rows']}. This count is information only and is not used by Table P11-A.", "",
          "### Reference rows: F*-N seeds 0, 1, 2 and the constant predictor", ""]
    L += _reference_table(info, "eval")
    L += ["", "### Random-concept control for LEACE (added)", ""] + _control_lines(info) + [""]
    L += [f"## Secondary row: {GROUP_LABEL['secondary']}", "", "Same columns. Unit 11 has 59 cycles and the p-values come from permutations inside the 6 dev units, scored on those 59 cycles.", ""]
    L += _main_table(info, "secondary")
    L += ["", "Added columns, unit 11:", ""] + _added_table(info, "secondary") + ["", "Reference rows, unit 11:", ""] + _reference_table(info, "secondary") + [""]
    per = [(BASE_ID, info["references"][0]["label"])] + [(r["id"], r["label"]) for r in info["rows"]] + [(s, info["references"][i + 1]["label"]) for i, s in enumerate(SEED_IDS)]
    for g in GROUPS:
        L += [f"## All targets: {GROUP_LABEL[g]}", ""]
        L += ["#### theta_tilde_j", ""] + _per_target_table(info, g, targets.TILDE_COLS, per) + [""]
        L += ["#### c (cycle number) and the 6 W summaries", ""] + _per_target_table(info, g, [targets.C_COL] + targets.W_COLS, per) + [""]
    L += [
        "## Checks made before any variant was probed", "",
        f"- Cells of F*-N seeds 0, 1, 2 recomputed here equal PB1.json: largest difference {info['baseline_check']['max_abs_diff']:.2g} (limit {info['baseline_check']['tolerance']:g}).",
        f"- The eraser refit here reproduces the G7.2 record: difference {info['g72_reproduction']['max_abs_diff_to_record']:.2g} (limit {info['g72_reproduction']['tolerance']:g}); "
        f"concept-erasure {info['g72_reproduction']['concept_erasure']}.",
        "- G6.1, G6.2 (PB_checks.json), G7.1, G7.2 (P7_checks.json) and G7.3 (P7_runs.json) are on record as passed for the files in use. All 10 representation files equal their hash lists.", "",
        f"Plot R7.2: `{OUT_NAMES['svg']}` (three panels: A the PLAN's CR against CE, B added CR_null against CE_null, C added CR against delta R2_theta_tilde). "
        f"SHA-256 of the W-summary file: `{info['wsum_sha256']}`.", "",
    ]  # fmt: skip
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------- plot R7.2 (SVG, standard library only)

INK, INK2, GRID, SURFACE, ZERO = "#0b0b0b", "#52514e", "#e3e2dd", "#fcfcfb", "#9a998f"
FAMILY_COLOR = {"GRL": "#2a78d6", "REGN": "#eb6834", "LEACE": "#1baf7a"}  # slots 1 to 3 of the reference palette: validated for scatter (all pairs, light)
CLOUD = "#b9b8b0"
BAND = "#dde7f5"


def _ticks(lo, hi, n=5):
    if not hi > lo:
        lo, hi = lo - 0.5, hi + 0.5
    raw = (hi - lo) / n
    mag = 10 ** np.floor(np.log10(raw))
    step = next(m * mag for m in (1, 2, 5, 10) if raw <= m * mag * (1 + 1e-12))
    t, out = np.ceil(lo / step - 1e-9) * step, []
    while t <= hi + 1e-9 * step:
        out.append(round(float(t), 10) + 0.0)
        t += step
    return out


def _range(values, include=()):
    v = [float(x) for x in list(values) + list(include)]
    lo, hi = min(v), max(v)
    pad = 0.08 * (hi - lo if hi > lo else 1.0)
    return lo - pad, hi + pad


def _marker(kind, x, y, color, r=6.0):
    ring = f'stroke="{SURFACE}" stroke-width="2"'
    if kind == "f4":
        pts = f"{x:.2f},{y - r * 1.3:.2f} {x + r * 1.3:.2f},{y:.2f} {x:.2f},{y + r * 1.3:.2f} {x - r * 1.3:.2f},{y:.2f}"
        return f'<polygon points="{pts}" fill="{color}" {ring}/>'
    if kind == "regime":
        return f'<rect x="{x - r:.2f}" y="{y - r:.2f}" width="{2 * r:.2f}" height="{2 * r:.2f}" fill="{color}" {ring}/>'
    if kind == "leace":
        pts = f"{x:.2f},{y - r * 1.25:.2f} {x + r * 1.2:.2f},{y + r:.2f} {x - r * 1.2:.2f},{y + r:.2f}"
        return f'<polygon points="{pts}" fill="{color}" {ring}/>'
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{color}" {ring}/>'


def _wrap(text, width=58):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return lines + ([cur] if cur else [])


def _label(x, y, text, placed, box):
    """A text label next to a marker at (x, y). The first of six places that overlaps no marker or earlier label and stays inside the panel; the first place if none is free."""
    wd, ht = 6.8 * len(text), 13.0
    options = [(9, -8), (9, 18), (-9 - wd, -8), (-9 - wd, 18), (-wd / 2, -14), (-wd / 2, 24)]
    bx0, by0, bw, bh = box
    chosen = None
    for dx, dy in options:
        r = (x + dx - 1, y + dy - ht + 2, wd + 2, ht + 2)
        inside = r[0] >= bx0 and r[0] + r[2] <= bx0 + bw and r[1] >= by0 and r[1] + r[3] <= by0 + bh
        clash = any(r[0] < o[0] + o[2] and o[0] < r[0] + r[2] and r[1] < o[1] + o[3] and o[1] < r[1] + r[3] for o in placed)
        if inside and not clash:
            chosen = (dx, dy, r)
            break
    if chosen is None:
        dx, dy = options[0]
        chosen = (dx, dy, (x + dx - 1, y + dy - ht + 2, wd + 2, ht + 2))
    placed.append(chosen[2])
    return f'<text x="{x + chosen[0]:.2f}" y="{y + chosen[1]:.2f}" font-size="12" fill="{INK}">{escape(text)}</text>'


def _panel(x0, y0, w, h, title, xlabel, ylabel, points, band=None, cloud=None, empty=None):
    """One scatter panel. points: [(x, y, label, kind, color)]. band: (half-width, label) horizontal band around y = 0. cloud: [(x, y)] grey points. empty: lines of text if there is no point."""
    s = [f'<text x="{x0}" y="{y0 - 22}" font-size="15" font-weight="bold" fill="{INK}">{escape(title)}</text>']
    xs = [p[0] for p in points] + [c[0] for c in (cloud or [])]
    ys = [p[1] for p in points] + [c[1] for c in (cloud or [])] + ([band[0], -band[0]] if band else [])
    if xs:
        xlo, xhi = _range(xs, include=(0.0,))
        ylo, yhi = _range(ys, include=(0.0,))
    else:
        xlo, xhi, ylo, yhi = -0.1, 1.1, -0.1, 1.1
    sx = lambda v: x0 + (v - xlo) / (xhi - xlo) * w  # noqa: E731
    sy = lambda v: y0 + h - (v - ylo) / (yhi - ylo) * h  # noqa: E731
    s.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="none" stroke="{GRID}"/>')
    for t in _ticks(xlo, xhi):
        s.append(f'<line x1="{sx(t):.2f}" y1="{y0}" x2="{sx(t):.2f}" y2="{y0 + h}" stroke="{GRID}"/>')
        s.append(f'<text x="{sx(t):.2f}" y="{y0 + h + 18}" font-size="12" text-anchor="middle" fill="{INK2}">{t:g}</text>')
    for t in _ticks(ylo, yhi):
        s.append(f'<line x1="{x0}" y1="{sy(t):.2f}" x2="{x0 + w}" y2="{sy(t):.2f}" stroke="{GRID}"/>')
        s.append(f'<text x="{x0 - 8}" y="{sy(t) + 4:.2f}" font-size="12" text-anchor="end" fill="{INK2}">{t:g}</text>')
    if xlo < 0 < xhi:
        s.append(f'<line x1="{sx(0):.2f}" y1="{y0}" x2="{sx(0):.2f}" y2="{y0 + h}" stroke="{ZERO}"/>')
    if ylo < 0 < yhi:
        s.append(f'<line x1="{x0}" y1="{sy(0):.2f}" x2="{x0 + w}" y2="{sy(0):.2f}" stroke="{ZERO}"/>')
    s.append(f'<text x="{x0 + w / 2:.1f}" y="{y0 + h + 40}" font-size="13" text-anchor="middle" fill="{INK2}">{escape(xlabel)}</text>')
    s.append(f'<text transform="translate({x0 - 52},{y0 + h / 2:.1f}) rotate(-90)" font-size="13" text-anchor="middle" fill="{INK2}">{escape(ylabel)}</text>')
    if band:
        top, bot = sy(band[0]), sy(-band[0])
        s.append(f'<rect x="{x0}" y="{top:.2f}" width="{w}" height="{bot - top:.2f}" fill="{BAND}" fill-opacity="0.7"/>')
    for cx, cy in cloud or []:
        s.append(f'<circle cx="{sx(cx):.2f}" cy="{sy(cy):.2f}" r="3" fill="{CLOUD}" fill-opacity="0.8"/>')
    placed = [(sx(px) - 9, sy(py) - 9, 18, 18) for px, py, *_ in points]  # the markers
    for px, py, label, kind, color in points:
        s.append(_marker(kind, sx(px), sy(py), color))
    for px, py, label, kind, color in points:
        s.append(_label(sx(px), sy(py), label, placed, (x0, y0, w, h)))
    if not points:
        for j, line in enumerate(empty or []):
            s.append(f'<text x="{x0 + w / 2:.1f}" y="{y0 + h / 2 - 20 + 20 * j:.1f}" font-size="13" text-anchor="middle" fill="{INK}">{escape(line)}</text>')
    return s


SHORT = {"grl": lambda r: f"{r['lambda']:g}", "f4": lambda r: "F4", "regime": lambda r: "REGN", "leace": lambda r: "LEACE"}


def plot_svg(info):
    rows = info["rows"]
    g = "eval"
    color = lambda r: FAMILY_COLOR[r["family"]]  # noqa: E731
    pts_a = [(r["groups"][g]["cr"]["value"], r["groups"][g]["ce"]["value"], SHORT[r["kind"]](r), r["kind"], color(r)) for r in rows
             if r["groups"][g]["cr"]["status"] == "defined" and r["groups"][g]["ce"]["status"] == "defined"]  # fmt: skip
    why = sorted({r["groups"][g]["ce"]["reason"] for r in rows if r["groups"][g]["ce"]["status"] == "undefined"})
    empty = None
    if not pts_a:
        empty = ["No point: CE (or CR) is undefined for all rows."] + _wrap("; ".join(why)[:300]) + ["This follows from the rule of AMD-10; it is not a finding about erasure."]
    pts_b = [(r["groups"][g]["cr_null"]["value"], r["groups"][g]["ce_null"]["value"], SHORT[r["kind"]](r), r["kind"], color(r)) for r in rows
             if r["groups"][g]["cr_null"]["status"] == "defined" and r["groups"][g]["ce_null"]["status"] == "defined"]  # fmt: skip
    pts_c = [(r["groups"][g]["cr"]["value"], r["groups"][g]["delta_r2_theta_tilde"], SHORT[r["kind"]](r), r["kind"], color(r)) for r in rows if r["groups"][g]["cr"]["status"] == "defined"]
    cl = info["control"]["draws"]
    cloud = [(a, b) for a, b in zip(cl["cr"] or [], cl["delta_r2_theta_tilde"])]
    W, H, pw, ph, top = 1560, 600, 440, 380, 70
    xs = [70, 600, 1110]
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif">',
        "<title>R7.2: context removal against collateral erasure, N-CMAPSS DS02, 3 EVAL units</title>",
        "<desc>Panel A: CR against CE as the PLAN defines them. Panel B (added): CR_null against CE_null. Panel C (added): CR against the change in R2_theta_tilde. "
        "One seed per row. Written by audit/er1.py (DEC-57).</desc>",
        f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>',
        f'<text x="70" y="26" font-size="17" font-weight="bold" fill="{INK}">R7.2: context removal (CR) against collateral erasure, N-CMAPSS DS02, tap R, 3 EVAL units</text>',
    ]
    out += _panel(xs[0], top, pw, ph, "A. CR against CE (PLAN P7.9)", "CR = 1 - R2_W(after) / R2_W(before)", "CE = 1 - R2_theta_tilde(after) / R2_theta_tilde(before)", pts_a, empty=empty)
    out += _panel(xs[1], top, pw, ph, "B. CR_null against CE_null (added)", "CR_null (zero = permutation null)", "CE_null", pts_b,
                  empty=["No point: CR_null or CE_null is undefined for all rows."])  # fmt: skip
    out += _panel(xs[2], top, pw, ph, "C. CR against change in R2_theta_tilde (added)", "CR", "delta R2_theta_tilde = after - before", pts_c,
                  band=(info["seed_spread"][g]["theta_tilde"], "F*-N seed spread"), cloud=cloud)  # fmt: skip
    ly = top + ph + 78
    lx = 70
    for kind, fam, label in (("grl", "GRL", "GRL lambda (label = lambda)"), ("f4", "GRL", "F4 (GRL lambda 10)"), ("regime", "REGN", "regime normalization"), ("leace", "LEACE", "LEACE")):
        out.append(_marker(kind, lx + 8, ly - 4, FAMILY_COLOR[fam]))
        out.append(f'<text x="{lx + 22}" y="{ly}" font-size="12" fill="{INK2}">{escape(label)}</text>')
        lx += 40 + 7.2 * len(label)
    out.append(f'<circle cx="{lx + 8}" cy="{ly - 4}" r="3" fill="{CLOUD}"/>')
    txt = f"random-concept LEACE, {info['control']['k']} draws (panel C)"
    out.append(f'<text x="{lx + 22}" y="{ly}" font-size="12" fill="{INK2}">{escape(txt)}</text>')
    lx += 40 + 7.2 * len(txt)
    out.append(f'<rect x="{lx}" y="{ly - 12}" width="22" height="12" fill="{BAND}"/>')
    out.append(f'<text x="{lx + 30}" y="{ly}" font-size="12" fill="{INK2}">F*-N seed spread (panel C)</text>')
    out.append(f'<text x="70" y="{ly + 28}" font-size="12" fill="{INK2}">One seed per row. Panels B and C and the grey points are added (DEC-57 f), not in the PLAN. {escape(FC_NOTE)}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------------------------- command line


def _write(path, text):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")


def build_parser():
    ap = argparse.ArgumentParser(prog="audit.er1", description=__doc__.split("\n")[0])
    ap.add_argument("--cache-dir")
    ap.add_argument("--splits")
    ap.add_argument("--wsum")
    ap.add_argument("--manifest", default=str(ROOT / "docs" / "results" / "P6_inputs.sha256"))
    ap.add_argument("--p6-reps-dir", default=str(ROOT / P6_REPS_DIR))
    ap.add_argument("--p6-reps-manifest", default=str(ROOT / "docs" / "results" / "P6_representations.sha256"))
    ap.add_argument("--p7-reps-dir", default=str(ROOT / P7_REPS_DIR))
    ap.add_argument("--p7-reps-manifest", default=str(ROOT / "docs" / "results" / "P7_representations.sha256"))
    ap.add_argument("--checks", default=str(ROOT / "docs" / "results" / "PB_checks.json"))
    ap.add_argument("--p7-checks", default=str(ROOT / "docs" / "results" / p7_checks.CHECKS_JSON))
    ap.add_argument("--p7-runs", default=str(ROOT / "docs" / "results" / "P7_runs.json"))
    ap.add_argument("--pb1", default=str(ROOT / "docs" / "results" / "PB1.json"))
    ap.add_argument("--out-dir", default=str(ROOT / "docs" / "results"))
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    t0 = time.time()
    try:
        consts = constants()
        rows_spec = variant_rows()
        inp = targets.load_inputs(args.cache_dir, args.splits, args.wsum, args.manifest)
        pb1.check_gates(args.checks, inp)  # G6.1 and G6.2, before any representation is read
        data = targets.build_targets(inp)
        groups, sec_unit = eval_groups(data)
        d6 = pb1.read_rep_manifest(args.p6_reps_manifest)
        if not Path(args.p7_reps_manifest).is_file():
            raise targets.InputMismatch(f"{args.p7_reps_manifest} is missing. The P7b run (scripts/run_p7b.sh at tag v1.0.1) must have been done first.")
        d7 = targets.read_manifest(args.p7_reps_manifest)
        reps = {mid: load_rep(mid, args.p6_reps_dir, d6, data, "docs/results/P6_representations.sha256") for mid in P6_IDS}
        gates7 = p7_checks.require_gates(args.p7_checks, reps[BASE_ID]["sha256"], inp["wsum_sha256"])  # G7.1 and G7.2
        best_pt = read_runs_record(args.p7_runs)  # G7.3
        for rid in run_ids(rows_spec):
            reps[rid] = load_rep(rid, args.p7_reps_dir, d7, data, "docs/results/P7_representations.sha256")
            want = best_pt.get(rid)
            if want is None or reps[rid]["meta"].get("best_pt_sha256") != want:
                raise targets.InputMismatch(f"{rid}: best_pt_sha256 in the representation file ({str(reps[rid]['meta'].get('best_pt_sha256'))[:12]}...) is not the one in P7_runs.json ({str(want)[:12]}...)")
        for rid, rep in reps.items():
            if not np.array_equal(rep["y"], reps[BASE_ID]["y"]):
                raise targets.InputMismatch(f"{rid}: y differs from the baseline file")
        names, y_cols = data.columns()
        base_r, y_rul = reps[BASE_ID]["R"], reps[BASE_ID]["y"]
        leace_r, z_dev = leace_erased(base_r, data)
        z_dev_ok = check_g72_reproduced(base_r, z_dev, data, gates7)
    except (targets.InputMismatch, FileNotFoundError, AssertionError, ValueError, KeyError, json.JSONDecodeError, ModuleNotFoundError) as exc:
        print(f"STOP: {exc}")
        return 2
    print(f"G6.1, G6.2, G7.1, G7.2 and G7.3 are on record as passed. {len(reps)} representation files read, SHA-256 equal to the hash lists. {data.n} cycles, EVAL units {data.eval_units}, "
          f"secondary row = unit {sec_unit}. The eraser reproduces the G7.2 record (difference {z_dev_ok['max_abs_diff_to_record']:.2g}).")
    perms = controls.make_permutations(data.unit[data.dev], consts["N_PERM"])
    cells, extras = {}, {}
    try:
        for mid in P6_IDS:  # the baseline check first: no variant is probed before it passes
            cells[mid] = cell(reps[mid]["R"], data, y_cols, perms, groups, y_rul)
        check = check_against_pb1(cells, args.pb1, {m: reps[m]["sha256"] for m in P6_IDS})
        print(f"Baseline check: F*-N seeds 0, 1, 2 recomputed here equal PB1.json (largest difference {check['max_abs_diff']:.2g}, limit {check['tolerance']:g}).")
        for rid, kind, lam, label in rows_spec:
            cells[rid] = cell(leace_r if kind == "leace" else reps[rid]["R"], data, y_cols, perms, groups, y_rul)
        for mid in P6_IDS + run_ids(rows_spec):
            extras[mid] = {"own_head": own_head(reps[mid], data, groups)}
        extras[LEACE_ID] = {"own_head": None}
        const_rmse = constant_predictor_rmse(reps[BASE_ID], data, groups)
        rows, refs, spread = build(data, cells, extras, consts["P_SIG"], rows_spec)
        ctrl = random_concept_control(base_r, data, y_cols, y_rul)
        leace_m = rows[-1]["groups"]["eval"]
        control = summarize_control(ctrl, cells[BASE_ID]["eval"]["headline_w"]["r2"], cells[BASE_ID]["eval"]["headline"]["r2"], leace_m["delta_r2_w"], leace_m["delta_r2_theta_tilde"])
    except (targets.InputMismatch, AssertionError, ValueError) as exc:
        print(f"STOP: {exc}")
        return 2
    info = {
        "n_perm": consts["N_PERM"], "p_sig": consts["P_SIG"], "secondary_unit": sec_unit, "target_names": names, "fc_note": FC_NOTE,
        "wsum_sha256": inp["wsum_sha256"], "rep_sha256": {mid: reps[mid]["sha256"] for mid in reps}, "baseline_check": check, "g72_reproduction": z_dev_ok,
        "constant_predictor_rmse": const_rmse, "rows": rows, "references": refs, "seed_spread": spread, "control": control, "claim2": claim2_count(rows),
        "cells": {k: v for k, v in cells.items()},
    }  # fmt: skip
    out = Path(args.out_dir)
    _write(out / OUT_NAMES["md"], markdown(info))
    pb1.write_json(out / OUT_NAMES["json"], info)
    _write(out / OUT_NAMES["svg"], plot_svg(info))

    c2 = info["claim2"]
    eb = refs[0]["groups"]["eval"]
    print(f"\nF*-N seed 0 (before), 3 EVAL units: R2_W {eb['r2_w']:.3f} (p {eb['p_w']:.3f}), R2_theta_tilde {eb['r2_theta_tilde']:.3f} (p {eb['p_theta_tilde']:.3f}, null median {eb['null_median_theta_tilde']:.3f}).")
    print("Row                         R2_W   dR2_W   CR        R2_th   dR2_th  CE         S_th    CE_null    RUL probe  own head")
    for r in rows:
        m = r["groups"]["eval"]
        print(f"  {r['label']:26s} {m['r2_w']:6.3f} {m['delta_r2_w']:+7.3f} {_measure_text(m['cr']):>9s} {m['r2_theta_tilde']:7.3f} {m['delta_r2_theta_tilde']:+7.3f} "
              f"{_measure_text(m['ce']):>10s} {m['s_theta_tilde']:+7.3f} {_measure_text(m['ce_null']):>10s} {m['rul_probe_rmse']:9.2f}  {_own(r['own_head_rmse'], 'eval'):>8s}")  # fmt: skip
    sp, ctl = info["seed_spread"]["eval"], info["control"]
    print(f"Seed reference (F*-N seeds 1, 2 against seed 0): largest change in R2_W {sp['w']:.3f}, in R2_theta_tilde {sp['theta_tilde']:.3f}. "
          f"RMSE of the constant predictor on the 3 EVAL units: {const_rmse['eval']:.2f}.")
    print(f"Random-concept control ({ctl['k']} draws): median delta R2_W {ctl['delta_r2_w']['median']:+.3f}, median delta R2_theta_tilde {ctl['delta_r2_theta_tilde']['median']:+.3f}; "
          f"LEACE row: {ctl['leace_delta_r2_w']:+.3f} and {ctl['leace_delta_r2_theta_tilde']:+.3f}; draws that lost at least as much: R2_W {ctl['n_draws_delta_w_as_small_or_smaller']}, "
          f"R2_theta_tilde {ctl['n_draws_delta_theta_tilde_as_small_or_smaller']}.")
    print(f"Claim 2, Table P11-A as written: CR and CE both defined for {c2['n_cr_and_ce_defined']} of {c2['n_rows']} rows -> {c2['status_table_p11a_as_written']} (not set here).")
    print(f"\nER1 done. Records in {out}. {time.time() - t0:.0f} s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
