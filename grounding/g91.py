"""G9.1: synthetic check of the three conformal procedures. NumPy only.  (PLAN G9.1; design fixed in DEC-69 (c) before it was run.)

    python -m grounding.g91                       # 1,000 trials, writes docs/results/P9_g91.json, exit code 0 if PASS, 1 if not

PLAN rule: the mean coverage over 1,000 trials is in [0.88, 0.92]. It is read here per cell: all 8 cells must be inside the window.
Each trial makes a calibration set (n_cal = 500) and a test set (n_test = 500) from a made-up world, calibrates, and measures the coverage on the test set.
Cells (alpha = CONFORMAL_ALPHA = 0.1):
    APS, K = 19:  z ~ N(0, 2^2) per class; the true probabilities are softmax(z); the label is drawn from them. The probabilities the procedure sees are
                  softmax(z / T) with T = 1 (calibrated), 0.5 (overconfident) and 2 (underconfident).
    LAC, binary:  z ~ N(0, 2^2); the label is Bernoulli(sigmoid(z)). The procedure sees sigmoid(z / T), T = 1, 0.5, 2.
    RUL:          x ~ U(0, 1); y = 100 x + e, e ~ N(0, (5 + 10 x)^2); the prediction is 100 x + b, b = 0 and 5.
Trial t of cell c uses numpy.random.default_rng([SEED, t, c]).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from grounding import conformal as cf

SCHEMA = "p9_g91/1"
WINDOW = (0.88, 0.92)
N_TRIALS = 1000
N_CAL = 500
N_TEST = 500
K = 19
SEED = 0
ALPHA = 0.1
Z_SD = 2.0
CELLS = (
    ("aps", "calibrated", 1.0), ("aps", "overconfident", 0.5), ("aps", "underconfident", 2.0),
    ("lac", "calibrated", 1.0), ("lac", "overconfident", 0.5), ("lac", "underconfident", 2.0),
    ("rul", "unbiased", 0.0), ("rul", "biased", 5.0),
)
BROKEN = (None, "aps_mismatch", "lac_level", "rul_half")   # sabotaged procedures, for the self-test of the check (not part of the gate)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _draw_class(p, rng):
    r = rng.random(p.shape[0])
    return np.minimum((np.cumsum(p, axis=1) < r[:, None]).sum(axis=1), p.shape[1] - 1)


def trial(kind, par, rng, n_cal=N_CAL, n_test=N_TEST, alpha=ALPHA, broken=None):
    """One trial. Returns (coverage, size) where size is the mean set size (aps, lac) or the interval width (rul)."""
    n = n_cal + n_test
    if kind == "aps":
        z = rng.normal(0.0, Z_SD, size=(n, K))
        y = _draw_class(cf.softmax(z), rng)
        seen = cf.softmax(z / par)
        u = rng.random(n)
        q = cf.qhat(cf.aps_scores(seen[:n_cal], y[:n_cal], u[:n_cal]), alpha)
        sets = cf.aps_sets(seen[n_cal:], q, np.ones(n_test) if broken == "aps_mismatch" else u[n_cal:])
        return cf.set_coverage(sets, y[n_cal:]), float(sets.sum(axis=1).mean())
    if kind == "lac":
        z = rng.normal(0.0, Z_SD, size=n)
        y = (rng.random(n) < _sigmoid(z)).astype(int)
        seen = _sigmoid(z / par)
        a = alpha / 2.0 if broken == "lac_level" else alpha
        q = cf.lac_calibrate_binary(seen[:n_cal], y[:n_cal], a)
        sets = cf.lac_sets(cf.binary_probs(seen[n_cal:]), q)
        return cf.set_coverage(sets, y[n_cal:]), float(sets.sum(axis=1).mean())
    if kind == "rul":
        x = rng.random(n)
        y = 100.0 * x + rng.normal(0.0, 1.0, size=n) * (5.0 + 10.0 * x)
        pred = 100.0 * x + par
        q = cf.rul_calibrate(pred[:n_cal], y[:n_cal], alpha)
        if broken == "rul_half":
            q = q / 2.0
        return cf.interval_coverage(pred[n_cal:], y[n_cal:], q), 2.0 * q
    raise ValueError(kind)


def run(n_trials=N_TRIALS, n_cal=N_CAL, n_test=N_TEST, alpha=ALPHA, seed=SEED, broken=None, window=WINDOW):
    if broken not in BROKEN:
        raise ValueError(broken)
    cells = []
    for c, (kind, name, par) in enumerate(CELLS):
        cov = np.empty(n_trials)
        size = np.empty(n_trials)
        for t in range(n_trials):
            cov[t], size[t] = trial(kind, par, np.random.default_rng([seed, t, c]), n_cal, n_test, alpha, broken)
        m = float(cov.mean())
        cells.append({
            "procedure": kind, "variant": name, "parameter": par, "n_trials": n_trials, "mean_coverage": m, "sd_coverage": float(cov.std(ddof=1)),
            "min_coverage": float(cov.min()), "max_coverage": float(cov.max()), "mean_size_or_width": float(size.mean()), "in_window": bool(window[0] <= m <= window[1]),
        })
    return {
        "schema": SCHEMA, "gate": "G9.1", "rule": "mean coverage over the trials is in the window, in every cell", "window": list(window), "alpha": alpha,
        "n_trials": n_trials, "n_cal": n_cal, "n_test": n_test, "K": K, "seed": seed, "z_sd": Z_SD, "broken": broken, "cells": cells,
        "ok": bool(all(c["in_window"] for c in cells)),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="docs/results/P9_g91.json")
    ap.add_argument("--trials", type=int, default=N_TRIALS)
    a = ap.parse_args(argv)
    if a.trials != N_TRIALS:
        print(f"note: {a.trials} trials, not the {N_TRIALS} of the PLAN. The record says so.", file=sys.stderr)
    rec = run(n_trials=a.trials)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(out)
    for c in rec["cells"]:
        print(f"{c['procedure']:>3} {c['variant']:<15} mean coverage {c['mean_coverage']:.4f} (sd {c['sd_coverage']:.4f}, min {c['min_coverage']:.3f}, max {c['max_coverage']:.3f}) {'in' if c['in_window'] else 'OUT OF'} window")
    print(f"G9.1: {'PASS' if rec['ok'] else 'FAIL'}  window {WINDOW}  record {out}")
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
