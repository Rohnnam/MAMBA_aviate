"""P6.8. Permutation null for the probe bench. PLAN P6.8, DEC-50 (e).

For one representation and a set of targets (the columns of y):
    1. Permute the target over the cycles of each dev unit (inside the unit).
    2. Fit the probe on the permuted dev target (alpha chosen again by LOUO).
    3. Predict the EVAL cycles and score them against the TRUE EVAL target.
    4. Repeat N_PERM times.
    p = (1 + count(null >= observed)) / (N_PERM + 1).

The permutations are drawn once with numpy default_rng(0): for each permutation, the dev units in increasing order, one
`permutation` call per unit. They depend only on the sizes of the dev units, so every representation and every target uses the same
ones, and all columns of one call share a permutation (a "headline" over several columns is therefore a joint test).
Scoring rows: groups of EVAL rows (the 3 EVAL units, unit 11 only). Each group has its own R2 (SST around the mean of the group).

NumPy only (R10).
"""
from __future__ import annotations

import numpy as np

from audit.probes import constants


def make_permutations(unit_dev, n_perm=None, seed=0):
    """(n_perm, n_dev) integer array. Row k: position i takes the target of row perms[k, i]. Positions of one unit only take rows of that unit."""
    n_perm = constants()["N_PERM"] if n_perm is None else int(n_perm)
    unit_dev = np.asarray(unit_dev)
    rng = np.random.default_rng(seed)
    units = sorted(set(unit_dev.tolist()))
    where = {u: np.flatnonzero(unit_dev == u) for u in units}
    out = np.empty((n_perm, len(unit_dev)), dtype=np.int64)
    for k in range(n_perm):
        for u in units:
            pos = where[u]
            out[k, pos] = pos[rng.permutation(len(pos))]
    return out


def p_value(observed, null):
    """(1 + count(null >= observed)) / (n_null + 1). observed: (m,), null: (n_null, m)."""
    null = np.asarray(null)
    return (1.0 + (null >= np.asarray(observed)[None, :]).sum(axis=0)) / (null.shape[0] + 1.0)


def permutation_test(probe, y_dev, y_eval, groups, perms, max_columns=1500):
    """Observed R2 and permutation null for each column of y.

    probe: audit.probes.Probe. y_dev: (n_dev, m). y_eval: (n_eval, m). groups: {name: bool mask over the EVAL rows}.
    Returns {name: {"r2": (m,), "null": (n_perm, m), "p": (m,)}}.
    """
    y_dev = np.asarray(y_dev, dtype=np.float64)
    y_eval = np.asarray(y_eval, dtype=np.float64)
    if y_dev.ndim == 1:
        y_dev = y_dev[:, None]
    if y_eval.ndim == 1:
        y_eval = y_eval[:, None]
    m = y_dev.shape[1]
    if y_eval.shape != (probe.n_eval, m) or y_dev.shape[0] != probe.n_dev:
        raise ValueError(f"y_dev {y_dev.shape} and y_eval {y_eval.shape} do not fit the probe ({probe.n_dev} dev rows, {probe.n_eval} EVAL rows)")
    perms = np.asarray(perms)
    if perms.ndim != 2 or perms.shape[1] != probe.n_dev:
        raise ValueError("perms needs shape (n_perm, n_dev)")
    if not np.array_equal(np.sort(perms, axis=1), np.broadcast_to(np.arange(probe.n_dev), perms.shape)):
        raise AssertionError("a row of perms is not a permutation of the dev rows")
    if not (probe.unit_dev[perms] == probe.unit_dev[None, :]).all():  # the permutation stays inside each dev unit
        raise AssertionError("a permutation moves a target value to another unit")
    masks = {g: np.asarray(mk, dtype=bool) for g, mk in groups.items()}
    for g, mk in masks.items():
        if mk.shape != (probe.n_eval,) or mk.sum() < 3:
            raise ValueError(f"group {g!r} needs a mask over the {probe.n_eval} EVAL rows with at least 3 rows")
    sst = {g: ((y_eval[mk] - y_eval[mk].mean(axis=0)) ** 2).sum(axis=0) for g, mk in masks.items()}
    if any(np.any(v <= 0) for v in sst.values()):
        raise ValueError("a target is constant on a group of EVAL rows, R2 is not defined")

    pred, _ = probe.fit_predict(y_dev)
    obs = {g: 1.0 - ((y_eval[mk] - pred[mk]) ** 2).sum(axis=0) / sst[g] for g, mk in masks.items()}
    null = {g: np.empty((perms.shape[0], m)) for g in masks}
    step = max(1, max_columns // m)
    for a in range(0, perms.shape[0], step):
        chunk = perms[a : a + step]
        k = chunk.shape[0]
        y_perm = np.concatenate([y_dev[chunk[i]] for i in range(k)], axis=1)  # column i * m + j
        pred_p, _ = probe.fit_predict(y_perm)
        pred_p = pred_p.reshape(probe.n_eval, k, m)
        for g, mk in masks.items():
            sse = ((y_eval[mk][:, None, :] - pred_p[mk]) ** 2).sum(axis=0)  # (k, m)
            null[g][a : a + k] = 1.0 - sse / sst[g]
    return {g: {"r2": obs[g], "null": null[g], "p": p_value(obs[g], null[g])} for g in masks}


def headline(result_group, columns):
    """Mean of the R2 of the given columns, and its p-value under the joint permutation (the same permutation in every column)."""
    cols = list(columns)
    obs = np.array([result_group["r2"][cols].mean()])
    null = result_group["null"][:, cols].mean(axis=1)[:, None]
    return float(obs[0]), float(p_value(obs, null)[0])
