"""P6.5, P6.6. Ridge probes for the probe bench. PLAN P6, DEC-50 (a), (e), (i).

A probe reads a fixed representation X (one row per cycle, all 648 cycles of the model file) and predicts a target.

    standardize   with the mean and the standard deviation of the DEV cycles only (a dimension with zero deviation gets 1)
    penalty alpha  from RIDGE_ALPHAS, the one with the smallest squared error summed over the leave-one-unit-out (LOUO) folds
                   of the dev units. The first alpha wins a tie.
    fit           ridge with an unpenalized intercept on all dev cycles. Predict the EVAL cycles.
    R2            1 - SSE / SST on EVAL cycles, SST around the EVAL mean of the target. R2 has no lower bound.

The ridge solution is linear in the target. So the factorization of X (one SVD per fold) is done once, and any number of
targets (or permuted targets) are fitted together as columns. This is only a faster way to compute the same numbers; the
unit tests compare it with a direct solve of the normal equations.

G6.4: `fit_standardizer` takes the unit of every row and raises AssertionError if one of them is not a dev unit.
`Probe` computes the standardization from the dev rows only, and uses the EVAL rows only as rows to predict.

NumPy only (R10). No torch, no data module.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

# Values of the PLAN (Section 4.5). configs/plan_constants.yaml is checked against them when it has the key as a number or a list.
PLAN_CONSTANTS = {
    "N_PERM": 200,
    "P_SIG": 0.05,
    "SYNTH_R2_TARGET": 0.3,
    "CLAIM1_MARGIN": 0.05,
    "CAUSAL_ALPHAS": [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0],
    "RIDGE_ALPHAS": [float(v) for v in np.logspace(-3, 3, 13)],
    "SPLINE_KNOTS": 5,
    "THETA_VAR_MIN": 1e-8,
}


def constants(path=None) -> dict:
    """The constants of the probe bench. The PLAN values; the YAML must agree where it holds a plain number or a list of numbers."""
    out = {k: (list(v) if isinstance(v, list) else v) for k, v in PLAN_CONSTANTS.items()}
    p = Path(path or ROOT / "configs" / "plan_constants.yaml")
    pb = yaml.safe_load(p.read_text(encoding="utf-8")).get("probe_bench", {})
    for k, want in PLAN_CONSTANTS.items():
        if k not in pb:
            continue
        got = pb[k]
        if isinstance(want, list):
            if isinstance(got, list) and all(isinstance(v, (int, float)) for v in got):
                if len(got) != len(want) or not np.allclose(got, want, rtol=1e-2, atol=0):  # a list rounded to 3 digits is the same grid
                    raise ValueError(f"{p}: {k} is {got}, the PLAN says {want}")
        elif isinstance(got, (int, float)) and not isinstance(got, bool):
            if not np.isclose(got, want, rtol=1e-9, atol=0):
                raise ValueError(f"{p}: {k} is {got}, the PLAN says {want}")
    out["W_SUMMARIES"] = [str(s) for s in pb.get("W_SUMMARIES", [])]
    return out


# ---------------------------------------------------------------------------------------------- standardization (G6.4)


def fit_standardizer(x, unit, dev_units):
    """Mean and standard deviation (ddof 0) of the rows of x. Every row must belong to a dev unit (G6.4)."""
    x = np.asarray(x, dtype=np.float64)
    unit = np.asarray(unit)
    if x.ndim != 2 or unit.shape != (x.shape[0],):
        raise ValueError("x needs shape (n, d) and unit needs shape (n,)")
    extra = sorted(set(unit.tolist()) - {int(u) for u in dev_units})
    if extra:
        raise AssertionError(f"standardization rows come from units outside the dev set: {extra}")
    if x.shape[0] == 0:
        raise ValueError("no rows to standardize with")
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    return mean, np.where(std > 0, std, 1.0)


def standardize(x, mean, std):
    return (np.asarray(x, dtype=np.float64) - mean) / std


def r2_columns(y_true, y_pred):
    """R2 of each column: 1 - SSE / SST, SST around the mean of y_true. Raises if a column of y_true is constant."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.ndim == 1:
        y_true, y_pred = y_true[:, None], y_pred[:, None]
    sst = ((y_true - y_true.mean(axis=0)) ** 2).sum(axis=0)
    if np.any(sst <= 0):
        raise ValueError("a target is constant on the rows it is scored on, R2 is not defined")
    return 1.0 - ((y_true - y_pred) ** 2).sum(axis=0) / sst


# ---------------------------------------------------------------------------------------------- the probe


class _Factor:
    """SVD of the centered training rows of one fit, and the held-out rows expressed in its right singular vectors."""

    def __init__(self, z_train, z_test):
        self.mean = z_train.mean(axis=0)
        u, s, vt = np.linalg.svd(z_train - self.mean, full_matrices=False)
        self.u, self.s, self.v = u, s, vt.T
        self.a_test = (z_test - self.mean) @ self.v  # (n_test, r)

    def shrink(self, alpha):
        return self.s / (self.s**2 + alpha)


class Probe:
    """Ridge probe on a fixed representation.

    x: (n, d) representation of all cycles. unit: (n,) unit of each cycle. dev_units: the units that may be fitted on.
    Rows of the other units are EVAL rows: they are predicted, never fitted on. Dev rows and EVAL rows keep the order they have in x.
    """

    def __init__(self, x, unit, dev_units, alphas=None):
        x = np.asarray(x, dtype=np.float64)
        unit = np.asarray(unit)
        dev_units = sorted({int(u) for u in dev_units})
        if x.ndim != 2 or unit.shape != (x.shape[0],):
            raise ValueError("x needs shape (n, d) and unit needs shape (n,)")
        if not np.isfinite(x).all():
            raise ValueError("the representation has values that are not finite")
        self.alphas = np.asarray(constants()["RIDGE_ALPHAS"] if alphas is None else alphas, dtype=np.float64)
        self.dev_units = dev_units
        self.dev = np.isin(unit, dev_units)
        self.unit_dev, self.unit_eval = unit[self.dev], unit[~self.dev]
        if self.dev.sum() == 0 or (~self.dev).sum() == 0:
            raise ValueError("need dev rows and EVAL rows")
        # G6.4: the standardization is fitted on dev rows only.
        self.mean_, self.std_ = fit_standardizer(x[self.dev], unit[self.dev], dev_units)
        z = standardize(x, self.mean_, self.std_)
        self.z_dev, self.z_eval = z[self.dev], z[~self.dev]
        self.n_dev, self.n_eval = int(self.z_dev.shape[0]), int(self.z_eval.shape[0])
        self._folds = []
        for u in dev_units:
            te = self.unit_dev == u
            self._folds.append((te, _Factor(self.z_dev[~te], self.z_dev[te])))
        self._full = _Factor(self.z_dev, self.z_eval)

    # ------------------------------------------------------------------ fitting

    def louo_sse(self, y_dev):
        """(n_alpha, m) squared error summed over the held-out rows of the LOUO folds, for the m columns of y_dev."""
        y = self._check_y(y_dev)
        sse = np.zeros((len(self.alphas), y.shape[1]))
        for te, f in self._folds:
            y_tr = y[~te]
            mu = y_tr.mean(axis=0)
            b = f.u.T @ (y_tr - mu)
            for ia, alpha in enumerate(self.alphas):
                pred = f.a_test @ (f.shrink(alpha)[:, None] * b) + mu
                sse[ia] += ((y[te] - pred) ** 2).sum(axis=0)
        return sse

    def choose_alpha(self, y_dev):
        """Index of the alpha of each column: smallest LOUO squared error, the first on a tie."""
        return self.louo_sse(y_dev).argmin(axis=0)

    def fit_predict(self, y_dev):
        """Fit on all dev rows (alpha chosen by LOUO, for each column) and predict the EVAL rows. Returns (pred (n_eval, m), alpha_index (m,))."""
        y = self._check_y(y_dev)
        ia = self.choose_alpha(y)
        mu = y.mean(axis=0)
        f = self._full
        b = f.u.T @ (y - mu)
        pred = np.empty((self.n_eval, y.shape[1]))
        for k, alpha in enumerate(self.alphas):
            cols = np.flatnonzero(ia == k)
            if cols.size:
                pred[:, cols] = f.a_test @ (f.shrink(alpha)[:, None] * b[:, cols]) + mu[cols]
        return pred, ia

    def fit_coef(self, y_dev):
        """One target. Returns (coef (d,), intercept, alpha) in the standardized space: prediction = z @ coef + intercept."""
        y = self._check_y(y_dev)
        if y.shape[1] != 1:
            raise ValueError("fit_coef takes one target")
        ia = int(self.choose_alpha(y)[0])
        f = self._full
        mu = y.mean(axis=0)
        coef = f.v @ (f.shrink(self.alphas[ia]) * (f.u.T @ (y - mu)[:, 0]))
        intercept = float(mu[0] - f.mean @ coef)
        return coef, intercept, float(self.alphas[ia])

    def _check_y(self, y):
        y = np.asarray(y, dtype=np.float64)
        if y.ndim == 1:
            y = y[:, None]
        if y.ndim != 2 or y.shape[0] != self.n_dev:
            raise ValueError(f"y needs {self.n_dev} dev rows, it has shape {y.shape}")
        if not np.isfinite(y).all():
            raise ValueError("y has values that are not finite")
        return y

    # ------------------------------------------------------------------ scoring

    def r2_eval(self, y_dev, y_eval, mask=None):
        """R2 on the EVAL rows (or on the rows of `mask`) of the probe fitted on y_dev. One value per column."""
        pred, _ = self.fit_predict(y_dev)
        y_eval = np.asarray(y_eval, dtype=np.float64)
        if y_eval.ndim == 1:
            y_eval = y_eval[:, None]
        m = np.ones(self.n_eval, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        return r2_columns(y_eval[m], pred[m])
