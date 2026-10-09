"""P1.14. Residualizer for the N-CMAPSS health parameters. PLAN P1.14, D11. CONTEXT 8.1.

    theta_tilde = theta - fit

`fit` is the ordinary least squares fit of theta on these columns:

    1                                         intercept
    natural cubic spline of c                 SPLINE_KNOTS knots, no constant (SPLINE_KNOTS - 1 columns)
    Fc one-hot                                first level dropped
    W_SUMMARIES                               z-scored with the fit rows

One row = one cycle of one unit. c = elapsed cycle count. Fc = flight class.

Rules from the PLAN:
- Fit on dev units only (R15, G6.4). `fit` needs the set of allowed units and stops if a fit row
  belongs to another unit. EVAL cycles get theta_tilde from the dev fit through `residual`.
- Knots sit at the quantiles of c over the fit rows (0, 25, 50, 75, 100 % for 5 knots).
  The natural spline is linear outside the outer knots, so EVAL cycles outside the dev range of c
  get a linear extrapolation.
- Use only NumPy (R10).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

_PROBE_BENCH = yaml.safe_load((ROOT / "configs" / "plan_constants.yaml").read_text())["probe_bench"]
SPLINE_KNOTS = int(_PROBE_BENCH["SPLINE_KNOTS"])
W_SUMMARIES = list(_PROBE_BENCH["W_SUMMARIES"])


def natural_spline_basis(x, knots) -> np.ndarray:
    """Natural cubic spline basis without the constant column. Shape (n, K - 1) for K knots.

    Hastie, Tibshirani, Friedman, "The Elements of Statistical Learning", eq. 5.4 and 5.5:
        N_1 = 1,  N_2 = x,  N_{k+2} = d_k - d_{K-1},   d_k = ((x - xi_k)+^3 - (x - xi_K)+^3) / (xi_K - xi_k).
    The columns are scaled so that the outer knots are 0 and 1. The scaling does not change the span.
    """
    x = np.asarray(x, dtype=float)
    xi = np.asarray(knots, dtype=float)
    k_n = len(xi)
    if k_n < 3 or np.any(np.diff(xi) <= 0):
        raise ValueError("knots must be at least 3 and strictly increasing")
    u = (x - xi[0]) / (xi[-1] - xi[0])
    k = (xi - xi[0]) / (xi[-1] - xi[0])

    def d(j):  # j = 0 .. K-2
        return (np.maximum(u - k[j], 0.0) ** 3 - np.maximum(u - k[-1], 0.0) ** 3) / (k[-1] - k[j])

    return np.column_stack([u] + [d(j) - d(k_n - 2) for j in range(k_n - 2)])


class Residualizer:
    """Fit on dev-unit cycles. Return theta_tilde for any cycles (dev or EVAL)."""

    def __init__(self, n_knots: int = SPLINE_KNOTS):
        self.n_knots = int(n_knots)
        self.fitted = False

    # ------------------------------------------------------------------ fit

    def fit(self, theta, c, fc, w, units, allowed_units):
        theta, c, fc, w, units = self._check(theta, c, fc, w, units)
        extra = sorted(set(units.tolist()) - set(np.asarray(list(allowed_units)).tolist()))
        if extra:
            raise AssertionError(f"fit rows come from units outside the allowed (dev) set: {extra}")

        knots = np.quantile(c, np.linspace(0.0, 1.0, self.n_knots))
        if np.any(np.diff(knots) <= 0):
            raise ValueError(f"c has too few distinct values for {self.n_knots} knots: knots = {knots}")
        self.knots_ = knots
        self.fc_levels_ = np.unique(fc)
        self.w_mean_ = w.mean(axis=0)
        w_std = w.std(axis=0)
        self.w_std_ = np.where(w_std > 0, w_std, 1.0)

        design = self._design(c, fc, w)
        if design.shape[0] <= design.shape[1]:
            raise ValueError(f"{design.shape[0]} fit rows for {design.shape[1]} columns")
        self.coef_, *_ = np.linalg.lstsq(design, theta, rcond=None)
        self.fit_units_ = sorted(set(units.tolist()))
        self.n_fit_ = design.shape[0]
        self.n_columns_ = design.shape[1]
        self.fitted = True
        return self

    # ------------------------------------------------------------------ use

    def predict(self, c, fc, w) -> np.ndarray:
        """The fit for given cycles. Shape (n, J)."""
        self._need_fit()
        c, fc, w = self._check_inputs(c, fc, w)
        return self._design(c, fc, w) @ self.coef_

    def residual(self, theta, c, fc, w) -> np.ndarray:
        """theta_tilde = theta - fit. Same shape as theta."""
        self._need_fit()
        theta2, c, fc, w = np.asarray(theta, dtype=float), *self._check_inputs(c, fc, w)
        two_d = theta2.reshape(len(theta2), -1)
        if not np.isfinite(two_d).all() or len(two_d) != len(c):
            raise ValueError("theta must be finite and have one row per cycle")
        if two_d.shape[1] != self.coef_.shape[1]:
            raise ValueError(f"theta has {two_d.shape[1]} components. The fit has {self.coef_.shape[1]}")
        out = two_d - self._design(c, fc, w) @ self.coef_
        return out.reshape(theta2.shape)

    # ------------------------------------------------------------------ helpers

    def _need_fit(self):
        if not self.fitted:
            raise RuntimeError("call fit first")

    def _design(self, c, fc, w) -> np.ndarray:
        unseen = sorted(set(np.unique(fc).tolist()) - set(self.fc_levels_.tolist()))
        if unseen:
            raise ValueError(f"Fc levels {unseen} were not in the fit rows")
        onehot = (fc[:, None] == self.fc_levels_[None, 1:]).astype(float)
        wz = (w - self.w_mean_) / self.w_std_
        return np.column_stack([np.ones(len(c)), natural_spline_basis(c, self.knots_), onehot, wz])

    @staticmethod
    def _check_inputs(c, fc, w):
        c, fc, w = np.asarray(c, dtype=float), np.asarray(fc), np.asarray(w, dtype=float)
        if c.ndim != 1 or fc.ndim != 1 or w.ndim != 2 or not (len(c) == len(fc) == len(w)):
            raise ValueError("c and fc need shape (n,). w needs shape (n, len(W_SUMMARIES))")
        if w.shape[1] != len(W_SUMMARIES):
            raise ValueError(f"w has {w.shape[1]} columns. W_SUMMARIES has {len(W_SUMMARIES)}: {W_SUMMARIES}")
        if not (np.isfinite(c).all() and np.isfinite(w).all()):
            raise ValueError("c and w must be finite")
        return c, fc, w

    def _check(self, theta, c, fc, w, units):
        theta = np.asarray(theta, dtype=float)
        theta = theta.reshape(len(theta), -1)
        c, fc, w = self._check_inputs(c, fc, w)
        units = np.asarray(units)
        if not (len(theta) == len(c) == len(units)):
            raise ValueError("theta, c, fc, w, and units need one row per cycle")
        if not np.isfinite(theta).all():
            raise ValueError("theta must be finite")
        return theta, c, fc, w, units


def variance_ratio(theta, theta_tilde) -> np.ndarray:
    """Var(theta_tilde) / Var(theta) for each component (Table P1-B, step 2). NaN where Var(theta) = 0."""
    theta = np.asarray(theta, dtype=float).reshape(len(theta), -1)
    tilde = np.asarray(theta_tilde, dtype=float).reshape(len(theta_tilde), -1)
    v, vt = theta.var(axis=0), tilde.var(axis=0)
    out = np.full(v.shape, np.nan)
    np.divide(vt, v, out=out, where=v > 0)
    return out
