"""P7.1, P7.4, P7.5 (parts), P7.7, P7.8, G7.1, G7.2. Collateral erasure on N-CMAPSS. PLAN P7, DEC-55.

What is here (the training loop is train/train_p7.py; the regime dataset is models/p7_models.py):

    GRL           grad_reverse(x, lam): the identity in the forward pass, the gradient times -lam in the backward pass (Ganin and Lempitsky).
    Adversary     2-layer MLP on R: Linear(d, d) -> ReLU -> Linear(d, 6), float32. It predicts the 6 z-scored W summaries (MSE). Fc is NOT a target (DEC-55 a).
    WTargets      the z-scored W summaries of a batch, found by (unit, cycle). Mean and standard deviation from the TRAIN cycles.
    LEACE         fit_leace / apply_leace: the EleutherAI `concept-erasure` LeaceEraser (package defaults, float64) fit on dev R and Z = the 6 z-scored W summaries.
    RegimeNormalizer   k-means (NumPy) on the dev steps of W, X_s z-normalized per cluster with the dev statistics of the cluster.
    metrics       headline means, CR, CE (with the undefined rule of DEC-55 b), the difference in R2.
    checks        check_g71 (GRL gradient = -lambda x the gradient without the layer), check_g72 (ridge probe for Z on LEACE-erased dev R, R2 <= 0.01).

Rules kept here: R15 (no EVAL row is read by G7.2, by the LEACE fit, by the regime fit, by the adversary targets); R10 for the parts that are not about the GRL layer or the LEACE
package (NumPy). torch is needed for the GRL layer, the adversary and the LEACE package. `concept_erasure` is imported inside fit_leace, so that this module imports without it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from audit import targets
from audit.probes import constants as probe_constants
from audit.probes import fit_standardizer
from audit.residualize import W_SUMMARIES
from data import ncmapss as nc
from data.stats import STD_FLOOR

ROOT = Path(__file__).resolve().parents[1]

# The PLAN values (Section 4.5). configs/plan_constants.yaml is checked against them.
PLAN_P7 = {"GRL_LAMBDAS": [0.01, 0.1, 0.3, 1.0, 3.0], "F4_LAMBDA": 10.0, "REGIME_KMEANS": 6}
G72_MAX_R2 = 0.01  # G7.2
N_W_SUMMARIES = len(W_SUMMARIES)  # 6


def _find_key(obj, key):
    hits = []

    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == key:
                    hits.append(v)
                walk(v)

    walk(obj)
    if len(hits) != 1:
        raise ValueError(f"configs/plan_constants.yaml: the key {key} is found {len(hits)} times, expected once")
    return hits[0]


def constants(path=None) -> dict:
    """The constants of P7 (GRL_LAMBDAS, F4_LAMBDA, REGIME_KMEANS) and of the probe bench (P_SIG, N_PERM, RIDGE_ALPHAS, W_SUMMARIES). Stops if the YAML differs from the PLAN."""
    p = Path(path or ROOT / "configs" / "plan_constants.yaml")
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    out = dict(probe_constants(p))
    for key, want in PLAN_P7.items():
        got = _find_key(data, key)
        if isinstance(want, list):
            ok = isinstance(got, list) and len(got) == len(want) and np.allclose([float(v) for v in got], want, rtol=1e-9, atol=0)
        else:
            ok = isinstance(got, (int, float)) and not isinstance(got, bool) and np.isclose(float(got), want, rtol=1e-9, atol=0)
        if not ok:
            raise ValueError(f"{p}: {key} is {got}, the PLAN says {want}")
        out[key] = [float(v) for v in want] if isinstance(want, list) else (int(want) if key == "REGIME_KMEANS" else float(want))
    return out


def lam_text(lam) -> str:
    """0.01 -> '0.01', 3.0 -> '3' (used in run ids)."""
    return f"{float(lam):g}"


# ---------------------------------------------------------------------------------------------- gradient reversal (P7.1, G7.1)


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = float(lam)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


def grad_reverse(x, lam):
    """x in the forward pass; -lam * the gradient in the backward pass."""
    lam = float(lam)
    if not np.isfinite(lam) or lam < 0:
        raise ValueError(f"lam must be a finite number >= 0, got {lam}")
    return _GradReverse.apply(x, lam)


class Adversary(nn.Module):
    """2-layer MLP on R (PLAN P7.1): Linear(d_in, hidden) -> ReLU -> Linear(hidden, n_out). hidden = d_in (my choice, DEC-55 c).
    forward(r, lam): R goes through the gradient reversal layer with scale lam first. float32 (float64 if r is float64), never in autocast."""

    def __init__(self, d_in=64, n_out=N_W_SUMMARIES, hidden=None):
        super().__init__()
        self.d_in, self.n_out = int(d_in), int(n_out)
        self.hidden = int(hidden or d_in)
        self.net = nn.Sequential(nn.Linear(self.d_in, self.hidden), nn.ReLU(), nn.Linear(self.hidden, self.n_out))

    def forward(self, r, lam):
        r = r.to(torch.promote_types(r.dtype, torch.float32))
        with torch.autocast(device_type=r.device.type, enabled=False):
            return self.net(grad_reverse(r, lam))

    @property
    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def adversary_loss(pred, target):
    """Mean over the batch and the outputs of the squared error, on z-scored targets."""
    return ((pred.float() - target.float()) ** 2).mean()


# ---------------------------------------------------------------------------------------------- W-summary targets of the adversary (R15: TRAIN rows only)


def load_wsummaries(store, path=None, manifest=None) -> dict:
    """The W-summary file of P6C, checked: same unit, cycle and Fc as the model file, the names of W_SUMMARIES, finite, and (with a manifest) the SHA-256 of the list."""
    splits_subset = str(store.splits["subset"]).lower()
    p = Path(path or Path(store.cache_dir) / targets.WSUM_NAME.format(subset=splits_subset))
    if not p.is_file():
        raise targets.InputMismatch(f"{p} is missing. Run scripts/build_p6_wsummaries.py.")
    digest = targets.sha256_file(p)
    if manifest is not None:
        want = targets.read_manifest(manifest).get(p.name)
        if want is None:
            raise targets.InputMismatch(f"{p.name} is not in {manifest}")
        if digest != want:
            raise targets.InputMismatch(f"{p} differs from {manifest}")
    with np.load(p, allow_pickle=False) as z:
        missing = [k for k in ("unit", "cycle", "fc", "wsum", "names") if k not in z.files]
        if missing:
            raise targets.InputMismatch(f"{p}: missing arrays {missing}")
        ws = {k: z[k] for k in ("unit", "cycle", "fc", "wsum", "names")}
    for k in ("unit", "cycle", "fc"):
        if not np.array_equal(ws[k], store.arrays[k]):
            raise targets.InputMismatch(f"the W-summary file and the model file differ in '{k}'")
    names = [str(s) for s in ws["names"]]
    if names != list(W_SUMMARIES):
        raise targets.InputMismatch(f"the W-summary file has the summaries {names}, W_SUMMARIES is {list(W_SUMMARIES)}")
    wsum = np.asarray(ws["wsum"], dtype=np.float64)
    if wsum.shape != (store.n_segments, N_W_SUMMARIES) or not np.isfinite(wsum).all():
        raise targets.InputMismatch(f"the W-summary file has the shape {wsum.shape} or values that are not finite")
    return {"wsum": wsum, "names": names, "sha256": digest, "file": p.name}


class WTargets:
    """z-scored W summaries of segments, found by (unit, cycle). Mean and standard deviation (divisor n) over the rows of `fit_index` (the TRAIN cycles, DEC-55 c)."""

    def __init__(self, store, wsum, fit_index):
        unit = np.asarray(store.arrays["unit"], dtype=np.int64)
        cycle = np.asarray(store.arrays["cycle"], dtype=np.int64)
        keys = unit * nc.MAX_CYCLE + cycle
        if np.unique(keys).size != keys.size:
            raise ValueError("a (unit, cycle) pair is twice in the model file")
        self._order = np.argsort(keys)
        self.keys = keys[self._order]  # sorted, so that rows() works in any order of the file
        wsum = np.asarray(wsum, dtype=np.float64)
        fit_index = np.asarray(fit_index)
        if wsum.shape != (keys.size, N_W_SUMMARIES) or fit_index.size == 0:
            raise ValueError("wsum needs one row of 6 summaries per segment and fit_index needs rows")
        self.mean = wsum[fit_index].mean(axis=0)
        std = wsum[fit_index].std(axis=0)
        if np.any(std <= 0):
            raise ValueError(f"a W summary is constant over the fit rows (std {std.tolist()}): it cannot be z-scored")
        self.std = std
        self.z = ((wsum - self.mean) / self.std).astype(np.float32)
        self.fit_units = sorted({int(u) for u in unit[fit_index]})

    def rows(self, unit, cycle) -> np.ndarray:
        """(B, 6) float32, the z-scored summaries of the segments (unit, cycle)."""
        key = np.asarray(unit, dtype=np.int64) * nc.MAX_CYCLE + np.asarray(cycle, dtype=np.int64)
        pos = np.minimum(np.searchsorted(self.keys, key), self.keys.size - 1)
        if not np.array_equal(self.keys[pos], key):
            raise KeyError("a segment of the batch is not in the W-summary file")
        return self.z[self._order[pos]]


def z_concept(wsum, unit, dev_units):
    """Z of LEACE (DEC-55 a): the 6 W summaries z-scored with the mean and the standard deviation of the dev rows. wsum, unit: the DEV rows only (asserted)."""
    mean, std = fit_standardizer(wsum, unit, dev_units)
    return (np.asarray(wsum, dtype=np.float64) - mean) / std


# ---------------------------------------------------------------------------------------------- LEACE (P7.4)


def fit_leace(x_dev, z_dev):
    """EleutherAI LeaceEraser with the package defaults (method leace, affine, shrinkage, svd_tol 0.01), float64. x_dev (n, d), z_dev (n, 6): dev rows only."""
    from concept_erasure import LeaceEraser  # the package is needed here only

    x = torch.from_numpy(np.ascontiguousarray(x_dev, dtype=np.float64))
    z = torch.from_numpy(np.ascontiguousarray(z_dev, dtype=np.float64))
    if x.ndim != 2 or z.ndim != 2 or x.shape[0] != z.shape[0]:
        raise ValueError("x_dev needs shape (n, d), z_dev needs shape (n, k), same n")
    return LeaceEraser.fit(x, z)


def apply_leace(eraser, x):
    """The erased copy of x (n, d), float64 numpy."""
    with torch.no_grad():
        return eraser(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float64))).numpy()


# ---------------------------------------------------------------------------------------------- ridge probe on dev rows (G7.2)


def _ridge_fit(zs, y, alpha):
    xm, ym = zs.mean(axis=0), y.mean(axis=0)
    xc = zs - xm
    b = np.linalg.solve(xc.T @ xc + alpha * np.eye(zs.shape[1]), xc.T @ (y - ym))
    return b, xm, ym


def ridge_dev(x, y, unit, dev_units, alphas=None):
    """The ridge probe of the P6 kind on DEV rows only (all rows must be dev rows). The representation is standardized with the dev mean and standard deviation;
    alpha comes from RIDGE_ALPHAS by the leave-one-unit-out squared error (the first on a tie), per column of y. Returns, per column:
    in-sample R2 of the fit on all rows (SST around the mean), and the R2 of the leave-one-unit-out predictions pooled over the folds."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    y = y[:, None] if y.ndim == 1 else y
    unit = np.asarray(unit)
    dev_units = sorted({int(u) for u in dev_units})
    if x.ndim != 2 or y.shape[0] != x.shape[0] or unit.shape != (x.shape[0],):
        raise ValueError("x (n, d), y (n, m) and unit (n,) need the same n")
    mean, std = fit_standardizer(x, unit, dev_units)  # asserts that every row is a dev row (G6.4 style)
    zs = (x - mean) / std
    alphas = np.asarray(probe_constants()["RIDGE_ALPHAS"] if alphas is None else alphas, dtype=np.float64)
    sst = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    if np.any(sst <= 0):
        raise ValueError("a column of y is constant over the dev rows")
    folds = [unit == u for u in dev_units]
    sse = np.zeros((alphas.size, y.shape[1]))
    for ia, a in enumerate(alphas):
        for te in folds:
            b, xm, ym = _ridge_fit(zs[~te], y[~te], a)
            sse[ia] += ((y[te] - ((zs[te] - xm) @ b + ym)) ** 2).sum(axis=0)
    best = sse.argmin(axis=0)
    in_sample = np.empty(y.shape[1])
    for j in range(y.shape[1]):
        b, xm, ym = _ridge_fit(zs, y[:, [j]], alphas[best[j]])
        in_sample[j] = 1.0 - ((y[:, [j]] - ((zs - xm) @ b + ym)) ** 2).sum() / sst[j]
    return {
        "alpha": [float(alphas[i]) for i in best], "r2_in_sample": in_sample.tolist(),
        "r2_louo": (1.0 - sse[best, np.arange(y.shape[1])] / sst).tolist(),
    }


def check_g72(r_dev, z_dev, unit_dev, dev_units, threshold=G72_MAX_R2) -> dict:
    """G7.2: a ridge probe for Z (6 columns) on the LEACE-erased dev R has R2 <= threshold. The score is the in-sample R2 of the probe on the dev rows (DEC-55 f); the
    maximum over the 6 columns must be <= threshold. Only dev rows go in (EVAL rows are not read). Also recorded: the same before the erasure, and the leave-one-unit-out R2."""
    eraser = fit_leace(r_dev, z_dev)
    erased = apply_leace(eraser, r_dev)
    before = ridge_dev(r_dev, z_dev, unit_dev, dev_units)
    after = ridge_dev(erased, z_dev, unit_dev, dev_units)
    worst = float(max(after["r2_in_sample"]))
    return {
        "pass": bool(worst <= threshold), "threshold": float(threshold), "max_in_sample_r2_after": worst,
        "n_dev": int(np.asarray(r_dev).shape[0]), "d": int(np.asarray(r_dev).shape[1]), "z_names": list(W_SUMMARIES),
        "before": before, "after": after,
        "mean_abs_change_of_r": float(np.mean(np.abs(erased - np.asarray(r_dev, dtype=np.float64)))),
    }


# ---------------------------------------------------------------------------------------------- G7.1


def check_g71(lams=None, seed=0, d_in=64, batch=8, rtol=1e-9) -> dict:
    """G7.1: for each lambda, the gradient of a loss with respect to the input of the layer is -lambda times the gradient without the layer. Same adversary, same input, float64.
    Also checked: the forward value is the same, and the gradients of the adversary parameters are the same with and without the layer."""
    c = constants() if lams is None else None
    lams = [0.0] + (c["GRL_LAMBDAS"] + [c["F4_LAMBDA"]] if lams is None else [float(v) for v in lams])
    g = torch.Generator().manual_seed(int(seed))
    adv = Adversary(d_in).double()
    for p in adv.parameters():
        p.data = torch.randn(p.shape, generator=g, dtype=torch.float64) * 0.3
    x0 = torch.randn(batch, d_in, generator=g, dtype=torch.float64)
    y = torch.randn(batch, adv.n_out, generator=g, dtype=torch.float64)
    rows = []
    for lam in lams:
        x_a = x0.clone().requires_grad_(True)
        adv.zero_grad()
        out_a = adv.net(x_a)
        adversary_loss(out_a, y).backward()
        g_plain, pg_plain = x_a.grad.clone(), [p.grad.clone() for p in adv.parameters()]

        x_b = x0.clone().requires_grad_(True)
        adv.zero_grad()
        out_b = adv(x_b, lam)
        adversary_loss(out_b, y).backward()
        g_grl, pg_grl = x_b.grad.clone(), [p.grad.clone() for p in adv.parameters()]

        scale = float(g_plain.abs().max())
        err_input = float((g_grl - (-lam) * g_plain).abs().max()) / scale
        err_forward = float((out_a.detach() - out_b.detach()).abs().max())
        err_params = max(float((a - b).abs().max()) for a, b in zip(pg_plain, pg_grl))
        rows.append({"lambda": lam, "grad_scale": scale, "rel_err_input_grad": err_input, "abs_err_forward": err_forward, "abs_err_param_grad": err_params})
    ok = all(r["rel_err_input_grad"] <= rtol and r["abs_err_forward"] == 0.0 and r["abs_err_param_grad"] == 0.0 for r in rows)
    return {"pass": bool(ok), "rtol": rtol, "rows": rows, "seed": int(seed)}


# ---------------------------------------------------------------------------------------------- CR, CE (P7.7, P7.8, DEC-55 b)


def headline_mean(r2_values) -> float:
    """The headline of a set of R2: the mean over the components (3 theta_tilde, 6 W summaries), as DEC-50 (e)."""
    v = np.asarray(r2_values, dtype=np.float64)
    if v.size == 0 or not np.isfinite(v).all():
        raise ValueError("headline_mean needs finite R2 values")
    return float(v.mean())


def context_removal(w_before, w_after) -> dict:
    """CR = 1 - R2_W(after) / R2_W(before). Undefined when R2_W(before) <= 0 (the ratio has no meaning). R2 has no lower bound, so CR can be above 1."""
    if not (np.isfinite(w_before) and np.isfinite(w_after)):
        raise ValueError("R2 values must be finite")
    if w_before <= 0:
        return {"value": None, "status": "undefined", "reason": f"R2_W(before) = {w_before:.4g} <= 0"}
    return {"value": float(1.0 - w_after / w_before), "status": "defined", "reason": ""}


def collateral_erasure(theta_before, theta_after, p_before, p_sig=None) -> dict:
    """CE = 1 - R2_theta_tilde(after) / R2_theta_tilde(before), against F*-N seed 0 (DEC-55 b, the user's decision of 2026-11-09 extending PLAN P7.8):
    undefined when the p-value of R2_theta_tilde(before) is >= P_SIG (the PLAN rule) or when R2_theta_tilde(before) <= 0 (the ratio flips its sign)."""
    p_sig = probe_constants()["P_SIG"] if p_sig is None else p_sig
    if not (np.isfinite(theta_before) and np.isfinite(theta_after) and np.isfinite(p_before)):
        raise ValueError("R2 and p values must be finite")
    reasons = []
    if p_before >= p_sig:
        reasons.append(f"p of R2_theta_tilde(before) = {p_before:.4g} >= P_SIG {p_sig:g}")
    if theta_before <= 0:
        reasons.append(f"R2_theta_tilde(before) = {theta_before:.4g} <= 0")
    if reasons:
        return {"value": None, "status": "undefined", "reason": "; ".join(reasons)}
    return {"value": float(1.0 - theta_after / theta_before), "status": "defined", "reason": ""}


def delta_r2(after, before) -> float:
    """after - before. Defined whatever the sign of `before` (RECORD column of ER1, DEC-55 b)."""
    return float(after - before)


# ---------------------------------------------------------------------------------------------- regime normalization (P7.5)


class RegimeFitError(ValueError):
    """The k-means fit gave a cluster that cannot be used. P7 stops (nothing is tuned after the fact)."""


def _sq_dist(x, centers):
    return (x * x).sum(axis=1)[:, None] - 2.0 * (x @ centers.T) + (centers * centers).sum(axis=1)[None, :]


def kmeans(x, k, seed=0, n_init=5, n_iter=100, tol=1e-9):
    """k-means in NumPy: k-means++ start, Lloyd steps, n_init starts (seed, seed + 1, ...), the lowest inertia wins. Returns (centers (k, d), labels (n,), inertia)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < k:
        raise ValueError("x needs shape (n, d) with n >= k")
    best = None
    for s in range(int(n_init)):
        rng = np.random.default_rng(int(seed) + s)
        centers = [x[rng.integers(x.shape[0])]]
        d2 = np.maximum(_sq_dist(x, np.array(centers))[:, 0], 0.0)
        for _ in range(1, k):
            tot = d2.sum()
            idx = rng.integers(x.shape[0]) if tot <= 0 else rng.choice(x.shape[0], p=d2 / tot)
            centers.append(x[idx])
            d2 = np.minimum(d2, np.maximum(_sq_dist(x, x[idx][None, :])[:, 0], 0.0))
        centers = np.array(centers)
        for _ in range(int(n_iter)):
            dist = _sq_dist(x, centers)
            lab = dist.argmin(axis=1)
            new = centers.copy()
            for j in range(k):
                m = lab == j
                if m.any():
                    new[j] = x[m].mean(axis=0)
                else:  # an empty cluster restarts at the point that is farthest from its center
                    new[j] = x[np.argmax(dist[np.arange(x.shape[0]), lab])]
            shift = float(np.abs(new - centers).max())
            centers = new
            if shift < tol:
                break
        dist = _sq_dist(x, centers)
        lab = dist.argmin(axis=1)
        inertia = float(np.maximum(dist[np.arange(x.shape[0]), lab], 0.0).sum())
        if best is None or inertia < best[2]:
            best = (centers, lab, inertia)
    return best


class RegimeNormalizer:
    """Per-regime z-normalization of X_s (PLAN P7.5, DEC-55 e). Regime = the nearest k-means center in the space of the z-scored W (the W the model sees).
    X_s of a step is normalized with the mean and standard deviation of the dev steps of its regime. Fit on dev steps only (R15)."""

    def __init__(self, centers, means, stds, counts, inertia=None):
        self.centers = np.asarray(centers, dtype=np.float64)
        self.means = np.asarray(means, dtype=np.float64)
        self.stds = np.asarray(stds, dtype=np.float64)
        self.counts = np.asarray(counts, dtype=np.int64)
        self.inertia = None if inertia is None else float(inertia)
        self.k = int(self.centers.shape[0])

    @classmethod
    def fit(cls, w_steps, xs_steps, k, seed=0, min_steps=100, min_std_ratio=1e-3):
        w = np.asarray(w_steps, dtype=np.float64)
        xs = np.asarray(xs_steps, dtype=np.float64)
        if w.ndim != 2 or xs.ndim != 2 or w.shape[0] != xs.shape[0]:
            raise ValueError("w_steps (n, 4) and xs_steps (n, 14) need the same n")
        centers, lab, inertia = kmeans(w, k, seed=seed)
        global_std = xs.std(axis=0)
        means, stds, counts = np.zeros((k, xs.shape[1])), np.zeros((k, xs.shape[1])), np.zeros(k, dtype=np.int64)
        for j in range(k):
            m = lab == j
            counts[j] = int(m.sum())
            if counts[j] < min_steps:
                raise RegimeFitError(f"regime {j} has {counts[j]} dev steps (minimum {min_steps}). The regime sizes are {np.bincount(lab, minlength=k).tolist()}")
            means[j], stds[j] = xs[m].mean(axis=0), xs[m].std(axis=0)
            bad = np.flatnonzero(stds[j] < min_std_ratio * np.maximum(global_std, STD_FLOOR))
            if bad.size:
                raise RegimeFitError(f"regime {j}: X_s channels {bad.tolist()} have a standard deviation below {min_std_ratio:g} of the global one")
        return cls(centers, means, np.maximum(stds, STD_FLOOR), counts, inertia)

    def assign(self, w_z) -> np.ndarray:
        return _sq_dist(np.asarray(w_z, dtype=np.float64), self.centers).argmin(axis=1)

    def transform(self, w_z, xs) -> np.ndarray:
        """(T, 14) float32: X_s of each step minus the mean of its regime, divided by the standard deviation of its regime."""
        lab = self.assign(w_z)
        return ((np.asarray(xs, dtype=np.float64) - self.means[lab]) / self.stds[lab]).astype(np.float32)

    def save(self, path):
        path = Path(path)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as f:
            np.savez(f, centers=self.centers, means=self.means, stds=self.stds, counts=self.counts, inertia=np.array(np.nan if self.inertia is None else self.inertia))
        tmp.replace(path)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            inertia = float(z["inertia"])
            return cls(z["centers"], z["means"], z["stds"], z["counts"], None if np.isnan(inertia) else inertia)
