"""P8.6, P8.7. Integrated gradients on the binary logit and the monitoring share m (PLAN P8.6, P8.7, G8.4, DEC-59 (f), DEC-60).

    IG_c,t = (x_c,t - b_c,t) * sum_k  w_k * d logit / d x_c,t  at  b + alpha_k (x - b)

x is the normalized input (z-scored values, after the forward fill of prepare_input), the baseline b is 0 (the DEV mean flight, in
normalized space). The masks of the missing values are not interpolated: they stay as they are, at every step. Attribution is taken for the
three value groups (operational, monitoring, mixed). The nodes alpha_k and weights w_k (sum 1) are those of a quadrature rule on [0, 1]:

    midpoint         alpha_k = (k + 0.5) / N, w_k = 1 / N                     (DEC-59 (f); the default of the functions below)
    gauss_legendre   alpha_k = (z_k + 1) / 2, w_k = v_k / 2, z_k and v_k the Gauss-Legendre nodes and weights on [-1, 1]   (DEC-60; the rule P8 uses)

P8 uses gauss_legendre with IG_STEPS_FALLBACK = 64 nodes (audit.p8_constants.ig_settings()); the midpoint rule with 32 and 64 steps failed G8.4.

    m = sum of |IG| over time and over the monitoring and mixed channels / sum of |IG| over time and over all channels.

The core is NumPy: `integrated_gradients(fn, x, steps)` where `fn(x_dict) -> (logit, grad_dict)` for NumPy arrays of shape (T, C).
`torch_fn(logit_of)` builds such an `fn` from a function of torch tensors. torch is imported inside it only.

`integrated_gradients_batched(fn_batch, x, steps, chunk)` gives the same numbers with the interpolation points evaluated `chunk` at a time:
`fn_batch(points) -> (logits (K,), grads)` with points and grads of shape (K, T, C). `torch_fn_batch(logit_of_batch)` builds it; the K flights
of a batch do not interact in the model (eval mode), so the gradient of the sum of the K logits is the K single gradients. A batch that does
not fit on the GPU is split in halves (a smaller chunk gives the same numbers up to float rounding).
"""
from __future__ import annotations

import numpy as np

VALUE_GROUPS = ("operational", "monitoring", "mixed")
HEALTH_GROUPS = ("monitoring", "mixed")
IG_RULES = ("midpoint", "gauss_legendre")


def ig_nodes(rule, steps):
    """Nodes alpha (in (0, 1)) and weights (sum 1) of the quadrature rule with `steps` points."""
    steps = int(steps)
    if steps < 1:
        raise ValueError("steps must be at least 1")
    if rule == "midpoint":
        return (np.arange(steps, dtype=np.float64) + 0.5) / steps, np.full(steps, 1.0 / steps)
    if rule == "gauss_legendre":
        z, v = np.polynomial.legendre.leggauss(steps)
        return (z + 1.0) / 2.0, v / 2.0
    raise ValueError(f"rule must be one of {IG_RULES}, not {rule!r}")


def integrated_gradients(fn, x, steps, baseline=None, rule="midpoint"):
    """x: dict group -> array (T, C). fn(x_dict) -> (logit float, dict group -> gradient array of the same shape).

    Returns dict: attr (group -> (T, C) float64), logit_x, logit_base, sum_attr, delta (= logit_x - logit_base),
    rel_error (= |sum_attr - delta| / |delta|, nan if delta is 0).
    """
    alphas, weights = ig_nodes(rule, steps)
    x = {k: np.asarray(v, dtype=np.float64) for k, v in x.items()}
    base = {k: np.zeros_like(v) for k, v in x.items()} if baseline is None else {k: np.asarray(baseline[k], dtype=np.float64) for k in x}
    acc = {k: np.zeros_like(v) for k, v in x.items()}
    for a, w in zip(alphas, weights):
        point = {k: base[k] + a * (x[k] - base[k]) for k in x}
        _, g = fn(point)
        for k in x:
            acc[k] += w * np.asarray(g[k], dtype=np.float64)
    attr = {k: (x[k] - base[k]) * acc[k] for k in x}
    lx, _ = fn(x)
    lb, _ = fn(base)
    delta = float(lx) - float(lb)
    tot = float(sum(a.sum() for a in attr.values()))
    rel = abs(tot - delta) / abs(delta) if delta != 0 else float("nan")
    return {"attr": attr, "logit_x": float(lx), "logit_base": float(lb), "sum_attr": tot, "delta": delta, "rel_error": rel}


def completeness_ok(res, tol):
    """G8.4 for one flight: |sum of attributions - (logit(x) - logit(baseline))| <= tol * |logit(x) - logit(baseline)|."""
    return abs(res["sum_attr"] - res["delta"]) <= tol * abs(res["delta"])


def monitoring_share(attr, health_groups=HEALTH_GROUPS):
    """m of one flight. attr: dict group -> (T, C). nan if all attributions are 0."""
    tot = sum(float(np.abs(a).sum()) for a in attr.values())
    if not tot > 0:
        return float("nan")
    health = sum(float(np.abs(attr[g]).sum()) for g in health_groups if g in attr)
    return health / tot


def torch_fn(logit_of, device="cuda", dtype=None):
    """Build `fn` for integrated_gradients from logit_of(x_dict_of_tensors) -> scalar tensor (batch size 1 inside).

    The tensors given to logit_of have shape (T, C) and require grad. torch is imported here only.
    """
    import torch

    dt = dtype or torch.float32

    def fn(xd):
        ts = {k: torch.as_tensor(np.asarray(v), dtype=dt, device=device).requires_grad_(True) for k, v in xd.items()}
        out = logit_of(ts)
        grads = torch.autograd.grad(out, list(ts.values()), allow_unused=True)
        g = {k: (gr.detach().cpu().numpy() if gr is not None else np.zeros(tuple(v.shape))) for (k, v), gr in zip(ts.items(), grads)}
        return float(out.detach().cpu()), g

    return fn


def integrated_gradients_batched(fn_batch, x, steps, chunk=4, baseline=None, rule="midpoint"):
    """Same result as integrated_gradients (same dict), the `steps` interpolation points evaluated `chunk` at a time.

    fn_batch(points) -> (logits array (K,), dict group -> gradient array (K, T, C)); points: dict group -> array (K, T, C).
    """
    steps, chunk = int(steps), int(chunk)
    if chunk < 1:
        raise ValueError("chunk must be at least 1")
    alphas, weights = ig_nodes(rule, steps)
    x = {k: np.asarray(v, dtype=np.float64) for k, v in x.items()}
    base = {k: np.zeros_like(v) for k, v in x.items()} if baseline is None else {k: np.asarray(baseline[k], dtype=np.float64) for k in x}
    acc = {k: np.zeros_like(v) for k, v in x.items()}
    for lo in range(0, steps, chunk):
        a = alphas[lo : lo + chunk]
        w = weights[lo : lo + chunk]
        points = {k: base[k][None] + a[:, None, None] * (x[k] - base[k])[None] for k in x}
        _, g = fn_batch(points)
        for k in x:
            acc[k] += (w[:, None, None] * np.asarray(g[k], dtype=np.float64)).sum(axis=0)
    attr = {k: (x[k] - base[k]) * acc[k] for k in x}
    ends = {k: np.stack([x[k], base[k]], axis=0) for k in x}
    logits, _ = fn_batch(ends)
    lx, lb = float(np.asarray(logits)[0]), float(np.asarray(logits)[1])
    delta = lx - lb
    tot = float(sum(a_.sum() for a_ in attr.values()))
    rel = abs(tot - delta) / abs(delta) if delta != 0 else float("nan")
    return {"attr": attr, "logit_x": lx, "logit_base": lb, "sum_attr": tot, "delta": delta, "rel_error": rel}


def torch_fn_batch(logit_of_batch, device="cuda", dtype=None):
    """Build `fn_batch` for integrated_gradients_batched from logit_of_batch(dict of tensors (K, T, C) requiring grad) -> tensor (K,).

    The end points (x and the baseline) are evaluated with the same function but without gradients being used. If the GPU runs out of memory
    for K > 1 the batch is split in two halves and the results are joined.
    """
    import torch

    dt = dtype or torch.float32

    def fn(points):
        k = int(next(iter(points.values())).shape[0])
        ts = out = grads = None
        try:
            ts = {n: torch.as_tensor(np.asarray(v), dtype=dt, device=device).requires_grad_(True) for n, v in points.items()}
            out = logit_of_batch(ts)
            grads = torch.autograd.grad(out.sum(), list(ts.values()), allow_unused=True)
            g = {n: (gr.detach().cpu().numpy() if gr is not None else np.zeros(tuple(v.shape))) for (n, v), gr in zip(ts.items(), grads)}
            return out.detach().cpu().numpy().astype(np.float64), g
        except torch.cuda.OutOfMemoryError:
            if k < 2:
                raise
        # outside the except block, so that the memory of the failed attempt can be freed before the halves run
        ts = out = grads = None
        torch.cuda.empty_cache()
        h = k // 2
        l1, g1 = fn({n: v[:h] for n, v in points.items()})
        l2, g2 = fn({n: v[h:] for n, v in points.items()})
        return np.concatenate([l1, l2]), {n: np.concatenate([g1[n], g2[n]], axis=0) for n in g1}

    return fn
