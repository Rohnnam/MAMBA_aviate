"""Made-up folds of flights for the P8E tests (not a test file)."""
import numpy as np

from audit import p8_constants as pc
from audit import p8e_core as core

import p8c_rig as rig

C = dict(pc.constants())
C["N_PERM_AUDIT"] = 20       # a short null for the tests
C["MIN_CLASS_FLIGHTS"] = 10  # classes of 30 flights in the made-up folds
TH = {"Z_STAR": 2560.0, "REFF_STAR": 5, "LOUD_STAR": 0.001953125, "DELTA_STAR": 0.02, "TAU_STAR": 0.7}
SIG_OAT, SIG_DUR = 5.0, 12.0
D = 16

def make_folds(n_folds=4, n_before=60, n_after=60, classes=((1, 30), (2, 25), (3, 5)), no_profile=(), seed=0):
    """Folds of made-up flights. Before-flights have odd ids (rig.make_dtw splits by parity). Returns (folds, table)."""
    rng = np.random.default_rng(seed)
    per, all_ids = [], []
    for k in range(n_folds):
        base = 10000 * (k + 1)
        b = base + 1 + 2 * np.arange(n_before)
        a = base + 2 * np.arange(n_after)
        ids = np.concatenate([b, a])
        y = np.concatenate([np.ones(n_before, int), np.zeros(n_after, int)])
        yc = np.zeros(ids.size, int)
        cl = np.concatenate([np.full(cnt, c) for c, cnt in classes])[:n_before]
        yc[:n_before] = np.resize(cl, n_before)
        R = rng.normal(size=(ids.size, D))
        R[:, 0] += 1.2 * y
        prob = np.clip(0.5 + 0.25 * (2 * y - 1) + rng.normal(scale=0.2, size=ids.size), 0.01, 0.99)
        m = rng.uniform(0.5, 0.9, size=ids.size)
        per.append((k, ids, y, yc, prob, R, m))
        all_ids += ids.tolist()
    table = rig.make_table(sorted(all_ids), no_profile=no_profile)
    folds = []
    for k, ids, y, yc, prob, R, m in per:
        folds.append(core.make_fold(k, ids, y, yc, prob, R, m, np.full(ids.size, 0.01), table, rig.make_dtw(ids, table, seed=k)))
    return folds, table
