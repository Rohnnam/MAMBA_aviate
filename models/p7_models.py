"""P7.2, P7.3, P7.5 (DEC-55). The seven P7 variants, the regime-normalized dataset, and the builder of the model. A new file: P5 and P6 are locked.

All seven variants are the F*-N model (models/ncmapss_models.py: two stacks, Mamba-1, d_model 64, 2 context blocks, 4 health blocks, 207,105 parameters), seed 0,
trained as the F*-N runs of DEC-47 (lr 1e-3, batch 16, bf16, AdamW, 5 % warmup, cosine, clip 1.0, 30 epochs at most, patience 5, early stop on the VAL RMSE of the RUL head).

    GRL_l<lam>_ds02_s0   F*-N with a gradient-reversal adversary on R, lam in GRL_LAMBDAS (5 runs)               train/train_p7.py --variant grl
    F4_ds02_s0           F*-N with the adversary, lam = F4_LAMBDA (1 run)                                          train/train_p7.py --variant f4
    REGN_ds02_s0         F*-N with X_s normalized per operating regime (k-means on the dev steps of W) (1 run)     train/train_p7.py --variant regime

LEACE is not a run: it is applied after the fact to R of FstarN_ds02_s0 (audit/erasure.py).

Regime variant input: x = [W (4 channels, z-scored with the TRAIN statistics, as in F*-N), X_s normalized per regime (14 channels)]. The context stack gets W, the health stack
gets the regime-normalized X_s. The regimes are found on the dev steps (TRAIN and VAL units) and never see EVAL (R15). The batches have the layout of F*-N, so
train.train_ncmapss.fit_rul and models.ncmapss_models.ncmapss_inputs work as they are.
"""
from __future__ import annotations

import numpy as np

from audit import erasure
from data import ncmapss as nc
from data.datasets import NcmapssDataset
from models.ncmapss_models import N_W, N_XS, build_rul_model

VARIANTS = ("grl", "f4", "regime")
LABEL = {"grl": "F*-N + GRL", "f4": "F4 (F*-N + GRL, large lambda)", "regime": "F*-N + regime normalization"}
EXPECTED_PARAMS = 207_105  # the RUL model of every variant, as F*-N (the adversary is a separate module and is not counted)
BASELINE_RUN = "FstarN_ds02_s0"  # the "before" model of CR and CE


def run_id(variant, lam=None, subset="ds02", seed=0) -> str:
    if variant == "grl":
        if lam is None:
            raise ValueError("the GRL variant needs lam")
        return f"GRL_l{erasure.lam_text(lam)}_{subset}_s{seed}"
    if variant == "f4":
        return f"F4_{subset}_s{seed}"
    if variant == "regime":
        return f"REGN_{subset}_s{seed}"
    raise ValueError(f"variant must be one of {VARIANTS}, not {variant!r}")


def planned_runs(subset="ds02", seed=0, constants=None):
    """The 7 runs of P7 in the order of the PLAN: [(run id, variant, lam or None)]. Lambdas from configs/plan_constants.yaml (checked against the PLAN)."""
    c = constants or erasure.constants()
    out = [(run_id("grl", lam, subset, seed), "grl", float(lam)) for lam in c["GRL_LAMBDAS"]]
    out.append((run_id("f4", None, subset, seed), "f4", float(c["F4_LAMBDA"])))
    out.append((run_id("regime", None, subset, seed), "regime", None))
    return out


def build_p7_model(variant, y_mean, y_std, backend="auto"):
    """The F*-N model with the label of the variant (the architecture is F*-N for all of them)."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, not {variant!r}")
    model = build_rul_model("fstar", y_mean, y_std, backend=backend, n_w=N_W, n_xs=N_XS)
    model.config["model"] = LABEL[variant]
    return model


# ---------------------------------------------------------------------------------------------- regime normalization (P7.5)


def fit_regime_normalizer(store, stats, k=None, seed=0, **fit_kw):
    """k-means (k = REGIME_KMEANS) on the steps of the dev segments (TRAIN and VAL units) in the space of the W the model sees (z-scored with the TRAIN statistics);
    then X_s (raw) per regime: mean and standard deviation over the same dev steps. The EVAL segments are not read."""
    k = erasure.constants()["REGIME_KMEANS"] if k is None else int(k)
    mean, std = np.asarray(stats["mean"], dtype=np.float64), np.asarray(stats["std"], dtype=np.float64)
    ws, xss = [], []
    for split in ("train", "val"):
        for i in store.indices(split):
            seg = store.segment(int(i))
            ws.append(nc.normalize(seg.w, mean[:N_W], std[:N_W]))
            xss.append(seg.x_s)
    return erasure.RegimeNormalizer.fit(np.concatenate(ws), np.concatenate(xss), k, seed=seed, **fit_kw)


class RegimeDataset(NcmapssDataset):
    """Segments of one split. x = [W (z-scored with the TRAIN statistics), X_s normalized per regime]. 18 channels, the layout of F*-N."""

    def __init__(self, store, split, mean, std, normalizer, eval_ok=False):
        super().__init__(store, split, mean, std, eval_ok=eval_ok)
        self.normalizer = normalizer

    def __getitem__(self, i):
        seg = self.store.segment(int(self.index[i]))
        w = nc.normalize(seg.w, self.mean[:N_W], self.std[:N_W])
        xs = self.normalizer.transform(w, seg.x_s)
        x = np.concatenate([w, xs], axis=1)
        return {"x": x.astype(np.float32, copy=False), "y": float(seg.y), "unit": seg.unit, "cycle": seg.cycle, "fc": seg.fc, "hs": seg.hs}
