"""P8. Load F* from a run folder and run it: R, probability, logit, and the logit function of integrated gradients. (torch; needs the repository.)

Nothing here trains or changes a model. A run folder is read (config.yaml, best.pt, metrics.json); best.pt is the plain state_dict that
train/train_ngafid.py writes at the best epoch. The model is built by name (`models.grid` registers the P5 names) with the group sizes and
the backend that the run's config.yaml records ("fused": the mamba_ssm mixer, as in training), then switched to eval mode.

Two precisions:
    "bf16"  autocast bfloat16, exactly what train_ngafid.evaluate does. It must reproduce the recorded val_predictions.npz (the P8.1 check).
    "fp32"  no autocast. This is the precision of R in the audit and of the integrated gradients (DEC-59 (j), (f)).
Padding is on the right and the mixers are causal, so the numbers of a flight do not depend on the other flights of its batch except for
float rounding.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import yaml

FSTAR_YAML = "configs/model_fstar.yaml"
RUNS = "runs"


def lr_tag(lr):
    """0.001 -> '1e-3', 0.0003 -> '3e-4' (the run-id spelling of train/run_p5.py)."""
    m, e = f"{float(lr):.0e}".split("e")
    return f"{m}e{int(e)}"


def fstar_spec(root):
    spec = yaml.safe_load(Path(root, FSTAR_YAML).read_text(encoding="utf-8"))
    for k in ("model", "lr", "batch_size", "d_model", "n_params"):
        if k not in spec:
            raise KeyError(f"{FSTAR_YAML} has no key {k!r}")
    return spec


def run_id(spec, fold, seed=0, kind="dev"):
    return f"{spec['model']}_lr{lr_tag(spec['lr'])}_{kind}{int(fold)}_s{int(seed)}"


def run_dir_of(root, spec, fold, seed=0, kind="dev"):
    return Path(root, RUNS, run_id(spec, fold, seed, kind))


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def check_run_dir(run_dir):
    """Stop (FileNotFoundError) unless the run is complete: config.yaml, best.pt, metrics.json, val_predictions.npz."""
    run_dir = Path(run_dir)
    missing = [n for n in ("config.yaml", "best.pt", "metrics.json", "val_predictions.npz") if not (run_dir / n).is_file()]
    if missing:
        raise FileNotFoundError(f"{run_dir}: missing {missing}. The run is not complete.")
    return run_dir


def load_model(run_dir, device):
    """(model in eval mode on `device`, run config dict). Stops if the parameter count differs from metrics.json."""
    import json

    import torch

    import models.grid  # noqa: F401  registers the grid names in models.registry
    from models.registry import build_model

    run_dir = check_run_dir(run_dir)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    mc = cfg["model_config"]
    model = build_model(cfg["model"], dict(mc["group_sizes"]), backend=mc["backend"])
    sd = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(sd)
    n = int(sum(p.numel() for p in model.parameters()))
    want = int(json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["n_params"])
    if n != want:
        raise ValueError(f"{run_dir.name}: the model has {n} parameters, metrics.json says {want}")
    return model.to(device).eval(), cfg


def forward_all(model, ds, groups, device, batch_size=16, precision="fp32", num_workers=0, progress=None):
    """R, logit, probability, issue logits and labels of every flight of `ds`, in the order of ds.ids.

    ds: an NgafidDataset or a wrapper with .ids, __len__ and __getitem__ (audit.p8_plant.TransformedDataset).
    Returns a dict of numpy arrays: R float32 (n, d), logit float32, prob float32, issue_logits float32 (n, 19),
    y_binary, y_class, master_index int64.
    """
    import torch

    from data.datasets import make_loader
    from train import inputs as tin

    if precision not in ("fp32", "bf16"):
        raise ValueError("precision must be 'fp32' or 'bf16'")
    model.eval()
    loader = make_loader(ds, batch_size, shuffle=False, num_workers=num_workers)
    cols = {k: [] for k in ("R", "logit", "prob", "issue_logits", "y_binary", "y_class", "master_index")}
    done = 0
    with torch.no_grad():
        for batch in loader:
            inp = tin.make_inputs(batch, groups, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(precision == "bf16")):
                out = model(inp)
            lg = out["binary_logit"].float()
            cols["R"].append(out["R"].float().cpu().numpy())
            cols["logit"].append(lg.cpu().numpy())
            cols["prob"].append(torch.sigmoid(lg).cpu().numpy())
            cols["issue_logits"].append(out["issue_logits"].float().cpu().numpy())
            for k in ("y_binary", "y_class", "master_index"):
                cols[k].append(batch[k].numpy())
            done += int(lg.numel())
            if progress is not None:
                progress(done, len(ds))
    res = {k: np.concatenate(v) for k, v in cols.items()}
    if res["master_index"].tolist() != [int(i) for i in ds.ids]:
        raise RuntimeError("the loader returned the flights in another order than ds.ids")
    return res


def group_arrays(item, groups):
    """{group: float64 array (T, C_g)} of the normalized input of one dataset item (the values only)."""
    return {g: np.asarray(item["x"], dtype=np.float64)[:, ix.numpy()] for g, ix in groups.items()}


def ig_logit_fn(model, item, groups, device):
    """The function that audit.attribution.torch_fn_batch needs: logit_of_batch(ts) with ts = {group: tensor (K, T, C_g)}.

    The masks of the missing values, the phase and the length mask are those of `item` and are the same for the K points. Batch of K
    copies of one flight, no padding. The model must be in eval mode (the caller sets it) and run in float32.
    """
    import torch

    t = int(item["x"].shape[0])
    miss = torch.as_tensor(np.asarray(item["miss"]), dtype=torch.bool, device=device)
    phase = torch.as_tensor(np.asarray(item["phase"]), dtype=torch.long, device=device)
    miss_g = {g: miss.index_select(1, ix.to(device)) for g, ix in groups.items()}

    def logit_of_batch(ts):
        k = int(next(iter(ts.values())).shape[0])
        inp = {}
        for g in groups:
            inp[f"x_{g}"] = ts[g]
            inp[f"m_{g}"] = miss_g[g].unsqueeze(0).repeat(k, 1, 1)
        inp["phase"] = phase.unsqueeze(0).repeat(k, 1)
        inp["length_mask"] = torch.ones(k, t, dtype=torch.bool, device=device)
        inp["length"] = torch.full((k,), t, dtype=torch.long, device=device)
        return model(inp)["binary_logit"].float()

    return logit_of_batch
