"""P6.3, P6.4 (DEC-50 d). Extract the pooled representations of the models for every cycle of TRAIN, VAL and EVAL.

    python -m audit.extract                       # all 9 models (skips a model whose file exists)
    python -m audit.extract --models F1_ds02_s0   # some

Per model one file runs/P6_reps/<model_id>.npz (not in git) with, for the 648 cycles in the order of the N-CMAPSS model file:
    unit, cycle, fc, split (codes of data.ncmapss.SPLIT_CODE), y (RUL), rul (the prediction of the model),
    ctx            the pooled output of ctx_norm (the context stack)            F*-N, C1, F1, F2 only
    h1 .. hK       the pooled output of health block 1..K (the residual stream, before health_norm). K = 4 for all models
    R              the pooled output after the final norm = the R of the RUL head
Pooling = the backbone's own pool: the mean over the valid steps, float32. Extraction: eval mode, no gradient, float32 (no autocast), the backend of the run.

Models (P6.4): FstarN_ds02_s0..2, A0N_ds02_s0..2 (best.pt of the P5 runs), C1_ds02_s0 (F*-N architecture, untrained, seed 0), F1_ds02_s0, F2_ds02_s0 (P6A runs).
G6.3: no model input contains theta or X_v. This file never imports data.ncmapss_analysis (asserted at the start and at the end), the input dict has exactly
INPUT_KEYS with the widths of the model, and the 18 channel names are the W and X_s names of the N-CMAPSS model file, none of them a theta name ("*_mod").
Records (not gates): the largest absolute difference between the RUL of this pass and the saved predictions of the P5 runs (they were made in bf16), and the RMSE
of every model on TRAIN, VAL and EVAL cycles. Written to docs/results/PB0.md. The SHA-256 of every file goes to docs/results/P6_representations.sha256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from data import ncmapss as nc
from data.datasets import NcmapssDataset, collate_ncmapss, ncmapss_stats
from models.ncmapss_models import INPUT_KEYS, N_W, N_XS, build_rul_model, ncmapss_inputs
from models.p6_models import N_HEALTH, P6Dataset, build_p6_model
from models.vanilla import MambaBlock
from train.train_ncmapss import check_g54, y_statistics
from utils.runlog import REPO_ROOT
from utils.seed import set_seed

ANALYSIS_MODULE = "data.ncmapss_analysis"
EXPECTED_CHANNELS = ["alt", "Mach", "TRA", "T2", "T24", "T30", "T48", "T50", "P15", "P2", "P21", "P24", "Ps30", "P40", "P50", "Nf", "Nc", "Wf"]
N_BLOCKS = 4  # health blocks of F* (DEC-46) and blocks of A0 (configs/plan_constants.yaml)
N_CTX_BLOCKS = 2  # context blocks of F* (DEC-46)
REPS_DIR = "runs/P6_reps"
SPLITS = ("train", "val", "eval")


class Spec:
    """kind: fstar (F*-N), a0 (A0-N), c1 (random F*-N), f1, f2. run: the run directory name under runs/, None for C1."""

    def __init__(self, model_id, kind, run):
        self.id, self.kind, self.run = model_id, kind, run

    def __repr__(self):
        return f"Spec({self.id}, {self.kind}, {self.run})"


def all_specs():
    out = [Spec(f"FstarN_ds02_s{s}", "fstar", f"FstarN_ds02_s{s}") for s in (0, 1, 2)]
    out += [Spec(f"A0N_ds02_s{s}", "a0", f"A0N_ds02_s{s}") for s in (0, 1, 2)]
    out += [Spec("C1_ds02_s0", "c1", None), Spec("F1_ds02_s0", "f1", "F1_ds02_s0"), Spec("F2_ds02_s0", "f2", "F2_ds02_s0")]
    return out


# ------------------------------------------------------------------------------------------------------------ G6.3
def check_g63_start(store):
    """G6.3 before the extraction: no channel of the model file is a theta or X_v name (the G5.4 check of train.train_ncmapss), the channels are exactly the
    4 W and 14 X_s channels of the data card, and data.ncmapss_analysis (theta, X_v) is not loaded in this process."""
    assert ANALYSIS_MODULE not in sys.modules, "G6.3: data.ncmapss_analysis (theta, X_v) is loaded in this process"
    out = check_g54(store)
    names = [str(c) for c in store.channels]
    assert names == EXPECTED_CHANNELS, f"G6.3: the model file channels are {names}, expected the 4 W and 14 X_s channels of the data card"
    assert [str(c) for c in store.w_names] == EXPECTED_CHANNELS[:N_W] and len(store.x_s_names) == N_XS
    return out


def check_inputs(inp, health_width):
    """G6.3 for one batch: exactly INPUT_KEYS, W width 4, health width as the model, nothing in the mixed group, no mask set."""
    assert tuple(inp) == INPUT_KEYS, "G6.3: the model input has a key that is not in INPUT_KEYS"
    assert inp["x_operational"].shape[-1] == N_W and inp["x_monitoring"].shape[-1] == health_width and inp["x_mixed"].shape[-1] == 0, "G6.3: input widths"
    assert not inp["m_operational"].any() and not inp["m_monitoring"].any() and not inp["m_mixed"].any(), "G6.3: a mask is set"


def check_model_widths(model, health_width):
    """G6.3: the input widths the model was built with are the ones of the batches (W 4, health 1, 14 or 14, nothing else)."""
    gs = getattr(model.backbone, "group_sizes", None)
    want = {"operational": N_W, "monitoring": int(health_width), "mixed": 0}
    assert gs is None or {k: int(v) for k, v in gs.items()} == want, f"G6.3: the model has the input groups {gs}, the batches have {want}"
    return want


# ------------------------------------------------------------------------------------------------------------ taps
def tap_modules(model):
    """Ordered [(name, module)]: ctx (F*-type only), h1 .. hK, in the order of the forward pass."""
    bb = model.backbone
    if hasattr(bb, "health_blocks"):
        if len(bb.health_blocks) != N_BLOCKS or len(bb.ctx_blocks) != N_CTX_BLOCKS:
            raise ValueError(f"expected {N_CTX_BLOCKS} context blocks and {N_BLOCKS} health blocks, found {len(bb.ctx_blocks)} and {len(bb.health_blocks)}")
        return [("ctx", bb.ctx_norm)] + [(f"h{i}", blk) for i, blk in enumerate(bb.health_blocks, 1)]
    blocks = [m for _, m in bb.named_modules() if isinstance(m, MambaBlock)]
    if len(blocks) != N_BLOCKS:
        raise ValueError(f"expected {N_BLOCKS} Mamba blocks in the backbone, found {len(blocks)}")
    return [(f"h{i}", blk) for i, blk in enumerate(blocks, 1)]


class Tap:
    """Forward hooks that keep the output of the given modules."""

    def __init__(self, mods):
        self.mods, self.out, self._handles = list(mods), {}, []

    def __enter__(self):
        for name, m in self.mods:
            self._handles.append(m.register_forward_hook(self._hook(name)))
        return self

    def _hook(self, name):
        def fn(_module, _args, output):
            self.out[name] = (output[0] if isinstance(output, (tuple, list)) else output).detach()

        return fn

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []


# ------------------------------------------------------------------------------------------------------------ models
def run_config(run_dir):
    return yaml.safe_load((Path(run_dir) / "config.yaml").read_text(encoding="utf-8"))


def backend_of(spec, runs_root):
    """The backend recorded in the run (C1: that of F*-N seed 0)."""
    run = spec.run or "FstarN_ds02_s0"
    return str(run_config(Path(runs_root) / run)["model_config"]["backbone"]["backend"])


def build_model(spec, y_mean, y_std, backend):
    if spec.kind == "fstar":
        return build_rul_model("fstar", y_mean, y_std, backend=backend)
    if spec.kind == "a0":
        return build_rul_model("a0", y_mean, y_std, backend=backend)
    if spec.kind == "c1":
        set_seed(0)  # DEC-50 d: seed 0, untrained
        return build_rul_model("fstar", y_mean, y_std, backend=backend)
    if spec.kind in ("f1", "f2"):
        return build_p6_model(spec.kind, y_mean, y_std, backend=backend)
    raise ValueError(spec.kind)


def health_width(spec):
    return N_HEALTH[spec.kind] if spec.kind in N_HEALTH else N_XS


def load_model(spec, y_mean, y_std, runs_root, backend):
    """The model of a spec. A trained one gets best.pt (weights_only). Returns (model, sha256 of best.pt or None)."""
    model = build_model(spec, y_mean, y_std, backend)
    digest = None
    if spec.run is not None:
        best = Path(runs_root) / spec.run / "best.pt"
        if not best.exists():
            raise FileNotFoundError(f"{best} is missing")
        model.load_state_dict(torch.load(best, map_location="cpu", weights_only=True))
        digest = sha256_file(best)
        want = run_config(Path(runs_root) / spec.run)
        assert abs(float(model.y_mean) - float(want["y_mean"])) < 1e-4 and abs(float(model.y_std) - float(want["y_std"])) < 1e-4, "y_mean / y_std of the run differ"
        assert int(want["n_params"]) == int(model.n_params), f"{spec.id}: {model.n_params} parameters, the run says {want['n_params']}"
    return model, digest


def make_datasets(spec, store, stats):
    """One dataset per split, EVAL with eval_ok=True (this is the one place that reads it besides the final evaluations of P5)."""
    if spec.kind in ("f1", "f2"):
        return {s: P6Dataset(store, s, stats["mean"], stats["std"], spec.kind, eval_ok=(s == "eval")) for s in SPLITS}
    return {s: NcmapssDataset(store, s, stats["mean"], stats["std"], eval_ok=(s == "eval")) for s in SPLITS}


# ------------------------------------------------------------------------------------------------------------ extraction
@torch.no_grad()
def extract_arrays(model, taps, datasets, n_segments, device, width, batch_size=16):
    """{name: (n_segments, d) float32, "R": ..., "rul": (n_segments,)} in the segment order of the model file. Every segment must be filled once."""
    model.to(device).float().eval()
    names = [n for n, _ in taps] + ["R"]
    d = int(model.d_model)
    arrays = {n: np.full((n_segments, d), np.nan, dtype=np.float32) for n in names}
    rul = np.full(n_segments, np.nan, dtype=np.float32)
    seen = np.zeros(n_segments, dtype=np.int64)
    for split, ds in datasets.items():
        idx = ds.index
        for s in range(0, len(ds), batch_size):
            rows = list(range(s, min(s + batch_size, len(ds))))
            batch = collate_ncmapss([ds[i] for i in rows])
            inp = ncmapss_inputs(batch, device=device)
            check_inputs(inp, width)
            with Tap(taps) as tap:
                out = model(inp)
            pos = idx[rows]
            for n, _ in taps:
                arrays[n][pos] = model.backbone.pool(tap.out[n], inp["length_mask"]).cpu().numpy()
            arrays["R"][pos] = out["R"].float().cpu().numpy()
            rul[pos] = out["rul"].float().cpu().numpy()
            seen[pos] += 1
    if not np.all(seen == 1):
        raise RuntimeError("some cycle was extracted zero times or more than once")
    arrays["rul"] = rul
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise RuntimeError("a representation or a prediction has a NaN or an infinite value")
    return arrays


def pooled_check(model, arrays):
    """RECORD: the largest |rul - (y_mean + y_std * head(R))| of one extraction. R is read from the file arrays, so this checks that rul and R are from the same pass."""
    with torch.no_grad():
        z = model.rul_head(torch.from_numpy(arrays["R"]).to(next(model.parameters()).device).float()).squeeze(-1).cpu().numpy()
    want = float(model.y_mean) + float(model.y_std) * z
    return float(np.max(np.abs(want - arrays["rul"])))


def rmse(pred, y):
    return float(np.sqrt(np.mean((np.asarray(pred, np.float64) - np.asarray(y, np.float64)) ** 2)))


def rmse_by_split(store, rul):
    return {s: rmse(rul[store.indices(s)], store.arrays["y"][store.indices(s)]) for s in SPLITS}


def saved_prediction_difference(store, rul, run_dir):
    """RECORD: the largest |RUL here - RUL saved by the P5 run| on the VAL and the EVAL cycles. Stops if the saved order differs from the model file."""
    out = {}
    for split, fname in (("val", "val_predictions.npz"), ("eval", "eval_predictions.npz")):
        path = Path(run_dir) / fname
        if not path.exists():
            out[split] = None
            continue
        saved = np.load(path, allow_pickle=False)
        idx = store.indices(split)
        if not (np.array_equal(saved["unit"], store.arrays["unit"][idx]) and np.array_equal(saved["cycle"], store.arrays["cycle"][idx])):
            raise RuntimeError(f"{path}: the unit and cycle order differ from the model file")
        out[split] = float(np.max(np.abs(saved["pred"].astype(np.float64) - rul[idx].astype(np.float64))))
    return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_model_file(path, store, arrays, meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    a = store.arrays
    payload = {"unit": a["unit"], "cycle": a["cycle"], "fc": a["fc"], "split": a["split"], "y": a["y"].astype(np.float64), **arrays, "meta": np.array(json.dumps(meta, sort_keys=True))}
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **payload)
    tmp.replace(path)


def load_reps(model_id, reps_dir=REPS_DIR, manifest=None):
    """For the probe code: the arrays of one model. With a manifest, the SHA-256 of the file must match."""
    path = Path(reps_dir) / f"{model_id}.npz"
    if manifest is not None:
        want = read_manifest(manifest)
        got = sha256_file(path)
        if want.get(path.name) != got:
            raise RuntimeError(f"{path}: SHA-256 {got} differs from the manifest")
    z = np.load(path, allow_pickle=False)
    out = {k: z[k] for k in z.files if k != "meta"}
    out["meta"] = json.loads(str(z["meta"]))
    return out


def write_manifest(path, reps_dir, model_ids):
    lines = [f"{sha256_file(Path(reps_dir) / f'{m}.npz')}  {Path(reps_dir).as_posix()}/{m}.npz" for m in model_ids]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lines


def read_manifest(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            out[Path(name.strip()).name] = digest
    return out


def record_markdown(records):
    """docs/results/PB0.md. RECORD values only."""
    lines = [
        "# PB0: representations extracted for the probe bench (P6.3, P6.4)", "",
        "Written by `audit/extract.py` (DEC-50 d). RECORD values, not gates. Nothing here was used to change a model, a probe or a target (R6).", "",
        f"Pooled representations of {records[0]['n_segments'] if records else 'n/a'} cycles per model (TRAIN, VAL and EVAL cycles), float32, eval mode, the backend of the run. "
        "`ctx` = ctx_norm output; `h1..h4` = health block outputs before health_norm; `R` = pooled output after the final norm.", "",
        "| Model | Kind | Params | Backend | Taps | max abs diff of RUL vs saved VAL / EVAL predictions (bf16 in P5) | RMSE TRAIN | RMSE VAL | RMSE EVAL |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in records:
        diff = r.get("saved_diff") or {}
        fmt = lambda v: "n/a" if v is None else f"{v:.4g}"  # noqa: E731
        lines.append(
            f"| {r['model_id']} | {r['kind']} | {r['n_params']} | {r['backend']} | {', '.join(r['taps'])} | {fmt(diff.get('val'))} / {fmt(diff.get('eval'))} | "
            f"{r['rmse']['train']:.4g} | {r['rmse']['val']:.4g} | {r['rmse']['eval']:.4g} |")
    lines += ["", "C1 is the F*-N architecture with random weights (seed 0): its RMSE is that of an untrained model. "
              "F1 and F2 were not evaluated on EVAL by their runs (R15); the EVAL RMSE above is the first time they see EVAL cycles.", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------------------ command line
def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="*", default=None, help="model ids (default: all 9)")
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--reps-dir", default=REPS_DIR)
    ap.add_argument("--docs-dir", default="docs/results")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--backend", default="from-run", choices=["from-run", "ref", "fused"], help="from-run = the backend recorded in the run (DEC-50 d)")
    return ap


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def main(argv=None, store=None, stats=None):
    args = build_parser().parse_args(argv)
    store = store or nc.NcmapssStore()
    g63 = check_g63_start(store)
    stats = stats or ncmapss_stats(store)
    runs_root, reps_dir, docs_dir = _abs(args.runs_root), _abs(args.reps_dir), _abs(args.docs_dir)
    want = {s.id: s for s in all_specs()}
    ids = args.models or list(want)
    unknown = [m for m in ids if m not in want]
    if unknown:
        print(f"STOP: unknown model ids {unknown}. Known: {list(want)}")
        return 1
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    y_mean, y_std = y_statistics(store, store.indices("train"))
    for mid in ids:
        spec = want[mid]
        out_path = reps_dir / f"{mid}.npz"
        if out_path.exists():
            print(f"{mid}: file exists, kept (no re-extraction).")
            continue
        backend = backend_of(spec, runs_root) if args.backend == "from-run" else args.backend
        model, digest = load_model(spec, y_mean, y_std, runs_root, backend)
        taps = tap_modules(model)
        check_model_widths(model, health_width(spec))
        arrays = extract_arrays(model, taps, make_datasets(spec, store, stats), store.n_segments, device, health_width(spec), args.batch_size)
        head_err = pooled_check(model, arrays)
        diff = saved_prediction_difference(store, arrays["rul"], runs_root / spec.run) if spec.run and spec.kind in ("fstar", "a0") else None
        meta = {
            "model_id": mid, "kind": spec.kind, "run": spec.run, "best_pt_sha256": digest, "n_params": int(model.n_params), "backend": backend,
            "d_model": int(model.d_model), "taps": [n for n, _ in taps] + ["R"], "tap_modules": {n: type(m).__name__ for n, m in taps},
            "precision": "float32, eval, no gradient", "torch": torch.__version__, "device": str(device), "batch_size": int(args.batch_size),
            "head_check_max_abs": head_err, "saved_diff": diff, "rmse": rmse_by_split(store, arrays["rul"]), "g63": g63,
            "n_segments": int(store.n_segments), "y_mean": y_mean, "y_std": y_std,
        }
        save_model_file(out_path, store, arrays, meta)
        print(f"{mid}: {out_path.name} written. taps {meta['taps']}, params {meta['n_params']}, RMSE train/val/eval "
              f"{meta['rmse']['train']:.4g}/{meta['rmse']['val']:.4g}/{meta['rmse']['eval']:.4g}, head check {head_err:.2e}, saved diff {diff}")
    assert ANALYSIS_MODULE not in sys.modules, "G6.3: data.ncmapss_analysis was loaded during the extraction"
    done = [s.id for s in all_specs() if (reps_dir / f"{s.id}.npz").exists()]
    docs_dir.mkdir(parents=True, exist_ok=True)
    records = [load_reps(m, reps_dir)["meta"] for m in done]  # every file that exists, in the order of all_specs()
    (docs_dir / "PB0.md").write_text(record_markdown(records), encoding="utf-8")
    write_manifest(docs_dir / "P6_representations.sha256", args.reps_dir, done)
    print(f"G6.3 PASS: no theta or X_v in any model input; the analysis module was never loaded. {len(done)} of {len(all_specs())} model files exist.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
