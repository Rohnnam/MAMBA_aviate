"""R0.1 (RECORD): loss difference between two 100-step training runs with seed 0.

Run from the repository root, with the fleetstate environment active:

    python scripts/r0_1_loss_diff.py

The script trains the same small model twice. Both runs use seed 0 and the same data stream.
It writes runs/P0-R0.1-a and runs/P0-R0.1-b (through utils/runlog.py), and docs/results/R0.1.md.

The value of R0.1 is: max over the 100 steps of |loss A - loss B|.
The report also gives the mean difference, the final-step difference, and a bitwise-equal flag.

PLAN R6: accept the value as it is. Do not change code or seeds to change it.
PLAN R7: a run id is used one time. The script removes a run directory only when it has no
metrics.json (an incomplete run). It stops when a run directory is complete.

The PLAN does not define the model for R0.1. This script uses a small stand-in:
linear input layer, 2 residual Mamba blocks (d_model 64), mean pool, linear head, BCE loss.
Optimizer values come from configs/plan_constants.yaml (AdamW, cosine with warmup, clip).
"""

import argparse
import math
import shutil
import sys
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402

from models.scan_ref import selective_scan_parallel  # noqa: E402
from utils.runlog import RunLog  # noqa: E402
from utils.seed import set_seed  # noqa: E402


def load_constants():
    data = yaml.safe_load((REPO / "configs" / "plan_constants.yaml").read_text())
    flat = {}
    for section in data.values():
        flat.update(section)
    return flat


class RefMamba(nn.Module):
    """Mamba-1 block on scan_ref. Used only when mamba_ssm or a GPU is not available."""

    def __init__(self, d_model, d_state, d_conv, expand):
        super().__init__()
        d_inner = expand * d_model
        self.d_state = d_state
        self.dt_rank = math.ceil(d_model / 16)
        self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)
        self.conv1d = nn.Conv1d(d_inner, d_inner, d_conv, groups=d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_inner)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1).float()).repeat(d_inner, 1))
        self.D = nn.Parameter(torch.ones(d_inner))
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

    def forward(self, x):
        length = x.shape[1]
        u, z = self.in_proj(x).chunk(2, dim=-1)
        u = F.silu(self.conv1d(u.transpose(1, 2))[..., :length])
        dt, b, c = torch.split(self.x_proj(u.transpose(1, 2)), [self.dt_rank, self.d_state, self.d_state], dim=-1)
        y = selective_scan_parallel(
            u, self.dt_proj(dt).transpose(1, 2), -torch.exp(self.A_log), b.transpose(1, 2), c.transpose(1, 2),
            D=self.D, z=z.transpose(1, 2), delta_softplus=True,
        )
        return self.out_proj(y.transpose(1, 2))


class Net(nn.Module):
    def __init__(self, make_block, d_in, d_model, n_blocks):
        super().__init__()
        self.inp = nn.Linear(d_in, d_model)
        self.blocks = nn.ModuleList([make_block() for _ in range(n_blocks)])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_blocks)])
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        h = self.inp(x)
        for norm, block in zip(self.norms, self.blocks):
            h = h + block(norm(h))
        return self.head(h.mean(dim=1)).squeeze(-1)


def make_block_factory(backend, device, constants, d_model):
    d_state, d_conv, expand = constants["D_STATE"], constants["D_CONV"], constants["EXPAND"]
    if backend == "mamba_ssm":
        from mamba_ssm import Mamba

        return lambda: Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
    return lambda: RefMamba(d_model, d_state, d_conv, expand)


def lr_factor(step, total, warmup_fraction):
    warmup = max(1, int(warmup_fraction * total))
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def train_once(run_id, cfg, constants, runs_root):
    device = torch.device(cfg["device"])
    set_seed(cfg["seed"])
    log = RunLog(run_id, cfg, root=runs_root)
    factory = make_block_factory(cfg["backend"], device, constants, cfg["d_model"])
    model = Net(factory, cfg["d_in"], cfg["d_model"], cfg["n_blocks"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=constants["WEIGHT_DECAY"])
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_factor(s, cfg["steps"], constants["WARMUP_FRACTION"])
    )
    data = torch.Generator().manual_seed(cfg["seed"])  # the same data stream in both runs
    use_autocast = device.type == "cuda"
    losses = []
    for _ in range(cfg["steps"]):
        x = torch.randn(cfg["batch"], cfg["length"], cfg["d_in"], generator=data)
        q = cfg["length"] // 4
        y = (x[:, -q:, 0].mean(dim=1) > x[:, :q, 0].mean(dim=1)).float()
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast):
            logits = model(x)
        loss = F.binary_cross_entropy_with_logits(logits.float(), y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), constants["GRAD_CLIP"])
        optimizer.step()
        schedule.step()
        losses.append(loss.item())
    log.write_metrics({"losses": losses, "final_loss": losses[-1], "backend": cfg["backend"], "device": cfg["device"]})
    return losses, log


def prepare_run_dir(runs_root, run_id):
    path = Path(runs_root) / run_id
    if not path.is_absolute():
        path = REPO / path
    if path.exists():
        if (path / "metrics.json").exists():
            sys.exit(f"stop: {path} is a complete run. A run id is used one time (PLAN R7).")
        print(f"removing the incomplete run directory {path}")
        shutil.rmtree(path)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--backend", choices=["auto", "mamba_ssm", "scan_ref"], default="auto")
    p.add_argument("--runs-root", default="runs")
    p.add_argument("--out", default="docs/results/R0.1.md")
    p.add_argument("--run-prefix", default="P0-R0.1")
    args = p.parse_args()

    constants = load_constants()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        sys.exit("stop: --device cuda was requested, but CUDA is not available.")
    if args.backend == "auto":
        args.backend = "scan_ref"
        if args.device == "cuda":
            try:
                import mamba_ssm  # noqa: F401

                args.backend = "mamba_ssm"
            except ImportError:
                pass
    if args.backend == "mamba_ssm" and args.device != "cuda":
        sys.exit("stop: the mamba_ssm backend needs a CUDA device.")

    out = Path(args.out)
    if not out.is_absolute():
        out = REPO / out
    if out.exists():
        sys.exit(f"stop: {out} exists. R0.1 is written one time (PLAN R6, R7).")

    cfg = dict(
        seed=constants["SEED_DEV"], steps=args.steps, backend=args.backend, device=args.device,
        batch=8, length=256, d_in=16, d_model=constants["A0"]["d_model"], n_blocks=2,
        lr=constants["A0"]["lr"], optimizer=constants["OPTIMIZER"], schedule=constants["SCHEDULE"],
        precision=constants["TRAIN_PRECISION"] if args.device == "cuda" else "fp32 (cpu)",
    )
    ids = {"a": f"{args.run_prefix}-a", "b": f"{args.run_prefix}-b"}
    for run_id in ids.values():
        prepare_run_dir(args.runs_root, run_id)

    results = {}
    for key, run_id in ids.items():
        print(f"training {run_id} ({args.backend}, {args.device}, {args.steps} steps)")
        results[key] = train_once(run_id, cfg, constants, args.runs_root)
    (losses_a, log_a), (losses_b, _) = results["a"], results["b"]

    diffs = [abs(x - y) for x, y in zip(losses_a, losses_b)]
    max_diff, mean_diff, final_diff = max(diffs), sum(diffs) / len(diffs), diffs[-1]
    identical = losses_a == losses_b
    commit = (log_a.dir / "commit.txt").read_text().strip().replace("\n", ", ")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "\n".join(
            [
                "# R0.1 Loss difference between two runs with seed 0",
                "",
                f"Date: {date.today().isoformat()}",
                "Type: RECORD. Accept the value as it is (PLAN R6).",
                "",
                f"R0.1 = max over the {args.steps} steps of |loss A - loss B| = **{max_diff:.6e}**",
                "",
                "| Item | Value |",
                "|---|---|",
                f"| Max abs loss difference | {max_diff:.6e} |",
                f"| Mean abs loss difference | {mean_diff:.6e} |",
                f"| Final-step abs loss difference | {final_diff:.6e} |",
                f"| Bitwise-equal loss curves | {'yes' if identical else 'no'} |",
                f"| Final loss, run A | {losses_a[-1]:.8f} |",
                f"| Final loss, run B | {losses_b[-1]:.8f} |",
                f"| Backend | {args.backend} |",
                f"| Device | {args.device} |",
                f"| Precision | {cfg['precision']} |",
                f"| Steps | {args.steps} |",
                f"| Seed | {cfg['seed']} |",
                f"| Model | linear in, {cfg['n_blocks']} residual Mamba blocks, d_model {cfg['d_model']}, mean pool, linear head |",
                f"| Batch, length, input channels | {cfg['batch']}, {cfg['length']}, {cfg['d_in']} |",
                f"| Run IDs | {ids['a']}, {ids['b']} |",
                f"| Commit | {commit} |",
                "",
            ]
        )
    )
    print(f"R0.1 max abs loss difference: {max_diff:.6e} (bitwise equal: {identical})")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
