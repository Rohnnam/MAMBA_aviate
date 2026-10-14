"""Live view of the 16 runs of Table P3-A (P3.10). Read-only. It changes nothing and starts nothing.

    python scripts/watch_p3a.py              # refreshes every 10 s. Ctrl+C closes the view. The runs go on.
    python scripts/watch_p3a.py --once       # print one picture and stop
    python scripts/watch_p3a.py --interval 5

It reads runs/<run id>/last.pt (written after every epoch), metrics.json (complete runs), runs/_logs/ and nvidia-smi.
"Epoch" = one pass over the TRAIN flights. A run stops at epoch 30 at most, or 5 epochs after its best VAL AUROC (early stop).
The time left is a WORST CASE (every remaining run uses all 30 epochs). Real runs usually stop earlier.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from train.run_table_p3a import run_id, table_runs  # noqa: E402

MAX_EPOCHS = 30
PATIENCE = 5


def read_history(run_dir):
    """The state of a running run from last.pt: dict(epoch, step, best_epoch, bad, history, mtime) or None."""
    p = Path(run_dir) / "last.pt"
    if not p.is_file():
        return None
    try:
        import torch

        st = torch.load(p, map_location="cpu", weights_only=False)["state"]
        return {"epoch": st["epoch"], "step": st["step"], "best_epoch": st["best_epoch"], "bad": st["bad"], "history": st["history"], "mtime": p.stat().st_mtime}
    except Exception:  # the file can be half written for a moment, or torch is missing
        return None


def read_complete(run_dir):
    p = Path(run_dir) / "metrics.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def state_of(root, rid):
    d = Path(root) / rid
    if (d / "metrics.json").is_file():
        return "complete"
    return "partial" if (d / "config.yaml").is_file() else "todo"


def fmt_dur(sec):
    if sec is None:
        return "unknown"
    sec = int(max(0, sec))
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    return f"{h} h {m:02d} min" if h else (f"{m} min {s:02d} s" if m else f"{s} s")


def mean_epoch_seconds(histories):
    xs = [r["seconds"] for h in histories for r in h if "seconds" in r]
    return sum(xs) / len(xs) if xs else None


def worst_case_left(root, now=None):
    """Seconds of work left in the worst case. Uses the mean epoch time of the same model (or of the running run). None if unknown."""
    now = now or time.time()
    per_model = {}
    for m, k, f in table_runs():
        rid = run_id(m, k, f)
        s = state_of(root, rid)
        if s == "complete":
            mj = read_complete(Path(root) / rid) or {}
            per_model.setdefault(m, []).append(mj.get("history", []))
        elif s == "partial":
            h = read_history(Path(root) / rid)
            if h:
                per_model.setdefault(m, []).append(h["history"])
    mean = {m: mean_epoch_seconds(hs) for m, hs in per_model.items()}
    total, unknown = 0.0, 0
    for m, k, f in table_runs():
        rid = run_id(m, k, f)
        s = state_of(root, rid)
        if s == "complete":
            continue
        e = mean.get(m)
        if e is None:
            unknown += 1
            continue
        done = 0
        if s == "partial":
            h = read_history(Path(root) / rid)
            done = h["epoch"] if h else 0
        total += max(0, MAX_EPOCHS - done) * e
    return total, unknown


def launcher_alive():
    try:
        return subprocess.run(["pgrep", "-f", "train.run_table_p3a"], capture_output=True).returncode == 0
    except OSError:
        return None


def gpu_line():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        if r.returncode:
            return "GPU: nvidia-smi failed"
        u, mu, mt, t, p = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
        return f"GPU: {u}% busy, memory {mu} of {mt} MB, {t} C, {p} W"
    except (OSError, subprocess.TimeoutExpired):
        return "GPU: nvidia-smi not available"


def render(root, now=None, alive=None, gpu=None):
    now = now or time.time()
    root = Path(root)
    lines = [f"P3.10  Table P3-A   {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(now))}", ""]
    alive = launcher_alive() if alive is None else alive
    done = hours = 0
    current = None
    rows = []
    for m, k, f in table_runs():
        rid = run_id(m, k, f)
        s = state_of(root, rid)
        if s == "complete":
            mj = read_complete(root / rid) or {}
            done += 1
            hours += float(mj.get("train_gpu_hours") or 0)
            au = (mj.get("val") or {}).get("auroc")
            rows.append(f"  {rid:<24} DONE     AUROC {au:.4f}   {mj.get('epochs_run')} epochs, best {mj.get('best_epoch')}, {float(mj.get('train_gpu_hours') or 0):.2f} h ({mj.get('stop_reason')})")
        elif s == "partial":
            h = read_history(root / rid)
            current = (rid, h, root / rid)
            if h and h["history"]:
                last = h["history"][-1]
                au = last.get("val_auroc")
                rows.append(f"  {rid:<24} RUNNING  epoch {h['epoch']} of at most {MAX_EPOCHS}, last VAL AUROC {au:.4f}" if au is not None else f"  {rid:<24} RUNNING  epoch {h['epoch']}")
            else:
                rows.append(f"  {rid:<24} RUNNING  no epoch finished yet")
        else:
            rows.append(f"  {rid:<24} waiting")
    lines += rows + ["", f"Done: {done} of 16.   GPU time of finished runs: {hours:.2f} h."]
    if current:
        rid, h, d = current
        lines += ["", f"Now: {rid}"]
        if h and h["history"]:
            hist = h["history"]
            mean = mean_epoch_seconds([hist])
            ago = now - h["mtime"]
            best = max((r.get("val_auroc") or float("-inf")) for r in hist)
            lines += [f"  Epochs finished: {h['epoch']}. Steps: {h['step']}.",
                      f"  Best VAL AUROC so far: {best:.4f} (epoch {h['best_epoch']}). Epochs without improvement: {h['bad']} of {PATIENCE} (the run stops at {PATIENCE}).",
                      f"  One epoch takes about {fmt_dur(mean)}. The last one ended {fmt_dur(ago)} ago.",
                      f"  Train loss, last 5 epochs: " + ", ".join(f"{r['train_loss']:.3f}" for r in hist[-5:]),
                      f"  Peak GPU memory in an epoch: {max(r.get('peak_gpu_mb', 0) for r in hist):.0f} MB"]
            if mean and ago > 3 * mean + 120 and alive:
                lines.append("  WARNING: the last epoch ended much longer ago than usual. The run may be stuck. Check the log and nvidia-smi.")
        else:
            started = (d / "config.yaml").stat().st_mtime
            lines.append(f"  Started {fmt_dur(now - started)} ago. The first epoch is not finished yet. The first epoch is the longest wait.")
    left, unknown = worst_case_left(root, now)
    if done < 16:
        txt = f"Worst case time left: about {fmt_dur(left)}" if left else "Worst case time left: not known yet (wait for the first epoch)"
        if unknown and left:
            txt += f", not counting {unknown} runs of a model that has not trained yet"
        lines += ["", txt + ". (Worst case: every remaining run uses all 30 epochs. Early stopping usually makes it shorter.)"]
    lines += ["", "Launcher: " + {True: "running", False: "NOT RUNNING", None: "unknown"}[alive], gpu or gpu_line()]
    if alive is False and done < 16:
        lines.append("The launcher is not running and the table is not complete. Start it again from the repo root: bash scripts/run_p3a.sh")
    log = root / "_logs" / "launcher.log"
    if log.is_file():
        lines += ["", "Launcher log (last 4 lines):"] + ["  " + x for x in log.read_text(encoding="utf-8", errors="replace").splitlines()[-4:]]
    if done == 16:
        lines += ["", "ALL 16 RUNS ARE COMPLETE. You can close this view. Tell Claude."]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--interval", type=float, default=10.0)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.runs_root)
    root = root if root.is_absolute() else REPO_ROOT / root
    if a.once:
        print(render(root))
        return 0
    try:
        while True:
            text = render(root)
            sys.stdout.write("\033[2J\033[H" + text + f"\n\n(refresh every {a.interval:g} s. Ctrl+C closes this view. The runs go on.)\n")
            sys.stdout.flush()
            time.sleep(a.interval)
    except KeyboardInterrupt:
        print()
        return 0


if __name__ == "__main__":
    sys.exit(main())
