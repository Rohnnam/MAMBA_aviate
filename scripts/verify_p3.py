"""P3 verification before the lock. Read only. It changes no run and no source file.

    python scripts/verify_p3.py                 # prints the report, writes docs/results/P3_verify.md and .json
    python scripts/verify_p3.py --no-write      # prints only

It checks the 16 runs of Table P3-A (and the G3.1 run) against what PLAN and the code say, from the files on disk:
  V1  files: config.yaml, commit.txt, env.txt, metrics.json, last.pt, best.pt, val_predictions.npz.
  V2  config.yaml: the fit values equal the plan values (and the batch size of the model); no limit flag was used.
  V3  metrics.json: the numbers agree with each other (epochs, best epoch, stop rule, GPU hours).
  V4  the AUROC, n and n_positive of metrics.json equal a new calculation from val_predictions.npz (scikit-learn).
  V5  the VAL flights: equal the fold of the splits file, the same for both models, disjoint over the 4 folds, together DEV, no HOLDOUT (R14).
  V6  the logs: runs that were stopped and resumed; any Traceback, FAILED or STOP line.
  V7  the code: the training code of each run commit equals the training code now.
  V8  docs/results/B1.md equals a new render from the run files.
A line is PASS, FAIL or INFO. INFO is a fact to read, not a rule.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from train.run_table_p3a import FOLDS, KINDS, MODELS, run_id  # noqa: E402

REQUIRED = ("config.yaml", "commit.txt", "env.txt", "metrics.json", "last.pt", "best.pt", "val_predictions.npz")
CODE_PATHS = ("train/train_ngafid.py", "train/losses.py", "train/inputs.py", "train/metrics.py", "train/checks.py",
              "models", "data", "configs/plan_constants.yaml")
PATIENCE = 5
MAX_EPOCHS = 30


def table_ids():
    return [run_id(m, k, f) for m in MODELS for k in KINDS for f in FOLDS]


def parse_id(rid):
    m = re.fullmatch(r"(A0|InceptionTime)_(dev|random)(\d)_s0", rid)
    return m.group(1), m.group(2), int(m.group(3))


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ checks (each returns a list of (status, text))
def check_files(d):
    miss = [f for f in REQUIRED if not (Path(d) / f).is_file()]
    return [("FAIL", f"missing files: {', '.join(miss)}")] if miss else [("PASS", "all 7 files present")]


def check_config(d, rid, expected_batch):
    from train.train_ngafid import config_from_constants

    model, kind, fold = parse_id(rid)
    c = yaml.safe_load((Path(d) / "config.yaml").read_text(encoding="utf-8"))
    out, bad = [], []
    for key, want in (("model", model), ("kind", kind), ("fold", fold)):
        if c.get(key) != want:
            bad.append(f"{key} is {c.get(key)!r}, the run id says {want!r}")
    want = asdict(config_from_constants(expected_batch, seed=0))
    have = c.get("fit_config") or {}
    for k, v in want.items():
        if have.get(k) != v:
            bad.append(f"fit_config.{k} is {have.get(k)!r}, expected {v!r}")
    if set(have) - set(want):
        bad.append(f"fit_config has extra keys {sorted(set(have) - set(want))}")
    lim = c.get("limits") or {}
    if lim.get("train") is not None or lim.get("val") is not None:
        bad.append(f"a limit flag was used: {lim}")
    if not c.get("g3_4"):
        bad.append("no g3_4 record")
    return [("FAIL", "; ".join(bad))] if bad else [("PASS", f"config as expected (batch size {expected_batch}, lr {have['lr']}, no limits)")]


def check_metrics(d):
    m = load_json(Path(d) / "metrics.json")
    bad = []
    v = m.get("val") or {}
    au = v.get("auroc")
    if au is None or not math.isfinite(au) or not 0.5 <= au <= 1.0:
        bad.append(f"AUROC {au!r} is not a finite value in [0.5, 1]")
    h = m.get("history") or []
    n, b = m.get("epochs_run"), m.get("best_epoch")
    if n != len(h):
        bad.append(f"epochs_run {n} but history has {len(h)} rows")
    elif not (isinstance(b, int) and 1 <= b <= n):
        bad.append(f"best_epoch {b} is outside 1..{n}")
    else:
        rows = [r.get("val_auroc") for r in h]
        if any(x is None or not math.isfinite(x) for x in rows):
            bad.append("a history row has no finite val_auroc")
        else:
            if abs(rows[b - 1] - au) > 1e-9 or abs(max(rows) - au) > 1e-9:
                bad.append("best_epoch / val.auroc are not the maximum of the history")
            first_best = int(np.argmax(rows)) + 1
            if first_best != b:
                bad.append(f"best_epoch {b} is not the first epoch with the best AUROC ({first_best})")
        stop = m.get("stop_reason")
        if stop == "early_stop" and n - b != PATIENCE:
            bad.append(f"early_stop but {n - b} epochs after the best (rule: {PATIENCE})")
        elif stop == "max_epochs" and (n != MAX_EPOCHS or n - b >= PATIENCE):
            bad.append(f"max_epochs but epochs_run {n}, {n - b} epochs after the best")
        elif stop not in ("early_stop", "max_epochs"):
            bad.append(f"stop_reason {stop!r}")
    secs = sum(r.get("seconds", 0.0) for r in h)
    if abs(secs / 3600.0 - m.get("train_gpu_hours", -1)) > 1e-6:
        bad.append("train_gpu_hours is not the sum of the epoch seconds")
    return [("FAIL", "; ".join(bad))] if bad else [("PASS", f"{n} epochs, best {b}, stop {m['stop_reason']}, AUROC {au:.4f}")]


def check_predictions(d):
    from sklearn.metrics import roc_auc_score

    m = load_json(Path(d) / "metrics.json")
    z = np.load(Path(d) / "val_predictions.npz")
    y, p = z["y_binary"].astype(int), z["prob"].astype(np.float64)
    bad = []
    if len(np.unique(z["master_index"])) != len(z["master_index"]):
        bad.append("a flight appears twice in the predictions")
    au = float(roc_auc_score(y, p))
    if abs(au - m["val"]["auroc"]) > 1e-6:
        bad.append(f"AUROC from the predictions {au:.6f} differs from metrics.json {m['val']['auroc']:.6f}")
    if int(y.size) != m["val"]["n"] or int(y.sum()) != m["val"]["n_positive"]:
        bad.append(f"n / n_positive differ: predictions {y.size}/{int(y.sum())}, metrics {m['val']['n']}/{m['val']['n_positive']}")
    return [("FAIL", "; ".join(bad))] if bad else [("PASS", f"AUROC recomputed {au:.4f} = metrics.json; n {y.size}, {int(y.sum())} before-flights")]


def val_ids(d):
    return sorted(int(i) for i in np.load(Path(d) / "val_predictions.npz")["master_index"])


def check_val_sets(root, store):
    """V5 over all runs. Returns a list of (status, text)."""
    from data import ngafid as ng

    out = []
    dev = {int(i) for i in store.dev}
    hold = {int(i) for i in store.holdout}
    for kind in KINDS:
        union, ok_kind = [], True
        for f in FOLDS:
            _, want = ng.fold_split(store.splits, kind, f)
            sets = {}
            for m in MODELS:
                d = Path(root) / run_id(m, kind, f)
                sets[m] = val_ids(d)
                if sets[m] != want:
                    out.append(("FAIL", f"{run_id(m, kind, f)}: the VAL flights differ from the splits file (got {len(sets[m])}, expected {len(want)})"))
                    ok_kind = False
                if set(sets[m]) & hold:
                    out.append(("FAIL", f"{run_id(m, kind, f)}: HOLDOUT flights in the predictions (R14)"))
                    ok_kind = False
            if sets["A0"] != sets["InceptionTime"]:
                out.append(("FAIL", f"{kind} fold {f}: A0 and InceptionTime have different VAL flights"))
                ok_kind = False
            union += want
        if len(union) != len(set(union)) or set(union) != dev:
            out.append(("FAIL", f"{kind}: the 4 VAL parts are not disjoint or are not DEV"))
            ok_kind = False
        if ok_kind:
            out.append(("PASS", f"{kind}: VAL flights = splits file for all 8 runs, same for both models, 4 parts disjoint and = DEV ({len(dev)} flights), no HOLDOUT"))
    return out


def parse_logs(logdir, rid):
    p = Path(logdir) / f"{rid}.log"
    if not p.is_file():
        return {"resumed": [], "problems": ["no log file"]}
    t = p.read_text(encoding="utf-8", errors="replace")
    res = [int(x) for x in re.findall(r"resumed after epoch (\d+)", t)]
    prob = [ln.strip()[:120] for ln in t.splitlines() if ("Traceback" in ln or "FAILED" in ln or ln.startswith("STOP") or "Error" in ln)]
    return {"resumed": res, "problems": prob}


def code_same(commit, repo=REPO_ROOT):
    """True when the training code at `commit` equals the working tree. None when the commit is unknown."""
    r = subprocess.run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=repo, capture_output=True)
    if r.returncode:
        return None
    r = subprocess.run(["git", "diff", "--quiet", commit, "--", *CODE_PATHS], cwd=repo)
    return r.returncode == 0


def read_commit_txt(d):
    t = (Path(d) / "commit.txt").read_text(encoding="utf-8")
    m, dm = re.search(r"commit:\s*([0-9a-f]{7,40})", t), re.search(r"dirty:\s*(\S+)", t)
    return (m.group(1) if m else None), (dm.group(1) if dm else None)


# ------------------------------------------------------------------------------------------------ run everything
def verify(root, repo=REPO_ROOT, store=None):
    from train.batch_sizes import batch_size_for

    results = {}  # run id -> list of (check, status, text)
    glob = []     # (check, status, text)
    for rid in table_ids():
        d = Path(root) / rid
        model = parse_id(rid)[0]
        rows = []
        f = check_files(d)
        rows += [("V1", s, t) for s, t in f]
        if f[0][0] == "PASS":
            for tag, fn in (("V2", lambda: check_config(d, rid, batch_size_for(model, repo))), ("V3", lambda: check_metrics(d)), ("V4", lambda: check_predictions(d))):
                try:
                    rows += [(tag, s, t) for s, t in fn()]
                except Exception as e:  # a broken file is a finding, not a crash
                    rows.append((tag, "FAIL", f"{type(e).__name__}: {e}"))
            lg = parse_logs(Path(root) / "_logs", rid)
            rows.append(("V6", "INFO" if not lg["problems"] else "FAIL",
                         ("resumed after epoch " + ", ".join(map(str, lg["resumed"])) if lg["resumed"] else "no resume (ran straight through)")
                         + ("; PROBLEM LINES: " + " | ".join(lg["problems"][:3]) if lg["problems"] else "")))
            c, dirty = read_commit_txt(d)
            same = code_same(c, repo) if c else None
            rows.append(("V7", {True: "PASS", False: "FAIL", None: "INFO"}[same],
                         f"run commit {str(c)[:9]} dirty={dirty}: training code " + {True: "equals the code now", False: "DIFFERS from the code now", None: "commit not in this repo"}[same]))
        results[rid] = rows
    if store is None:
        try:
            from data import ngafid as ng

            store = ng.NgafidStore()
        except Exception as e:
            glob.append(("V5", "FAIL", f"cannot open the NGAFID store: {type(e).__name__}: {e}"))
    if store is not None:
        try:
            glob += [("V5", s, t) for s, t in check_val_sets(root, store)]
        except Exception as e:
            glob.append(("V5", "FAIL", f"{type(e).__name__}: {e}"))
    return results, glob


def check_b1(root, repo=REPO_ROOT):
    import importlib.util

    spec = importlib.util.spec_from_file_location("make_b1", Path(repo) / "scripts" / "make_b1.py")
    mb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mb)
    runs, problems = mb.load_runs(root)
    if problems:
        return [("V8", "FAIL", "; ".join(problems))]
    try:
        from train.batch_sizes import batch_size_for

        bs = {m: batch_size_for(m, repo) for m in MODELS}
    except Exception:
        bs = None
    new = mb.render(runs, bs)
    have = (Path(repo) / "docs" / "results" / "B1.md").read_text(encoding="utf-8")
    return [("V8", "PASS" if new == have else "FAIL", "docs/results/B1.md equals a new render from the run files" if new == have else "docs/results/B1.md differs from a new render")]


def report(results, glob):
    L = ["# P3 verification (read only)", "", "Run by `python scripts/verify_p3.py`. PASS and FAIL are rules. INFO is a fact to read.", ""]
    nfail = sum(s == "FAIL" for rows in results.values() for _, s, _ in rows) + sum(s == "FAIL" for _, s, _ in glob)
    L += [f"**Result: {'ALL CHECKS PASS' if not nfail else str(nfail) + ' CHECK(S) FAIL'}**", "", "## Checks over all runs", ""]
    L += [f"- {c} {s}: {t}" for c, s, t in glob] + ["", "## Per run", ""]
    for rid, rows in results.items():
        L.append(f"### {rid}")
        L += [f"- {c} {s}: {t}" for c, s, t in rows]
        L.append("")
    resumed = [rid for rid, rows in results.items() if any(c == "V6" and "resumed" in t and not t.startswith("no resume") for c, _, t in rows)]
    L += ["## Summary", "", f"- Runs that were stopped and resumed: {len(resumed)}" + (f" ({', '.join(resumed)})" if resumed else ""),
          "- A resumed run restarts at its last finished epoch. The epoch order depends only on seed and epoch, so the recipe is the same. GPU arithmetic is not bit exact, so the last decimals can differ from a run without a stop.", ""]
    return "\n".join(L), nfail


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.runs_root)
    root = root if root.is_absolute() else REPO_ROOT / root
    results, glob = verify(root)
    glob += check_b1(root)
    text, nfail = report(results, glob)
    print(text)
    if not a.no_write:
        out = REPO_ROOT / "docs" / "results"
        out.mkdir(parents=True, exist_ok=True)
        (out / "P3_verify.md").write_text(text, encoding="utf-8")
        (out / "P3_verify.json").write_text(json.dumps({"failures": nfail, "global": glob, "runs": results}, indent=1) + "\n", encoding="utf-8")
        print(f"\nwrote docs/results/P3_verify.md and P3_verify.json")
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
