"""P11.2 to P11.4 (DEC-89): what docs/results.md is made of, shared by make_results.py and trace_results.py. Standard library only (R10).

A block of docs/results.md is one file docs/results/<id>.md, copied byte for byte. Its begin line names the source with its sha256, the run IDs that the numbers depend on, and the data files that they were computed from (each with its sha256).
A run ID is a folder runs/<id>/ with a metrics file, or a record file from RECORD_FILES when the run has no such file in git. Nothing here chooses, tunes or recomputes a result.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

RESULTS_DIR = "docs/results"
RESULTS_MD = "docs/results.md"
METRIC_FILES = ("metrics.json", "eval_metrics.json", "final.json", "attempt.json")
# Written by trace_results.py and claims.py into docs/results/. They are left out of the appendix of results.md (they are made after it).
APPENDIX_SKIP = ("P11_trace.json", "P11_claims.json")

ORDER = ["R0.1", "R1", "R2", "B1", "P3_verify", "E1", "E2", "E3", "PB_checks", "PB0", "PB1", "PB2", "PB3", "PB4",
         "P7_checks", "P7_runs", "ER1", "R8_1", "AU1", "G1", "P11_holdout"]

FOLD_RUNS = [f"A1x_d64_m1_lr1e-3_dev{k}_s0" for k in range(4)]
PB_RUNS = ["FstarN_ds02_s0", "FstarN_ds02_s1", "FstarN_ds02_s2", "A0N_ds02_s0", "A0N_ds02_s1", "A0N_ds02_s2", "C1_ds02_s0", "F1_ds02_s0", "F2_ds02_s0"]
P7_RUNS = ["GRL_l0.01_ds02_s0", "GRL_l0.1_ds02_s0", "GRL_l0.3_ds02_s0", "GRL_l1_ds02_s0", "GRL_l3_ds02_s0", "F4_ds02_s0", "REGN_ds02_s0"]
SUITE_RUNS = [f"A1x_d64_m1_{s}_lr1e-3_dev0_s0" for s in ("f5a", "f5b", "f5c", "f6", "f7a", "f7b", "f7c")]
CONTROL_RUNS = [f"A1x_d64_m1_{s}_lr1e-3_dev{k}_s0" for s in ("mononly", "oponly") for k in (0, 1)]

# Run IDs and data files that a block depends on and that its text does not name. Only files that are named in the records of the phases (DEC-88, the scans of 2026-12-21) are listed.
# Besides these, the record file docs/results/<id>.json of a block is always a data file of the block when it exists.
STATIC = {
    "R1": {"data": ["data/splits/ngafid_splits.json"]},
    "R2": {"data": ["docs/results/R2_1_loader.json"]},
    "PB4": {"runs": PB_RUNS, "data": ["docs/results/PB1.json"]},
    "ER1": {"runs": PB_RUNS[:3] + P7_RUNS},
    "R8_1": {"runs": SUITE_RUNS},
    "AU1": {"runs": FOLD_RUNS + CONTROL_RUNS + ["P8_oof"], "data": ["docs/results/P8_clean.json"]},
    "G1": {"runs": ["FstarN_ds02_s0", "P8_oof", "P9_issue"] + FOLD_RUNS,
           "data": ["docs/results/P9_conformal.json", "docs/results/P9_issue_scores.json", "grounding/calibration.json"]},
    "P11_holdout": {"runs": ["P10_Fstar_alldev_s0", "P10_A0_alldev_s0", "P11_holdout"],
                    "data": ["docs/results/P11_holdout_flights.csv", "weights/MANIFEST.json"]},
}

# A run ID without a metrics file in git: the record file that stands for it, and a text that the file must contain (None: it must exist).
RECORD_FILES = {
    "P8_oof": ("docs/results/P8_oof.json", None),
    "P9_issue": ("docs/results/P9_issue_scores.json", None),
    "C1_ds02_s0": ("docs/results/P6_representations.sha256", "C1_ds02_s0"),
    "P11_holdout": ("docs/results/P11_holdout.json", None),
}


class Stop(Exception):
    pass


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_text(p) -> str:
    return Path(p).read_text(encoding="utf-8").replace("\r\n", "\n")


def body_of(p) -> str:
    return read_text(p).rstrip("\n") + "\n"


def git_tracked(root):
    """The set of tracked paths (the index), or None when root is not a git repository."""
    try:
        out = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return {x for x in out.decode("utf-8").split("\0") if x}


def candidate_run_ids(root, tracked=None):
    """Names that count as run IDs when found in a text: folders of runs/ that are in git (or on disk when there is no git), and the keys of RECORD_FILES."""
    root = Path(root)
    names = set(RECORD_FILES)
    if tracked is not None:
        for p in tracked:
            parts = p.split("/")
            if len(parts) >= 3 and parts[0] == "runs":
                names.add(parts[1])
    else:
        rd = root / "runs"
        if rd.is_dir():
            names.update(d.name for d in rd.iterdir() if d.is_dir())
    return sorted(n for n in names if n and not n.startswith("_") and not n.endswith(".log"))


def find_runs(text, names):
    if not names:
        return []
    pat = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)) + r")(?![A-Za-z0-9_])")
    return sorted(set(pat.findall(text)))


def _walk_run_ids(obj, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "run_ids" and isinstance(v, list):
                out.update(x for x in v if isinstance(x, str))
            else:
                _walk_run_ids(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _walk_run_ids(v, out)


def dynamic_runs(block_id, root):
    root = Path(root)
    out = set()
    if block_id == "E1":
        p = root / RESULTS_DIR / "E1.json"
        if p.is_file():
            _walk_run_ids(json.loads(p.read_text(encoding="utf-8")), out)
    elif block_id == "E2":
        p = root / RESULTS_DIR / "E2.json"
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8")).get("models", {})
            for key, prefix in (("fstar", "FstarN_ds02_s"), ("a0", "A0N_ds02_s")):
                for s in d.get(key, {}).get("seeds", []):
                    out.add(f"{prefix}{s}")
    return sorted(out)


def block_deps(block_id, body, root, names):
    st = STATIC.get(block_id, {})
    runs = sorted(set(find_runs(body, names)) | set(st.get("runs", [])) | set(dynamic_runs(block_id, root)))
    data = list(st.get("data", []))
    sib = f"{RESULTS_DIR}/{block_id}.json"
    if (Path(root) / sib).is_file() and sib not in data:
        data.append(sib)
    return runs, data


def _resolve_record(root, run_id, tracked):
    rel, token = RECORD_FILES[run_id]
    if not (root / rel).is_file():
        return False, f"the record file {rel} is missing"
    if tracked is not None and rel not in tracked:
        return False, f"the record file {rel} is not in git"
    if token is not None and token not in (root / rel).read_text(encoding="utf-8", errors="replace"):
        return False, f"the record file {rel} does not contain {token!r}"
    return True, rel


def resolve_run(root, run_id, tracked):
    """(True, 'where') if the run ID has a metrics file in git, or a record file in git (RECORD_FILES, tried first); else (False, 'why')."""
    root = Path(root)
    why_rec = None
    if run_id in RECORD_FILES:
        ok, w = _resolve_record(root, run_id, tracked)
        if ok:
            return True, w
        why_rec = w
    for f in METRIC_FILES:
        rel = f"runs/{run_id}/{f}"
        if (root / rel).is_file():
            if tracked is not None and rel not in tracked:
                return False, f"{rel} exists but is not in git" + (f"; {why_rec}" if why_rec else "")
            return True, rel
    if why_rec:
        return False, why_rec
    return False, f"no metrics file in runs/{run_id}/ ({', '.join(METRIC_FILES)}) and no record file"


# ---- the block markers ----
BEGIN = re.compile(r"^<!-- begin block \| (.*) -->$")
END = re.compile(r"^<!-- end block \| id=(\S+) -->$")


def begin_line(block_id, source, sha, runs, data):
    d = ";".join(f"{p}:{s}" for p, s in data) if data else "-"
    return f"<!-- begin block | id={block_id} | source={source} | sha256={sha} | runs={','.join(runs) if runs else '-'} | data={d} -->"


def end_line(block_id):
    return f"<!-- end block | id={block_id} -->"


def parse_begin(line):
    m = BEGIN.match(line)
    if not m:
        return None
    kv = {}
    for part in m.group(1).split(" | "):
        k, _, v = part.partition("=")
        kv[k] = v
    runs = [] if kv.get("runs", "-") == "-" else kv["runs"].split(",")
    data = []
    if kv.get("data", "-") != "-":
        for item in kv["data"].split(";"):
            p, _, s = item.rpartition(":")
            data.append((p, s))
    return {"id": kv.get("id"), "source": kv.get("source"), "sha256": kv.get("sha256"), "runs": runs, "data": data}


def parse_blocks(text):
    """[(info, body)] in file order. Raises Stop on a broken structure."""
    lines = text.split("\n")
    blocks, i = [], 0
    while i < len(lines):
        info = parse_begin(lines[i])
        if info is None:
            if lines[i].startswith("<!-- begin block"):
                raise Stop(f"line {i + 1}: a begin line that cannot be read.")
            i += 1
            continue
        j = i + 1
        while j < len(lines) and not lines[j].startswith("<!-- end block"):
            if lines[j].startswith("<!-- begin block"):
                raise Stop(f"block {info['id']}: a new begin line before its end line (line {j + 1}).")
            j += 1
        if j >= len(lines):
            raise Stop(f"block {info['id']}: no end line.")
        m = END.match(lines[j])
        if not m or m.group(1) != info["id"]:
            raise Stop(f"block {info['id']}: the end line (line {j + 1}) does not name it.")
        blocks.append((info, "\n".join(lines[i + 1:j]) + "\n"))
        i = j + 1
    return blocks


# ---- reading the tables of a block ----
def tables(body):
    """[(section heading, header cells, [row cells])]"""
    lines = body.split("\n")
    out, heading, i = [], "", 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("#"):
            heading = ln.lstrip("#").strip()
        if ln.startswith("|") and i + 1 < len(lines) and re.match(r"^\|\s*:?-{2,}", lines[i + 1]):
            hdr = _cells(ln)
            j, rows = i + 2, []
            while j < len(lines) and lines[j].startswith("|"):
                rows.append(_cells(lines[j]))
                j += 1
            out.append((heading, hdr, rows))
            i = j
            continue
        i += 1
    return out


def _cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def num_match(printed, actual):
    """True if the printed number is the actual number rounded to the printed decimals."""
    if actual is None or isinstance(actual, bool):
        return False
    s = printed.strip().replace("\u2212", "-")
    if not re.fullmatch(r"[+-]?\d+(\.\d+)?", s):
        return False
    dec = len(s.split(".")[1]) if "." in s else 0
    return abs(float(s) - float(actual)) <= 0.5 * 10 ** (-dec) + 1e-9


def jget(root, run_id, fname, *keys):
    """(value, None) or (None, 'why')"""
    p = Path(root) / "runs" / run_id / fname
    if not p.is_file():
        return None, f"runs/{run_id}/{fname} is missing"
    try:
        v = json.loads(p.read_text(encoding="utf-8"))
    except ValueError as e:
        return None, f"runs/{run_id}/{fname} is not JSON ({e})"
    for k in keys:
        if not isinstance(v, dict) or k not in v:
            return None, f"runs/{run_id}/{fname} has no key {'.'.join(keys)}"
        v = v[k]
    return v, None


def _cmp(root, res, label, run_id, fname, keys, printed, kind):
    """kind: 'int' or a number of decimals as 'f'. Appends (status, text) to res."""
    val, why = jget(root, run_id, fname, *keys)
    if why:
        res.append(("unchecked", f"{label}: {why}"))
        return
    if kind == "int":
        ok = printed.strip().isdigit() and int(printed) == val
    else:
        ok = num_match(printed, val)
    res.append(("ok" if ok else "fail", f"{label}: printed {printed}, runs/{run_id}/{fname} {'.'.join(keys)} = {val}"))


E1_ROWS = {
    "A0": "A0_dev{k}_s0", "A1": "A1x_d64_m1_lr1e-3_dev{k}_s0", "A1p": "A1px_d64_m1_lr1e-3_dev{k}_s0",
    "A2": "A2x_d64_w512_m1_lr1e-3_dev{k}_s0", "A3": "A3x_d64_w512_m1_lr1e-3_dev{k}_s0", "F*": "A1x_d64_m1_lr1e-3_dev{k}_s0",
}


def value_checks(block_id, body, root):
    """Numbers that sit in a table row of one run are read again from that run's file. Returns [(status, text)]; status ok, fail or unchecked.
    Only these tables are read again (DEC-89 (e)): B1 runs, E1 seeds and folds, E2 per seed, P7 runs (epochs), PB0 (parameters). All other numbers are traced to a block, its run IDs and its data files."""
    res = []
    for heading, hdr, rows in tables(body):
        if block_id == "B1" and heading == "Runs" and hdr[:1] == ["Run"]:
            for r in rows:
                if len(r) >= 5:
                    run = r[0]
                    _cmp(root, res, f"B1 {run} best epoch", run, "metrics.json", ("best_epoch",), r[1], "int")
                    _cmp(root, res, f"B1 {run} epochs", run, "metrics.json", ("epochs_run",), r[2], "int")
                    _cmp(root, res, f"B1 {run} AUROC", run, "metrics.json", ("val", "auroc"), r[4], "f")
        elif block_id == "E1" and heading.startswith("F* seeds on DEV fold 0") and hdr[:3] == ["Seed", "run", "AUROC"]:
            for r in rows:
                if len(r) >= 5:
                    run = r[1]
                    _cmp(root, res, f"E1 {run} AUROC", run, "metrics.json", ("val", "auroc"), r[2], "f")
                    _cmp(root, res, f"E1 {run} balanced accuracy", run, "metrics.json", ("val", "balanced_accuracy"), r[3], "f")
                    _cmp(root, res, f"E1 {run} F1", run, "metrics.json", ("val", "f1"), r[4], "f")
        elif block_id == "E1" and heading == "AUROC by DEV fold" and hdr[:1] == ["Model"]:
            for r in rows:
                pat = E1_ROWS.get(r[0])
                if pat is None:
                    continue
                for k, cell in enumerate(r[1:5]):
                    if cell in ("-", ""):
                        continue
                    run = pat.format(k=k)
                    _cmp(root, res, f"E1 {r[0]} fold {k} AUROC", run, "metrics.json", ("val", "auroc"), cell, "f")
        elif block_id == "E2" and heading == "Per seed" and hdr[:1] == ["Seed"]:
            for r in rows:
                if len(r) >= 6 and r[0].isdigit():
                    s = r[0]
                    f_run, a_run = f"FstarN_ds02_s{s}", f"A0N_ds02_s{s}"
                    _cmp(root, res, f"E2 seed {s} F*-N EVAL RMSE", f_run, "eval_metrics.json", ("eval", "rmse"), r[1], "f")
                    _cmp(root, res, f"E2 seed {s} A0-N EVAL RMSE", a_run, "eval_metrics.json", ("eval", "rmse"), r[2], "f")
                    _cmp(root, res, f"E2 seed {s} F*-N NASA", f_run, "eval_metrics.json", ("eval", "nasa_score"), r[4], "f")
                    _cmp(root, res, f"E2 seed {s} A0-N NASA", a_run, "eval_metrics.json", ("eval", "nasa_score"), r[5], "f")
        elif block_id == "P7_runs" and hdr[:1] == ["Run"] and "Epochs" in hdr and "Best epoch" in hdr:
            ie, ib = hdr.index("Epochs"), hdr.index("Best epoch")
            for r in rows:
                run = r[0]
                _cmp(root, res, f"P7 {run} epochs", run, "metrics.json", ("epochs_run",), r[ie], "int")
                _cmp(root, res, f"P7 {run} best epoch", run, "metrics.json", ("best_epoch",), r[ib], "int")
        elif block_id == "PB0" and hdr[:2] == ["Model", "Kind"]:
            ip = hdr.index("Params")
            for r in rows:
                if (Path(root) / "runs" / r[0] / "metrics.json").is_file():
                    _cmp(root, res, f"PB0 {r[0]} parameters", r[0], "metrics.json", ("n_params",), r[ip], "int")
    return res
