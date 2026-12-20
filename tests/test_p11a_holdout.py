"""P11.1 (DEC-88): scripts/p11_holdout.py on made-up flights and toy models. The real F* and A0 and the real flights are used only by --check and --dry-run on the laptop.
What is tested: the statistics against separate brute-force code, the cache and the resume, the one-time guard, the order (attempt record before the HOLDOUT is opened),
the files that are written, and the refusals."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import p10c_toy as T  # noqa: E402
import p11_holdout as ph  # noqa: E402
import p8c_rig as rig  # noqa: E402
from p8e_rig import C, TH  # noqa: E402

from audit import p8_flights as pf  # noqa: E402
from audit import p8_model as pmod  # noqa: E402

NOLOG = lambda *a, **k: None  # noqa: E731
CAL = {"alpha": 0.1, "lac_qhat": 0.868, "aps_qhat": 0.9907, "u_seed": 0, "randomized": True, "dev_coverage": {"lac_binary": 0.8993, "aps_issue": 0.896}}
FP = {k: "a" * 64 for k in ph.FP_KEYS}


class NoR(nn.Module):
    """A model whose output has no R (the stand-in for what A0 may do)."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, inputs):
        out = self.inner(inputs)
        return {k: v for k, v in out.items() if k != "R"}


class Counting(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.calls = 0

    def forward(self, inputs):
        self.calls += 1
        return self.inner(inputs)


def make_world(n=120, n_points=32, count=False, ids=None):
    names, grp = T.load_channels()
    groups = {g: torch.tensor(ix, dtype=torch.long) for g, ix in grp.items()}
    ids = [1000 + i for i in range(n)] if ids is None else [int(i) for i in ids]
    mean, std = T.default_stats()
    fstar, a0 = T.make_toy(seed=0), NoR(T.make_toy(seed=1))
    if count:
        fstar, a0 = Counting(fstar), Counting(a0)
    for m in (fstar, a0):
        for p in m.parameters():
            p.requires_grad_(False)
        m.eval()
    cols = {k: names.index(k) for k in pf.NEEDED}
    return ph.World(ids=ids, ds=rig.FakeDS(ids), models={"Fstar": fstar, "A0": a0}, weights_sha={"Fstar": "f" * 64, "A0": "0" * 64}, groups=groups, device=torch.device("cpu"),
                    load_raw=lambda mi: T.synth_flight(seed=int(mi), t=480 + (int(mi) % 5) * 10), cols=cols, mean={k: float(mean[cols[k]]) for k in cols}, std={k: float(std[cols[k]]) for k in cols},
                    label_of=lambda mi: int(mi) % 2, sigma_oat=5.0, sigma_dur=12.0, n_points=n_points)


@pytest.fixture(scope="module")
def stage_a_result(tmp_path_factory):
    w = make_world()
    d = tmp_path_factory.mktemp("run")
    arr = ph.stage_a(w, d, NOLOG)
    return w, d, arr


# ------------------------------------------------------------------------------------------------ statistics
def test_wilson_matches_known_values():
    lo, hi = ph.wilson(50, 100)
    assert (round(lo, 4), round(hi, 4)) == (0.4038, 0.5962)
    lo, hi = ph.wilson(0, 20)
    assert lo == 0.0 and 0.15 < hi < 0.17
    assert np.isnan(ph.wilson(0, 0)[0])


def test_forward_arrays_equals_the_p8_pass_and_works_without_R(stage_a_result):
    w, _, arr = stage_a_result
    ref = pmod.forward_all(w.models["Fstar"], w.ds, w.groups, w.device, 16, "fp32", 0)
    f = arr["Fstar_fp32"]
    for k in ("R", "logit", "prob", "issue_logits", "y_binary", "y_class", "master_index"):
        assert np.array_equal(f[k], ref[k]), k
    assert "R" not in arr["A0_fp32"]
    assert arr["A0_fp32"]["issue_logits"].shape == (len(w.ids), 19)


def test_e1_equals_a_separate_computation(stage_a_result):
    from sklearn.metrics import roc_auc_score

    _, _, arr = stage_a_result
    rec, _ = ph.compute(arr, C, TH, CAL, 5.0, 12.0)
    f = arr["Fstar_fp32"]
    y, p = f["y_binary"], f["prob"]
    assert rec["e1"]["Fstar"]["fp32"]["auroc"] == pytest.approx(roc_auc_score(y, p), abs=1e-12)
    pred = p >= 0.5
    tpr, tnr = pred[y == 1].mean(), (~pred[y == 0]).mean()
    assert rec["e1"]["Fstar"]["fp32"]["balanced_accuracy"] == pytest.approx((tpr + tnr) / 2, abs=1e-12)
    top = f["issue_logits"][y == 1].argmax(axis=1) + 1
    assert rec["e1"]["Fstar"]["fp32"]["issue_accuracy"] == pytest.approx((top == f["y_class"][y == 1]).mean(), abs=1e-12)
    d = rec["e1_difference_fstar_minus_a0_fp32"]["auroc"]
    assert d == pytest.approx(rec["e1"]["Fstar"]["fp32"]["auroc"] - rec["e1"]["A0"]["fp32"]["auroc"], abs=1e-12)
    assert rec["data"]["n_flights"] == 120 and rec["data"]["n_before"] == 60


def crafted(arr, seed=5):
    """The arrays of stage A with F* probabilities and issue logits that are spread out, so that the sets are neither always right nor always full."""
    rng = np.random.default_rng(seed)
    n = arr["ids"].size
    f = dict(arr["Fstar_fp32"])
    f["logit"] = rng.normal(0.0, 3.0, n).astype(np.float32)
    f["prob"] = (1.0 / (1.0 + np.exp(-f["logit"].astype(np.float64)))).astype(np.float32)
    f["issue_logits"] = rng.normal(0.0, 2.0, (n, 19)).astype(np.float32)
    out = dict(arr)
    out["Fstar_fp32"] = f
    return out


def test_conformal_coverage_equals_brute_force(stage_a_result):
    _, _, arr = stage_a_result
    arr = crafted(arr)
    rec, _ = ph.compute(arr, C, TH, CAL, 5.0, 12.0)
    f = arr["Fstar_fp32"]
    assert 0.2 < rec["conformal"]["lac_binary"]["coverage"] < 0.99 and 0.0 < rec["conformal"]["lac_binary"]["both_classes_rate"] < 1.0
    assert 0.1 < rec["conformal"]["aps_issue"]["coverage"] < 0.99 and 1.0 < rec["conformal"]["aps_issue"]["mean_size"] < 19.0
    y, p1, ids = f["y_binary"], f["prob"].astype(np.float64), f["master_index"]
    hit = [(1.0 - (p1[i] if y[i] == 1 else 1.0 - p1[i])) <= CAL["lac_qhat"] for i in range(y.size)]
    assert rec["conformal"]["lac_binary"]["coverage"] == pytest.approx(np.mean(hit), abs=1e-12)
    from grounding import conformal as cf

    cover, sizes = [], []
    for i in np.flatnonzero(y == 1):
        pr = cf.softmax(f["issue_logits"][i])
        u = cf.u_from_key(int(ids[i]), 0)
        order = sorted(range(19), key=lambda c: (-pr[c], c))
        before, inc = 0.0, set()
        for c in order:
            if before + u * pr[c] <= CAL["aps_qhat"]:
                inc.add(c)
            before += pr[c]
        cover.append((int(f["y_class"][i]) - 1) in inc)
        sizes.append(len(inc))
    assert rec["conformal"]["aps_issue"]["coverage"] == pytest.approx(np.mean(cover), abs=1e-12)
    assert rec["conformal"]["aps_issue"]["mean_size"] == pytest.approx(np.mean(sizes), abs=1e-12)
    c = rec["conformal"]["lac_binary"]
    assert c["group_average_coverage"] == c["coverage"]
    assert c["wilson95"][0] < c["coverage"] <= c["wilson95"][1]


def test_audit_uses_the_locked_code_and_counts_every_flight(stage_a_result):
    _, _, arr = stage_a_result
    rec, rows = ph.compute(arr, C, TH, CAL, 5.0, 12.0)
    a = rec["audit"]
    assert a["binary_task"]["audited"] is True and a["binary_task"]["stats"]["n_before"] == 60
    sc = a["status_counts"]
    for g in (sc["all"], sc["by_label"]["before"], sc["by_label"]["after"], sc["by_flag"]["flagged"], sc["by_flag"]["not_flagged"]):
        assert sum(g[k] for k in ph.STATUS_ORDER) == g["n"]
    assert sc["all"]["n"] == 120 and sc["by_label"]["before"]["n"] == 60
    assert sc["by_flag"]["flagged"]["n"] + sc["by_flag"]["not_flagged"]["n"] == 120
    assert len(rows["status"]) == 120 and set(rows["status"]) <= set(ph.STATUS_ORDER)
    json.dumps(rec)  # the record is plain JSON


def test_compute_reads_and_writes_no_file(stage_a_result, monkeypatch):
    _, _, arr = stage_a_result

    def boom(*a, **k):
        raise AssertionError("stage B touched a file")

    monkeypatch.setattr(Path, "write_text", boom)
    monkeypatch.setattr(Path, "read_text", boom)
    monkeypatch.setattr(Path, "open", boom)
    ph.compute(arr, C, TH, CAL, 5.0, 12.0)


def test_stage_b_refuses_flights_that_do_not_match(stage_a_result):
    _, _, arr = stage_a_result
    bad = dict(arr)
    bad["A0_fp32"] = dict(arr["A0_fp32"])
    bad["A0_fp32"]["master_index"] = arr["A0_fp32"]["master_index"][::-1].copy()
    with pytest.raises(RuntimeError):
        ph.compute(bad, C, TH, CAL, 5.0, 12.0)


# ------------------------------------------------------------------------------------------------ cache and resume
def test_a_second_stage_a_uses_the_caches_and_gives_the_same_arrays(tmp_path):
    w = make_world(n=60, count=True)
    arr1 = ph.stage_a(w, tmp_path, NOLOG)
    calls = (w.models["Fstar"].calls, w.models["A0"].calls)
    assert calls[0] > 0 and calls[1] > 0
    arr2 = ph.stage_a(w, tmp_path, NOLOG)
    assert (w.models["Fstar"].calls, w.models["A0"].calls) == calls  # no model call at all: forward passes, DTW and attribution come from the files
    assert np.array_equal(arr1["m"], arr2["m"]) and np.array_equal(arr1["Fstar_fp32"]["prob"], arr2["Fstar_fp32"]["prob"])


def test_a_cache_of_other_flights_or_other_weights_stops_the_run(tmp_path):
    w = make_world(n=60)
    ph.stage_a(w, tmp_path, NOLOG)
    w2 = make_world(n=60)
    w2.weights_sha["Fstar"] = "e" * 64
    with pytest.raises(RuntimeError):
        ph.stage_a(w2, tmp_path, NOLOG)
    w3 = make_world(n=62)
    with pytest.raises(RuntimeError):
        ph.stage_a(w3, tmp_path, NOLOG)
    assert (tmp_path / "ig_m.npz").is_file()  # nothing was deleted


def test_stage_a_computes_the_attribution_of_every_flight_with_the_locked_rule(stage_a_result):
    w, d, arr = stage_a_result
    assert arr["ig"] == {"rule": "gauss_legendre", "nodes": 64}
    assert arr["m"].shape == (120,) and np.isfinite(arr["m"]).all() and ((arr["m"] >= 0) & (arr["m"] <= 1)).all()
    f = dict(np.load(d / "ig_m.npz"))
    assert f["ids"].tolist() == w.ids


# ------------------------------------------------------------------------------------------------ the one-time guard
def test_attempt_record_is_written_once_and_a_second_call_resumes(tmp_path):
    rec, resumed = ph.begin_attempt(tmp_path, FP, log=NOLOG)
    assert resumed is False and (tmp_path / ph.RUN_DIR / ph.ATTEMPT).is_file()
    rec2, resumed2 = ph.begin_attempt(tmp_path, FP, log=NOLOG)
    assert resumed2 is True and rec2["started_utc"] == rec["started_utc"]


@pytest.mark.parametrize("key", [k for k in ph.FP_KEYS if k != "script_sha256"])
def test_a_changed_file_other_than_the_script_stops_the_resume_even_with_the_flag(tmp_path, key):
    ph.begin_attempt(tmp_path, FP, log=NOLOG)
    fp2 = {**FP, key: "b" * 64}
    for flag in (False, True):
        with pytest.raises(ph.Stop, match=key):
            ph.begin_attempt(tmp_path, fp2, resume_after_fix=flag, log=NOLOG)


def test_a_script_and_a_weights_change_together_stop_even_with_the_flag(tmp_path):
    ph.begin_attempt(tmp_path, FP, log=NOLOG)
    with pytest.raises(ph.Stop):
        ph.begin_attempt(tmp_path, {**FP, "script_sha256": "c" * 64, "weights_fstar_sha256": "d" * 64}, resume_after_fix=True, log=NOLOG)


def test_only_the_script_may_change_and_only_with_the_flag_and_it_is_recorded(tmp_path):
    ph.begin_attempt(tmp_path, FP, log=NOLOG)
    fp2 = {**FP, "script_sha256": "c" * 64}
    with pytest.raises(ph.Stop):
        ph.begin_attempt(tmp_path, fp2, resume_after_fix=False, log=NOLOG)
    rec, resumed = ph.begin_attempt(tmp_path, fp2, resume_after_fix=True, log=NOLOG)
    assert resumed and rec["script_changes"][0]["script_sha256"] == ["a" * 64, "c" * 64]
    rec3, _ = ph.begin_attempt(tmp_path, fp2, log=NOLOG)  # the new script is now the one of the record
    assert len(rec3["script_changes"]) == 1


def test_a_result_makes_every_further_run_stop(tmp_path):
    (tmp_path / "docs/results").mkdir(parents=True)
    (tmp_path / ph.OUT_JSON).write_text("{}")
    with pytest.raises(ph.Stop, match="FB11.1"):
        ph.begin_attempt(tmp_path, FP, log=NOLOG)
    assert not (tmp_path / ph.RUN_DIR / ph.ATTEMPT).exists()


def test_run_needs_the_flag_the_dry_run_and_writes_the_attempt_before_the_holdout_is_opened():
    src = (ROOT / "scripts" / "p11_holdout.py").read_text(encoding="utf-8")
    assert src.count("holdout_ok=True") == 0  # the switch is passed as a value, in one place only
    run = src[src.index("def cmd_run"):src.index("def main")]
    assert run.index("open_holdout_once") < run.index("precheck(") < run.index("dry_run.json") < run.index("begin_attempt(") < run.index("real_world(root, hold, True")
    assert src.count("real_world(root, hold, True") == 1 and src.count("real_world(root, ids, False") == 1
    dry = src[src.index("def cmd_dry_run"):src.index("def cmd_run")]
    assert "begin_attempt" not in dry and "OUT_JSON" not in dry


def test_main_refuses_without_the_flag(tmp_path, capsys):
    assert ph.main(["--run", "--root", str(tmp_path)]) == 2
    assert "--open-holdout-once" in capsys.readouterr().err
    assert not (tmp_path / ph.RUN_DIR).exists()


# ------------------------------------------------------------------------------------------------ the datasets of the repository
class FakeStore:
    holdout = frozenset({7, 8})
    dev = (1, 2, 3)
    channels = ["a"]


def test_the_dry_run_refuses_a_holdout_flight(monkeypatch):
    from data import ngafid as ng

    monkeypatch.setattr(ng, "NgafidStore", lambda *a, **k: FakeStore())
    with pytest.raises(PermissionError, match="HOLDOUT"):
        ph.real_world(ROOT, [1, 7], False, torch.device("cpu"), NOLOG)


def test_the_real_run_refuses_a_dev_flight(monkeypatch):
    from data import ngafid as ng

    monkeypatch.setattr(ng, "NgafidStore", lambda *a, **k: FakeStore())
    with pytest.raises(ph.Stop, match="not HOLDOUT"):
        ph.real_world(ROOT, [7, 1], True, torch.device("cpu"), NOLOG)


# ------------------------------------------------------------------------------------------------ the records
def test_real_results_are_written_json_last_and_never_again(stage_a_result, tmp_path):
    _, _, arr = stage_a_result
    rec, rows = ph.compute(arr, C, TH, CAL, 5.0, 12.0)
    meta = {"mode": "holdout", "utc": "2026-12-06T00:00:00Z", "device": "cpu", "fingerprint": FP}
    paths = ph.write_results(tmp_path, rec, rows, meta, "holdout")
    assert [p.name for p in paths] == ["P11_holdout.md", "P11_holdout_flights.csv", "P11_holdout.json"]
    assert all(p.is_file() for p in paths)
    d = json.loads(paths[2].read_text())
    assert d["mode"] == "holdout" and d["decision"] == "DEC-88" and d["data"]["n_flights"] == 120
    md = paths[0].read_text()
    assert "DRY RUN" not in md and "Wilson" in md and "One seed" in md and "## 4. Clean audit" in md
    lines = paths[1].read_text().strip().splitlines()
    assert len(lines) == 121 and lines[0].startswith("master_index,fold,y_binary")
    with pytest.raises(ph.Stop):
        ph.write_results(tmp_path, rec, rows, meta, "holdout")


def test_a_dry_run_never_writes_to_docs_results(stage_a_result, tmp_path):
    _, _, arr = stage_a_result
    rec, rows = ph.compute(arr, C, TH, CAL, 5.0, 12.0)
    meta = {"mode": "dry_run", "utc": "x", "device": "cpu", "fingerprint": FP}
    paths = ph.write_results(tmp_path, rec, rows, meta, "dry_run")
    assert all(ph.DRY_DIR in str(p) for p in paths) and not (tmp_path / "docs").exists()
    assert paths[0].read_text().startswith("# DRY RUN. NOT A RESULT.")
    assert "NOT A RESULT" in ph.summary_text(rec, "dry_run") and "NOT A RESULT" not in ph.summary_text(rec, "holdout")


def test_the_summary_and_the_table_state_the_numbers_without_a_verdict(stage_a_result):
    _, _, arr = stage_a_result
    rec, _ = ph.compute(arr, C, TH, CAL, 5.0, 12.0, ref=ph.dev_reference(ROOT))
    s = ph.summary_text(rec, "holdout")
    for word in ("AUROC", "flag sets", "issue sets", "class audit", "flight statuses"):
        assert word in s
    for word in ("better", "worse", "passes", "fails", "success", "disappoint"):
        assert word not in s.lower()


# ------------------------------------------------------------------------------------------------ the checks that read no flight
def make_root(tmp_path):
    root, model, _, _ = T.make_root(tmp_path)
    shutil.copy(ROOT / "weights" / "fstar_alldev_s0.pt", root / "weights" / "fstar_alldev_s0.pt") if False else None
    shutil.copy(root / "weights" / "fstar_alldev_s0.pt", root / "weights" / "a0_alldev_s0.pt")
    man = json.loads((root / "weights/MANIFEST.json").read_text())
    man["models"]["A0"] = {"file": "weights/a0_alldev_s0.pt", "sha256": ph.sha256_file(root / "weights/a0_alldev_s0.pt"), "n_params": model.n_params}
    (root / "weights/MANIFEST.json").write_text(json.dumps(man))
    (root / "data/splits").mkdir(parents=True, exist_ok=True)
    (root / "data/splits/ngafid_splits.json").write_text(json.dumps({"dev": [1, 2], "holdout": [7, 8]}))
    lines = [f"{ph.sha256_file(root / ph.THRESHOLDS)}  {ph.THRESHOLDS}\n"]
    (root / "locks").mkdir()
    (root / "locks/P8a.sha256").write_text("".join(lines))
    return root


class CheckStore:
    holdout = frozenset({7, 8})
    dev = (1, 2)

    def __init__(self, cache_dir):
        self.cache_dir = cache_dir


@pytest.fixture()
def checked_root(tmp_path, monkeypatch):
    from data import ngafid as ng

    root = make_root(tmp_path)
    cache = tmp_path / "cache"
    cache.mkdir()
    for mi in (7, 8):
        ng.cache_path(mi, cache).write_bytes(b"x")
    monkeypatch.setattr(ng, "NgafidStore", lambda *a, **k: CheckStore(cache))
    return root


def test_precheck_passes_on_consistent_files_and_opens_no_flight(checked_root, monkeypatch):
    from data import ngafid as ng

    monkeypatch.setattr(ng.NgafidStore, "load", lambda *a, **k: (_ for _ in ()).throw(AssertionError("a flight was read")), raising=False)
    info = ph.precheck(checked_root, NOLOG, load_models=False)
    assert info["n_holdout"] == 2 and info["lock_status"][ph.MANIFEST] == "unlisted" and info["thresholds_lock"]["locked_in"] == "locks/P8a.sha256"


def test_precheck_stops_on_each_broken_input(checked_root):
    root = checked_root
    (root / ph.THRESHOLDS).write_text((root / ph.THRESHOLDS).read_text() + "\n# changed\n")
    with pytest.raises(Exception, match="changed since the lock|another hash"):
        ph.precheck(root, NOLOG, load_models=False)


def test_precheck_stops_on_weights_that_differ_from_the_manifest(checked_root):
    (checked_root / "weights/a0_alldev_s0.pt").write_bytes(b"tampered")
    with pytest.raises(ph.Stop, match="differs from"):
        ph.precheck(checked_root, NOLOG, load_models=False)


def test_precheck_stops_when_a_result_exists_and_is_content_with_partial_files(checked_root):
    (checked_root / "docs/results").mkdir(parents=True, exist_ok=True)
    (checked_root / ph.OUT_MD).write_text("left over of a cut-off write")
    ph.precheck(checked_root, NOLOG, load_models=False)  # a left-over md or csv does not block the finish of the run
    (checked_root / ph.OUT_JSON).write_text("{}")
    with pytest.raises(ph.Stop, match="evaluated already"):
        ph.precheck(checked_root, NOLOG, load_models=False)


def test_precheck_stops_when_a_holdout_cache_file_is_missing(checked_root, tmp_path):
    from data import ngafid as ng

    next(Path(tmp_path / "cache").iterdir()).unlink()
    with pytest.raises(ph.Stop, match="cache files of HOLDOUT flights are missing"):
        ph.precheck(checked_root, NOLOG, load_models=False)


def test_precheck_stops_when_the_calibration_is_not_the_randomized_one(checked_root):
    p = checked_root / ph.CALIBRATION
    d = json.loads(p.read_text())
    d["ngafid"]["aps_issue"]["randomized"] = False
    p.write_text(json.dumps(d))
    with pytest.raises(ph.Stop, match="randomized"):
        ph.precheck(checked_root, NOLOG, load_models=False)


# ------------------------------------------------------------------------------------------------ added after the first planted-bug round
def test_the_audit_equals_the_locked_code_called_directly(stage_a_result):
    from audit import p8e_core as core

    _, _, arr = stage_a_result
    rec, _ = ph.compute(arr, C, TH, CAL, 5.0, 12.0)
    f = arr["Fstar_fp32"]
    fd = core.make_fold(0, f["master_index"], f["y_binary"], f["y_class"], f["prob"], f["R"], arr["m"], arr["rel"], arr["table"], arr["dtw"])
    ref, stt = core.audit_fold(fd, C, TH, 5.0, 12.0, seed=0, log=NOLOG)
    assert json.dumps(rec["audit"]["binary_task"], sort_keys=True, default=float) == json.dumps(ref["binary_task"], sort_keys=True, default=float)
    assert json.dumps(rec["audit"]["classes"], sort_keys=True, default=float) == json.dumps(ref["classes"], sort_keys=True, default=float)
    assert rec["audit"]["status_counts"]["all"] == core.count_statuses(stt)


def test_a0_numbers_come_from_the_a0_pass_and_the_bf16_pass_is_a_different_pass(stage_a_result):
    from sklearn.metrics import roc_auc_score

    _, _, arr = stage_a_result
    rec, _ = ph.compute(arr, C, TH, CAL, 5.0, 12.0)
    a = arr["A0_fp32"]
    assert rec["e1"]["A0"]["fp32"]["auroc"] == pytest.approx(roc_auc_score(a["y_binary"], a["prob"]), abs=1e-12)
    b = arr["A0_bf16"]
    assert rec["e1"]["A0"]["bf16"]["auroc"] == pytest.approx(roc_auc_score(b["y_binary"], b["prob"]), abs=1e-12)
    assert not np.array_equal(arr["Fstar_fp32"]["logit"], arr["Fstar_bf16"]["logit"])
    flips = int(((arr["Fstar_fp32"]["prob"] >= 0.5) != (arr["Fstar_bf16"]["prob"] >= 0.5)).sum())
    assert rec["fstar_flag_changes_fp32_to_bf16"] == flips


def test_a_cache_of_the_a0_weights_is_not_used_for_other_a0_weights(tmp_path):
    w = make_world(n=60)
    ph.stage_a(w, tmp_path, NOLOG)
    w2 = make_world(n=60)
    w2.weights_sha["A0"] = "9" * 64
    with pytest.raises(RuntimeError):
        ph.stage_a(w2, tmp_path, NOLOG)


def test_the_flight_csv_has_the_attribution_and_the_status_of_each_flight(stage_a_result, tmp_path):
    import csv

    _, _, arr = stage_a_result
    rec, rows = ph.compute(arr, C, TH, CAL, 5.0, 12.0)
    meta = {"mode": "holdout", "utc": "x", "device": "cpu", "fingerprint": FP}
    paths = ph.write_results(tmp_path, rec, rows, meta, "holdout")
    got = list(csv.DictReader(open(paths[1])))
    by_id = {int(r["master_index"]): r for r in got}
    f = arr["Fstar_fp32"]
    for i, mi in enumerate(arr["ids"].tolist()):
        r = by_id[mi]
        assert float(r["m"]) == pytest.approx(float(arr["m"][i]), rel=1e-6) and float(r["prob"]) == pytest.approx(float(f["prob"][i]), rel=1e-6)
        assert int(r["y_binary"]) == int(f["y_binary"][i]) and int(r["y_class"]) == int(f["y_class"][i]) and r["status"] in ph.STATUS_ORDER


def test_cmd_run_goes_through_its_gates_in_order(tmp_path, monkeypatch):
    """The real command with the heavy parts replaced by spies: the flag, the dry run, then the attempt record, and only then the HOLDOUT."""
    import argparse

    from data import ngafid as ng

    calls = []
    sha = ph.sha256_ids(sorted(FakeStore.holdout))
    monkeypatch.setattr(ng, "NgafidStore", lambda *a, **k: FakeStore())
    monkeypatch.setattr(ph, "precheck", lambda root, log, load_models=True: calls.append("precheck") or {"holdout_ids_sha256": sha})
    monkeypatch.setattr(ph, "fingerprint", lambda root, ids: {**FP, "holdout_ids_sha256": sha})
    monkeypatch.setattr(ph, "begin_attempt", lambda root, fp, resume, log: calls.append("attempt") or ({}, False))
    monkeypatch.setattr(ph, "pick_device", lambda name: torch.device("cpu"))

    class Opened(Exception):
        pass

    def spy_world(root, ids, holdout_ok, device, log):
        calls.append(("world", list(ids), holdout_ok))
        raise Opened

    monkeypatch.setattr(ph, "real_world", spy_world)
    args = argparse.Namespace(open_holdout_once=False, resume_after_fix=False, skip_dry_run_check=False, device="cpu", chunk=4)
    with pytest.raises(ph.Stop, match="open-holdout-once"):
        ph.cmd_run(tmp_path, args, NOLOG)
    assert calls == []
    args.open_holdout_once = True
    with pytest.raises(ph.Stop, match="dry-run"):
        ph.cmd_run(tmp_path, args, NOLOG)
    assert "attempt" not in calls and not any(isinstance(c, tuple) for c in calls)
    (tmp_path / ph.DRY_DIR).mkdir(parents=True)
    (tmp_path / ph.DRY_DIR / "dry_run.json").write_text("{}")
    calls.clear()
    with pytest.raises(Opened):
        ph.cmd_run(tmp_path, args, NOLOG)
    assert calls == ["precheck", "attempt", ("world", [7, 8], True)]


def test_read_calibration_takes_the_two_numbers_and_ignores_the_note_of_the_p9_record(checked_root):
    """The P9 record holds a text note beside the two DEV coverage numbers (found by the rehearsal of the dry run)."""
    p = checked_root / ph.CALIBRATION
    rec = json.loads(p.read_text())
    cov = rec["ngafid"]["empirical_coverage_dev_leave_one_fold_out"]
    cov["note"] = "DEV, not HOLDOUT. HOLDOUT coverage is measured in P11.1."
    p.write_text(json.dumps(rec))
    out = ph.read_calibration(checked_root)
    assert set(out["dev_coverage"]) == {"lac_binary", "aps_issue"} and all(isinstance(v, float) for v in out["dev_coverage"].values())
    assert out["dev_coverage"]["lac_binary"] == cov["lac_binary"] and out["dev_coverage"]["aps_issue"] == cov["aps_issue"]
