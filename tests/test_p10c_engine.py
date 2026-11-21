"""P10C: serve/engine.py (DEC-77): row preparation, the class-audit source, the files at start, one flight through the engine, stream against upload (G10.3), checkpoints.

The model is the toy of p10c_toy.py: these tests are about the plumbing of the service, not about F*. The real F* runs in the wiring check of the installer."""
import copy
import hashlib
import json
import math
import threading

import numpy as np
import pytest
import torch
import yaml

import p10c_toy as T
import serve.engine as E
from audit import attribution as at
from audit import p8_constants as pc
from audit import status as audit_status
from data import ngafid as ng
from data.phases import PHASES, PhaseMachine
from grounding import report as rp
from models.streaming import same_bundle
from serve import flightlog
from serve.state_store import BadValue, Duplicate

NAMES, GROUPS = T.load_channels()
ROOT = T.ROOT
TH = pc.load_thresholds()
CONSTS = pc.constants()


def tol_rel_equiv():
    d = yaml.safe_load((ROOT / "configs" / "plan_constants.yaml").read_text(encoding="utf-8"))
    for sec in d.values():
        if isinstance(sec, dict) and "TOL_REL_EQUIV" in sec:
            return float(sec["TOL_REL_EQUIV"])
    raise AssertionError("TOL_REL_EQUIV is not in plan_constants.yaml")


def rel_err(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b)) / (np.max(np.abs(b)) + 1e-8))


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "read_stats", T.fake_read_stats)
    root, model, mean, std = T.make_root(tmp_path)
    eng = E.Engine.from_files(root, db_path=tmp_path / "s.sqlite", logs_dir=tmp_path / "logs", device="cpu", build_model=T.build_toy_from_spec)

    class W:
        pass

    w = W()
    w.root, w.model, w.mean, w.std, w.eng, w.tmp = root, model, mean, std, eng, tmp_path
    return w


def as_row(r):
    return [None if not np.isfinite(v) else float(v) for v in r]


def run_stream(eng, aircraft, fid, x):
    s = eng.new_session(aircraft, fid)
    for r in x:
        s.feed(as_row(r))
    return eng.finish(s, return_info=True)


# ---------------------------------------------------------------------------------------------- row preparation
def bits(a):
    return np.ascontiguousarray(a).view(np.uint32) if a.dtype == np.float32 else a


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_row_preparer_is_bit_identical_to_prepare_input(seed):
    mean, std = T.default_stats()
    std = std.copy()
    std[3] = 0.0  # the floor
    std[4] = 1e-9
    x = T.synth_flight(seed, t=200).astype(np.float32)
    x[:, 7] = np.nan  # a channel that is missing for the whole flight
    x[10, 8] = 1e30
    z, miss = ng.prepare_input(x, mean, std)
    rp_ = E.RowPreparer(mean, std)
    zs, ms = zip(*[rp_.prepare(r) for r in x])
    assert np.array_equal(bits(np.stack(zs)), bits(z)) and np.array_equal(np.stack(ms), miss)
    assert np.stack(zs).dtype == np.float32 and np.stack(ms).dtype == bool


def test_row_preparer_float64_input_and_overflow():
    mean, std = T.default_stats()
    x64 = T.synth_flight(0, t=50)
    x64[3, 5] = 1e300  # beyond float32: infinite as float32, so missing
    with np.errstate(over="ignore"):
        z, miss = ng.prepare_input(x64, mean, std)
    p = E.RowPreparer(mean, std)
    out = [p.prepare(r) for r in x64]
    assert np.array_equal(bits(np.stack([o[0] for o in out])), bits(z)) and np.array_equal(np.stack([o[1] for o in out]), miss) and miss[3, 5]


def test_row_preparer_carry_and_row_length():
    mean, std = T.default_stats()
    p = E.RowPreparer(mean, std)
    row = np.full(23, np.nan)
    row[2] = 5.0
    p.prepare(row)
    c = p.carry_list()
    assert c[2] == 5.0 and all(v is None for i, v in enumerate(c) if i != 2)
    row2 = np.full(23, np.nan)
    row2[4] = np.inf
    p.prepare(row2)
    assert p.carry_list() == c  # a missing value keeps the carry
    with pytest.raises(ValueError, match="23 are expected"):
        p.prepare(np.zeros(22))
    p2 = E.RowPreparer(mean, std, carry=p.carry)
    p2.carry[2] = 99.0
    assert p.carry[2] == 5.0  # the carry is copied


# ---------------------------------------------------------------------------------------------- the class-audit source
def fold(z=1.0, d=0.0, r=20.0, lo=2.0, n=100, k=0, record=True):
    v, _ = audit_status.class_audit(z, d, r, lo, n, TH, CONSTS["MIN_CLASS_FLIGHTS"])
    bt = {"audited": True, "stats": {"z": z, "mp_drop": d, "r_eff": r, "loudness": lo, "n_before": n}}
    if record:
        bt["class_audit"] = v
    return {"fold": k, "binary_task": bt}


def clean(folds):
    return {"schema": "p8_clean/1", "folds": folds}


def test_composite_takes_the_least_favourable_number_of_each_kind():
    rec = clean([fold(1.0, 0.00, 30.0, 3.0, 90, 0), fold(5.0, 0.01, 12.0, 1.5, 70, 1), fold(2.0, -0.02, 50.0, 9.0, 200, 2), fold(0.5, 0.015, 21.0, 2.5, 55, 3)])
    ca, per = E.composite_class_audit(rec, TH, CONSTS["MIN_CLASS_FLIGHTS"])
    assert ca == {"z": 5.0, "matched_pair_delta": 0.015, "r_eff": 12.0, "loudness_ratio": 1.5, "n_before": 55}
    assert [p["fold"] for p in per] == [0, 1, 2, 3] and all(p["class_audit"] == "PASS" for p in per)


@pytest.mark.parametrize("bad_fold,kw", [(0, {"z": 1e4}), (1, {"d": 0.5}), (2, {"r": 2.0}), (3, {"lo": 1e-4}), (1, {"n": 10})])
def test_composite_passes_only_if_every_fold_passes(bad_fold, kw):
    folds = [fold(k=k) for k in range(4)]
    folds[bad_fold] = fold(k=bad_fold, **kw)
    ca, per = E.composite_class_audit(clean(folds), TH, CONSTS["MIN_CLASS_FLIGHTS"])
    verdict, _ = audit_status.class_audit(ca["z"], ca["matched_pair_delta"], ca["r_eff"], ca["loudness_ratio"], ca["n_before"], TH, CONSTS["MIN_CLASS_FLIGHTS"])
    assert per[bad_fold]["class_audit"] != "PASS" and verdict != "PASS"
    ok, _ = E.composite_class_audit(clean([fold(k=k) for k in range(4)]), TH, CONSTS["MIN_CLASS_FLIGHTS"])
    assert audit_status.class_audit(ok["z"], ok["matched_pair_delta"], ok["r_eff"], ok["loudness_ratio"], ok["n_before"], TH, CONSTS["MIN_CLASS_FLIGHTS"])[0] == "PASS"


def test_composite_accepts_folds_as_a_dict_and_a_missing_recorded_verdict():
    f = [fold(k=k, record=False) for k in range(4)]
    for folds in (clean({str(k): f[k] for k in range(4)}), clean({k: f[k] for k in range(4)})):
        assert E.composite_class_audit(folds, TH, CONSTS["MIN_CLASS_FLIGHTS"])[0]["n_before"] == 100


def test_composite_refuses_what_the_rule_does_not_cover():
    def bad(mutate, msg):
        rec = clean([fold(k=k) for k in range(4)])
        mutate(rec)
        with pytest.raises(E.StartupError, match=msg):
            E.composite_class_audit(rec, TH, CONSTS["MIN_CLASS_FLIGHTS"])

    bad(lambda r: r.update(schema="p8_clean/2"), "not a p8_clean/1")
    bad(lambda r: r.update(folds=r["folds"][:3]), "four folds")
    bad(lambda r: r["folds"].reverse(), "out of order")
    bad(lambda r: r["folds"][2]["binary_task"].update(audited=False), "not audited")
    bad(lambda r: r["folds"][2]["binary_task"].update(audited=None), "not audited")
    bad(lambda r: r["folds"][0]["binary_task"].update(audited="yes"), "not audited")
    bad(lambda r: r["folds"][2].pop("binary_task"), "not audited")
    bad(lambda r: r["folds"][1]["binary_task"]["stats"].pop("r_eff"), "r_eff")
    for key in ("z", "mp_drop", "r_eff", "loudness"):
        bad(lambda r, key=key: r["folds"][0]["binary_task"]["stats"].update({key: float("inf")}), key)
        bad(lambda r, key=key: r["folds"][3]["binary_task"]["stats"].update({key: float("nan")}), key)
    bad(lambda r: r["folds"][0]["binary_task"]["stats"].update(n_before=60.5), "whole number")
    bad(lambda r: r["folds"][0]["binary_task"]["stats"].update(z=True), "z")
    bad(lambda r: r["folds"][0]["binary_task"].update(class_audit="FAIL"), "records class audit FAIL")


# ---------------------------------------------------------------------------------------------- calibration
def test_calibration_reads_the_p9_record():
    c = E.load_calibration(ROOT, 0.1)
    rec = json.loads((ROOT / "grounding" / "calibration.json").read_text(encoding="utf-8"))
    assert c["lac_qhat"] == rec["ngafid"]["lac_binary"]["qhat"] and c["aps_qhat"] == rec["ngafid"]["aps_issue"]["qhat"] and c["u_seed"] == 0
    assert c["empirical_coverage_lac_binary"] == rec["ngafid"]["empirical_coverage_dev_leave_one_fold_out"]["lac_binary"]
    assert c["sha256"] == hashlib.sha256((ROOT / "grounding" / "calibration.json").read_bytes()).hexdigest()


def test_calibration_refuses_a_record_that_is_not_the_one_of_p9(tmp_path):
    base = json.loads((ROOT / "grounding" / "calibration.json").read_text(encoding="utf-8"))

    def bad(mutate, msg, alpha=0.1):
        rec = copy.deepcopy(base)
        mutate(rec)
        (tmp_path / "grounding").mkdir(exist_ok=True)
        (tmp_path / "grounding" / "calibration.json").write_text(json.dumps(rec), encoding="utf-8")
        with pytest.raises(E.StartupError, match=msg):
            E.load_calibration(tmp_path, alpha)

    bad(lambda r: r.update(schema="p9_calibration/2"), "schema")
    bad(lambda r: r.pop("schema"), "schema")
    bad(lambda r: None, "alpha", alpha=0.2)
    bad(lambda r: r.update(alpha=0.2), "alpha")
    bad(lambda r: r["ngafid"]["aps_issue"].update(randomized=False), "randomized")
    bad(lambda r: r["ngafid"]["aps_issue"].update(u_seed=1), "randomized")
    bad(lambda r: r.update(u_seed=1), "randomized")
    bad(lambda r: r["ngafid"]["lac_binary"].update(qhat=float("nan")), "qhat")
    bad(lambda r: r["ngafid"]["lac_binary"].update(qhat=1.5), "qhat")
    bad(lambda r: r["ngafid"]["aps_issue"].update(qhat="0.99"), "qhat")
    bad(lambda r: r["ngafid"].pop("empirical_coverage_dev_leave_one_fold_out"), "cannot be read")
    bad(lambda r: r["ngafid"]["empirical_coverage_dev_leave_one_fold_out"].update(lac_binary=2.0), "coverage")
    with pytest.raises(E.StartupError, match="cannot be read"):
        E.load_calibration(tmp_path / "nowhere", 0.1)


# ---------------------------------------------------------------------------------------------- start
def test_start_loads_everything_and_says_what_it_loaded(world):
    eng = world.eng
    man = json.loads((world.root / "weights" / "MANIFEST.json").read_text(encoding="utf-8"))
    assert eng.model_version == man["models"]["Fstar"]["sha256"] == T.sha256_file(world.root / "weights/fstar_alldev_s0.pt")
    info = json.loads(json.dumps(eng.info(), allow_nan=False))
    assert info["model_version"] == eng.model_version and info["streaming_model_hash"] == eng.sm.model_hash and info["device"] == "cpu"
    assert info["service_constants"] == {"CONFORMAL_ALPHA": 0.1, "EMBED_FIFO": 50, "WS_SCORE_INTERVAL_S": 10}
    assert info["class_audit_source"]["sha256"] == T.sha256_file(world.root / "docs/results/P8_clean.json") and len(info["class_audit_source"]["folds"]) == 4
    assert info["attribution"] == {"rule": "gauss_legendre", "nodes": 64, "chunk": 4, "top_channels": 3}
    assert info["conformal"]["lac_qhat"] == eng.calibration["lac_qhat"] and info["n_params"] == world.model.n_params
    assert eng.store.embed_fifo == 50


def break_file(world, rel, fn):
    p = world.root / rel
    fn(p)


def start(world):
    return E.Engine.from_files(world.root, db_path=world.tmp / "s2.sqlite", logs_dir=world.tmp / "logs2", device="cpu", build_model=T.build_toy_from_spec)


def manifest_edit(world, fn):
    p = world.root / "weights/MANIFEST.json"
    m = json.loads(p.read_text(encoding="utf-8"))
    fn(m)
    p.write_text(json.dumps(m), encoding="utf-8")


def test_start_stops_if_the_weights_are_not_the_ones_of_the_manifest(world):
    manifest_edit(world, lambda m: m["models"]["Fstar"].update(sha256="0" * 64))
    with pytest.raises(E.StartupError, match="differs from the manifest"):
        start(world)


def test_start_stops_if_the_weights_file_is_missing_or_does_not_fit(world):
    (world.root / "weights/fstar_alldev_s0.pt").unlink()
    with pytest.raises(E.StartupError, match="is missing"):
        start(world)


def test_start_stops_if_the_weights_do_not_fit_the_model(world):
    p = world.root / "weights/fstar_alldev_s0.pt"
    torch.save({"other": torch.zeros(3)}, p)
    manifest_edit(world, lambda m: m["models"]["Fstar"].update(sha256=T.sha256_file(p)))
    with pytest.raises(E.StartupError, match="do not fit"):
        start(world)


def test_start_stops_if_the_statistics_are_not_the_ones_of_the_manifest(world):
    p = world.root / "data/stats/ngafid_alldev.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    d["mean"][0] += 1.0
    p.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(E.StartupError, match="stats_sha256"):
        start(world)


def test_start_stops_if_the_statistics_do_not_fit_the_channels(world):
    p = world.root / "data/stats/ngafid_alldev.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    for bad, msg in (({"channels": d["channels"][::-1]}, "channels differ"), ({"mean": d["mean"][:-1]}, "one value per channel"), ({"std": [float("nan")] + d["std"][1:]}, "finite"),
                     ({"channels": None}, "cannot be read")):
        p.write_text(json.dumps({**d, **bad}), encoding="utf-8")
        manifest_edit(world, lambda m: m.update(stats_sha256=T.sha256_file(p)))
        with pytest.raises(E.StartupError, match=msg):
            start(world)
    p.write_text(json.dumps({"mean": d["mean"]}), encoding="utf-8")
    manifest_edit(world, lambda m: m.update(stats_sha256=T.sha256_file(p)))
    with pytest.raises(E.StartupError, match="cannot be read"):
        start(world)


def test_start_stops_if_the_parameter_counts_disagree(world):
    manifest_edit(world, lambda m: m["models"]["Fstar"].update(n_params=world.model.n_params + 1))
    with pytest.raises(E.StartupError, match="parameters"):
        start(world)
    manifest_edit(world, lambda m: m["models"]["Fstar"].update(n_params=world.model.n_params))
    p = world.root / "configs/model_fstar.yaml"
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    d["n_params"] += 1
    p.write_text(yaml.safe_dump(d), encoding="utf-8")
    manifest_edit(world, lambda m: m["models"]["Fstar"].update(n_params=d["n_params"]))
    with pytest.raises(E.StartupError, match="the model has"):
        start(world)


def test_start_stops_on_a_wrong_manifest(world):
    manifest_edit(world, lambda m: m.update(schema="p10_weights_manifest/2"))
    with pytest.raises(E.StartupError, match="schema"):
        start(world)
    (world.root / "weights/MANIFEST.json").unlink()
    with pytest.raises(E.StartupError, match="cannot be read"):
        start(world)


def test_start_stops_if_a_plan_constant_was_changed(world):
    p = world.root / "configs/plan_constants.yaml"
    p.write_text(p.read_text(encoding="utf-8").replace("WS_SCORE_INTERVAL_S: 10", "WS_SCORE_INTERVAL_S: 5"), encoding="utf-8")
    with pytest.raises(E.StartupError, match="WS_SCORE_INTERVAL_S"):
        start(world)


def test_start_stops_if_the_audit_record_or_the_calibration_is_wrong(world):
    rec = json.loads((world.root / "docs/results/P8_clean.json").read_text(encoding="utf-8"))
    rec["schema"] = "p8_clean/0"
    (world.root / "docs/results/P8_clean.json").write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(E.StartupError, match="p8_clean/1"):
        start(world)
    (world.root / "docs/results/P8_clean.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(E.StartupError, match="cannot be read"):
        start(world)
    cal = json.loads((world.root / "grounding/calibration.json").read_text(encoding="utf-8"))
    cal["alpha"] = 0.2
    (world.root / "grounding/calibration.json").write_text(json.dumps(cal), encoding="utf-8")
    with pytest.raises(E.StartupError, match="alpha"):
        start(world)


def test_start_stops_if_the_issue_map_or_the_envelope_file_is_wrong(world):
    p = world.root / "grounding/issue_map.yaml"
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    d["entries"] = d["entries"][:5]
    p.write_text(yaml.safe_dump(d), encoding="utf-8")
    with pytest.raises(E.StartupError, match="issue_map"):
        start(world)
    q = world.root / "grounding/envelopes_c172s.yaml"
    e = yaml.safe_load(q.read_text(encoding="utf-8"))
    e["schema"] = "envelopes_c172s/9"
    q.write_text(yaml.safe_dump(e), encoding="utf-8")
    p.write_text((ROOT / "grounding/issue_map.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(E.StartupError, match="envelopes_c172s"):
        start(world)


# ---------------------------------------------------------------------------------------------- one flight
def sigmoid64(x):
    return 1.0 / (1.0 + math.exp(-float(x)))


def whole_flight_outputs(world, x):
    """The parallel forward of the toy on the whole flight with the locked prepare_input: logit, issue logits, R."""
    z, miss = ng.prepare_input(x.astype(np.float32), world.mean, world.std)
    inp = {"length_mask": torch.ones(1, len(z), dtype=torch.bool)}
    for g, ix in GROUPS.items():
        inp[f"x_{g}"] = torch.from_numpy(z[:, ix])[None]
        inp[f"m_{g}"] = torch.from_numpy(miss[:, ix])[None]
    with torch.no_grad():
        out = world.model(inp)
    return float(out["binary_logit"][0]), out["issue_logits"][0].double().numpy(), out["R"][0].numpy()


def test_upload_report_agrees_with_the_model_and_the_conformal_rules(world):
    eng = world.eng
    x = T.synth_flight(3, t=300)
    rep, info = eng.process_upload("N1", "flightA", x.astype(np.float32))
    logit, issue, r = whole_flight_outputs(world, x)
    p1 = sigmoid64(logit)
    assert abs(rep.maintenance_score - p1) < 1e-6
    # LAC by hand: class c is in the set if 1 - p_c <= qhat
    q = eng.calibration["lac_qhat"]
    lac = (1.0 - (1.0 - p1) <= q, 1.0 - p1 <= q)
    assert rep.binary_flag.value is (lac == (False, True))
    assert rep.binary_flag.coverage_target == 0.9 and rep.binary_flag.empirical_coverage == eng.calibration["empirical_coverage_lac_binary"]
    # APS by hand: the prefix of the ranking, with u from the flight id
    e = np.exp(issue - issue.max())
    probs = e / e.sum()
    u = (int.from_bytes(hashlib.sha256(b"0:flightA").digest()[:8], "big") >> 11) / float(1 << 53)
    order = sorted(range(19), key=lambda c: (-probs[c], c))
    want, before = [], 0.0
    for c in order:
        if before + u * probs[c] > eng.calibration["aps_qhat"]:
            break
        want.append(c)
        before += probs[c]
    names = [en["class"] for en in eng.issue_entries]
    if rep.binary_flag.value:
        assert rep.issue_class_set == [names[c] for c in want]
    # R in the FIFO is the running mean of the stream, and the parallel R of the model
    ids, rs = eng.store.get_embeddings("N1")
    assert ids == ["flightA"] and rs.shape == (1, world.model.d_model)
    assert rel_err(rs[0], r) < 1e-5 and rel_err(info["r"], rs[0]) == 0.0
    assert rep.model_version == eng.model_version and rep.flight_id == "flightA" and rep.aircraft_id == "N1"
    assert eng.store.get_report("N1", "flightA") == rep and eng.store.get_live("N1") is None
    assert rp.check_status(rep) == [] and info["rows"] == 300 and info["seconds"] > 0


def test_the_flag_and_the_issue_set_follow_the_binary_head(world, monkeypatch):
    for bias, flag in ((40.0, True), (-40.0, False)):
        model = T.make_toy(binary_bias=bias)
        root, _, mean, std = T.make_root(world.tmp / f"b{int(bias)}", model=model)
        eng = E.Engine.from_files(root, db_path=world.tmp / f"b{int(bias)}.sqlite", logs_dir=world.tmp / f"b{int(bias)}logs", device="cpu", build_model=T.build_toy_from_spec)
        rep, _ = eng.process_upload("N1", "f1", T.synth_flight(1, t=60).astype(np.float32))
        assert rep.binary_flag.value is flag
        assert (rep.maintenance_score > 0.999) is flag and (rep.maintenance_score < 1e-3) is (not flag)
        assert isinstance(rep.issue_class_set, list) and (flag or rep.issue_class_set == [])  # the issue set is only given when the flag is raised


def hand_aps_set(issue, key, qhat):
    """The APS prefix by hand (DEC-77 (f)): rank by probability, include a class while (probability before it) + u * (its probability) <= qhat."""
    e = np.exp(issue - issue.max())
    probs = e / e.sum()
    u = (int.from_bytes(hashlib.sha256(f"0:{key}".encode()).digest()[:8], "big") >> 11) / float(1 << 53)
    want, before = [], 0.0
    for c in sorted(range(19), key=lambda c: (-probs[c], c)):
        if before + u * probs[c] > qhat:
            break
        want.append(c)
        before += probs[c]
    return want


@pytest.mark.parametrize("head_scale", [1.0, 6.0])
def test_the_issue_set_with_the_flag_raised_is_the_aps_set_of_the_aps_quantile(world, head_scale):
    model = T.make_toy(binary_bias=40.0, head_scale=head_scale)  # the flag is raised: the issue classes are given
    root, _, mean, std = T.make_root(world.tmp / f"aps{int(head_scale)}", model=model)
    eng = E.Engine.from_files(root, db_path=world.tmp / f"aps{int(head_scale)}.sqlite", logs_dir=world.tmp / f"aps{int(head_scale)}logs", device="cpu", build_model=T.build_toy_from_spec)
    names = [en["class"] for en in eng.issue_entries]
    differs = 0
    for k, key in enumerate(("fa", "fb", "fc", "fd", "fe")):
        x = T.synth_flight(10 + k, t=80 + 7 * k)
        rep, _ = eng.process_upload("N1", key, x.astype(np.float32))
        assert rep.binary_flag.value is True
        z, miss = ng.prepare_input(x.astype(np.float32), mean, std)
        inp = {"length_mask": torch.ones(1, len(z), dtype=torch.bool)}
        for g, ix in GROUPS.items():
            inp[f"x_{g}"] = torch.from_numpy(z[:, ix])[None]
            inp[f"m_{g}"] = torch.from_numpy(miss[:, ix])[None]
        with torch.no_grad():
            issue = model(inp)["issue_logits"][0].double().numpy()
        want = hand_aps_set(issue, key, eng.calibration["aps_qhat"])
        assert rep.issue_class_set == [names[c] for c in want], (key, rep.issue_class_set, want)
        differs += want != hand_aps_set(issue, key, eng.calibration["lac_qhat"])
    assert differs >= 1  # the check has power: the two quantiles of the calibration file give different sets here


def test_the_envelope_duration_is_counted_in_seconds_at_one_hertz(world):
    cfg = copy.deepcopy(world.eng.envelope_cfg)
    cfg["limits"] = [{"channel": "E1 OilT", "kind": "max", "value": 245.0, "unit": "degF", "poh_section": "2", "poh_page": "2-5", "min_duration_s": 5}]
    world.eng.envelope_cfg = cfg
    j = NAMES.index("E1 OilT")
    x = T.synth_flight(6, t=120, missing=False)
    x[:, j] = 200.0
    x[30:34, j] = 260.0  # 4 s above the limit: shorter than 5 s, no violation
    rep, _ = world.eng.process_upload("N1", "short", x.astype(np.float32))
    assert rep.envelope_violations == []
    x[30:35, j] = 260.0  # 5 s: a violation
    rep, _ = world.eng.process_upload("N1", "long", x.astype(np.float32))
    assert [(v.channel, v.value) for v in rep.envelope_violations] == [("E1 OilT", 260.0)]


def test_the_attribution_is_the_integrated_gradient_of_the_binary_logit(world):
    eng = world.eng
    x = T.synth_flight(4, t=200)
    rep, info = eng.process_upload("N1", "f1", x.astype(np.float32))
    assert info["ig_rel_error"] < 1e-4  # completeness: the attributions add up to the change of the logit
    z, miss = ng.prepare_input(x.astype(np.float32), world.mean, world.std)
    zt = torch.from_numpy(z)
    mt = {g: torch.from_numpy(miss[:, ix])[None] for g, ix in GROUPS.items()}

    def grad_at(alpha):
        xs = (alpha * zt).clone().requires_grad_(True)
        inp = {"length_mask": torch.ones(1, len(z), dtype=torch.bool)}
        for g, ix in GROUPS.items():
            inp[f"x_{g}"] = xs[:, ix][None]
            inp[f"m_{g}"] = mt[g]
        out = world.model(inp)["binary_logit"].sum()
        return torch.autograd.grad(out, xs)[0].numpy().astype(np.float64)

    n = 200
    avg = sum(grad_at((i + 0.5) / n) for i in range(n)) / n
    attr = np.abs(z.astype(np.float64) * avg).sum(axis=0)  # |IG| summed over time, per channel
    gsum = {g: attr[ix].sum() for g, ix in GROUPS.items()}
    tot = sum(gsum.values())
    a = rep.validity_evidence.attribution
    for g in ("monitoring", "mixed", "operational"):
        assert abs(getattr(a, g) - gsum[g] / tot) < 2e-3, g
    want = [NAMES[j] for j in sorted(range(23), key=lambda j: (-attr[j], j))[:3]]
    assert list(a.top_channels) == want


def test_phases_are_those_of_the_phase_machine(world):
    x = T.synth_flight(5, t=480)
    rep, _ = world.eng.process_upload("N1", "f1", x.astype(np.float32))
    pm = PhaseMachine(world.eng.phase_config)
    ia = [NAMES.index(c) for c in ("AltMSL", "IAS", "VSpd")]
    ids = [pm.step(*[float(v) if np.isfinite(v) else float("nan") for v in r[ia]]) for r in x]
    runs, s = [], 0
    for i in range(1, len(ids) + 1):
        if i == len(ids) or ids[i] != ids[s]:
            runs.append((PHASES[ids[s]].lower(), s, i))
            s = i
    assert [(p.phase, p.start_s, p.end_s) for p in rep.phases] == runs
    assert [p[0] for p in runs] == ["taxi", "takeoff", "climb", "cruise", "descent", "approach_landing"]


def test_a_channel_without_attribution_is_not_a_top_channel(world):
    eng = world.eng
    n = 60
    z = np.zeros((n, len(NAMES)), dtype=np.float32)  # every channel at the baseline (zero) but two: a channel at the baseline gets exactly zero
    keep = [NAMES.index("E1 OilT"), NAMES.index("IAS")]
    z[:, keep] = np.random.default_rng(5).normal(size=(n, 2)).astype(np.float32)
    out, rel, _ = eng._attribute(z, np.zeros(z.shape, dtype=bool), [0] * n)
    assert 1 <= len(out["top_channels"]) <= 2 and set(out["top_channels"]) <= {"E1 OilT", "IAS"} and rel < 1e-4


def test_envelope_violations_are_checked_on_the_raw_values(world):
    x = T.synth_flight(6, t=120, missing=False)
    j = NAMES.index("E1 OilT")
    x[30:60, j] = 260.0  # limit: max 245
    x[:, NAMES.index("E1 OilP")] = 60.0
    x[:, NAMES.index("E1 RPM")] = 2000.0
    rep, _ = world.eng.process_upload("N1", "f1", x.astype(np.float32))
    v = [e for e in rep.envelope_violations if e.channel == "E1 OilT"]
    assert len(v) == 1 and v[0].value == 260.0 and "245" in v[0].limit
    y = x.copy()
    y[:, j] = 200.0
    rep2, _ = world.eng.process_upload("N1", "f2", y.astype(np.float32))
    assert rep2.envelope_violations == []
    z = x.copy()
    z[30:60, j] = np.inf  # an infinite value is a missing value, not a violation
    rep3, _ = world.eng.process_upload("N1", "f3", z.astype(np.float32))
    assert not [e for e in rep3.envelope_violations if e.channel == "E1 OilT"]


def test_envelope_check_is_off_if_the_file_says_so(world):
    cfg = copy.deepcopy(world.eng.envelope_cfg)
    cfg["enabled"] = False
    world.eng.envelope_cfg = cfg
    rep, _ = world.eng.process_upload("N1", "f1", T.synth_flight(1, t=60).astype(np.float32))
    assert rep.envelope_violations == rp.NOT_CONFIGURED


def test_the_flight_log_has_the_raw_rows(world):
    x = T.synth_flight(2, t=150)
    rep, info = world.eng.process_upload("N7", "fl-1", x.astype(np.float32))
    path = flightlog.log_path(world.eng.logs_dir, "N7", "fl-1")
    xl, ch, meta = flightlog.read_log(path)
    want = x.astype(np.float32)
    want[~np.isfinite(want)] = np.nan
    assert np.array_equal(xl, want, equal_nan=True) and ch == NAMES
    assert meta["rows"] == 150 and meta["model_version"] == world.eng.model_version and meta["ig_nodes"] == 64 and meta["ig_rule"] == "gauss_legendre" and meta["hz"] == 1
    assert meta["flight_id"] == "fl-1" and meta["aircraft_id"] == "N7" and meta["seconds"] > 0


def test_a_flight_with_a_report_is_refused_and_nothing_is_overwritten(world):
    eng = world.eng
    x = T.synth_flight(2, t=80).astype(np.float32)
    eng.process_upload("N1", "f1", x)
    path = flightlog.log_path(eng.logs_dir, "N1", "f1")
    before = path.read_bytes()
    with pytest.raises(E.Conflict, match="report already"):
        eng.process_upload("N1", "f1", T.synth_flight(9, t=80).astype(np.float32))
    with pytest.raises(E.Conflict):
        eng.new_session("N1", "f1")
    assert path.read_bytes() == before and eng.store.count_reports("N1") == 1 and len(eng.store.get_embeddings("N1")[0]) == 1
    eng.process_upload("N2", "f1", x)  # the same flight id of another aircraft is another flight


def test_a_flight_log_is_never_overwritten(tmp_path):
    x = np.arange(69, dtype=np.float32).reshape(3, 23)
    path = flightlog.write_log(tmp_path, "N1", "f1", x, NAMES, {"a": 1})
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        flightlog.write_log(tmp_path, "N1", "f1", x + 1.0, NAMES, {"a": 2})
    assert path.read_bytes() == before and sorted(p.name for p in path.parent.iterdir()) == ["f1.npz"]  # no temporary file is left
    xl, ch, meta = flightlog.read_log(path)
    assert np.array_equal(xl, x) and ch == NAMES and meta["a"] == 1 and meta["flight_id"] == "f1" and meta["aircraft_id"] == "N1" and meta["rows"] == 3
    assert flightlog.remove_log(tmp_path, "N1", "f1") is True and flightlog.remove_log(tmp_path, "N1", "f1") is False and not path.exists()


@pytest.mark.parametrize("bad", ["../x", "a/b", "..", ".", "...", "", "x" * 200, "a b"])
def test_a_flight_log_path_cannot_leave_its_folder(tmp_path, bad):
    with pytest.raises(BadValue):
        flightlog.log_path(tmp_path, "N1", bad)
    with pytest.raises(BadValue):
        flightlog.log_path(tmp_path, bad, "f1")
    assert flightlog.log_path(tmp_path, "N1", "f-1.a_2") == tmp_path / "N1" / "f-1.a_2.npz"


def test_a_log_file_without_a_report_blocks_the_flight_id(world):
    eng = world.eng
    flightlog.write_log(eng.logs_dir, "N1", "left", np.zeros((3, 23), dtype=np.float32), NAMES, {})
    with pytest.raises(E.Conflict, match="by hand"):
        eng.new_session("N1", "left")


def test_the_log_is_removed_if_the_store_refuses(world, monkeypatch):
    eng = world.eng
    x = T.synth_flight(2, t=60).astype(np.float32)

    def dup(report, r):
        raise Duplicate("exists")

    monkeypatch.setattr(eng.store, "finish_flight", dup)
    with pytest.raises(E.Conflict):
        eng.process_upload("N1", "f1", x)
    assert not flightlog.log_exists(eng.logs_dir, "N1", "f1")

    def boom(report, r):
        raise RuntimeError("disk")

    monkeypatch.setattr(eng.store, "finish_flight", boom)
    with pytest.raises(RuntimeError, match="disk"):
        eng.process_upload("N1", "f2", x)
    assert not flightlog.log_exists(eng.logs_dir, "N1", "f2")
    assert not eng.store.aircraft_exists("N1")


def test_a_failed_flight_leaves_nothing_behind(world):
    eng = world.eng
    with pytest.raises(ValueError):
        eng.process_upload("N1", "f1", np.zeros((0, 23), dtype=np.float32))
    with pytest.raises(ValueError):
        eng.process_upload("N1", "f1", np.zeros((5, 22), dtype=np.float32))
    eng.max_rows = 10
    with pytest.raises(ValueError, match="more than 10 rows"):
        eng.process_upload("N1", "f1", np.zeros((11, 23), dtype=np.float32))
    assert not list(eng.logs_dir.glob("**/*.npz")) and not eng.store.aircraft_exists("N1")


def test_infinity_is_the_same_as_nan(world):
    x = T.synth_flight(2, t=120, missing=False)
    a, b = x.copy(), x.copy()
    a[10:20, 4] = np.nan
    b[10:20, 4] = np.inf
    ra, _ = world.eng.process_upload("A", "f1", a.astype(np.float32))
    rb, _ = world.eng.process_upload("B", "f1", b.astype(np.float32))
    assert {**ra.to_dict(), "aircraft_id": 0} == {**rb.to_dict(), "aircraft_id": 0}
    assert np.array_equal(world.eng.store.get_embeddings("A")[1], world.eng.store.get_embeddings("B")[1])


# ---------------------------------------------------------------------------------------------- G10.3 and the sessions
def test_g10_3_the_stream_and_the_upload_give_the_same_report_and_the_same_R(world):
    eng = world.eng
    x = T.synth_flight(7, t=400)
    up, _ = eng.process_upload("UP", "same", x.astype(np.float32))
    st, info = run_stream(eng, "ST", "same", x)
    r_up = eng.store.get_embeddings("UP")[1][0]
    r_st = eng.store.get_embeddings("ST")[1][0]
    assert rel_err(r_st, r_up) <= tol_rel_equiv()
    assert np.array_equal(r_st, r_up)  # the same step path and the same bits
    assert {**st.to_dict(), "aircraft_id": 0} == {**up.to_dict(), "aircraft_id": 0}


def test_stream_and_upload_agree_with_a_stream_that_starts_with_missing_values(world):
    eng = world.eng
    x = T.synth_flight(8, t=200)
    x[:30, :] = np.nan  # a flight that starts with no data at all
    x[:30, NAMES.index("IAS")] = np.nan
    up, _ = eng.process_upload("UP", "m", x.astype(np.float32))
    st, _ = run_stream(eng, "ST", "m", x)
    assert np.array_equal(eng.store.get_embeddings("ST")[1], eng.store.get_embeddings("UP")[1])
    assert {**st.to_dict(), "aircraft_id": 0} == {**up.to_dict(), "aircraft_id": 0}


def test_score_of_a_running_flight_is_the_sigmoid_of_the_running_logit(world):
    eng = world.eng
    x = T.synth_flight(1, t=100)
    s = eng.new_session("N1", "f1")
    with pytest.raises(E.EngineError):
        s.score()
    for i, r in enumerate(x, 1):
        s.feed(as_row(r))
        if i in (10, 50, 100):
            logit, _, _ = whole_flight_outputs(world, x[:i])
            assert abs(s.score() - sigmoid64(logit)) < 1e-6 and 0.0 <= s.score() <= 1.0
    rep = eng.finish(s)
    assert abs(rep.maintenance_score - s.score()) < 1e-12
    with pytest.raises(E.EngineError, match="closed"):
        s.feed(as_row(x[0]))
    with pytest.raises(E.EngineError, match="closed"):
        eng.finish(s)


def test_feed_refuses_a_row_of_the_wrong_length_and_too_many_rows(world):
    eng = world.eng
    s = eng.new_session("N1", "f1")
    with pytest.raises(ValueError, match="23 are expected"):
        s.feed([1.0] * 22)
    assert s.n == 0
    eng.max_rows = 3
    for _ in range(3):
        s.feed([1.0] * 23)
    with pytest.raises(ValueError, match="more than 3 rows"):
        s.feed([1.0] * 23)
    assert s.n == 3
    s0 = eng.new_session("N1", "f2")
    with pytest.raises(E.EngineError, match="no rows"):
        eng.finish(s0)


def test_the_checkpoint_holds_everything_that_a_resume_needs(world):
    eng = world.eng
    x = T.synth_flight(3, t=160)
    x[:20, NAMES.index("OAT")] = np.nan
    s = eng.new_session("N1", "f1")
    for r in x[:90]:
        s.feed(as_row(r))
    s.checkpoint()
    live = eng.store.get_live("N1")
    assert live["flight_id"] == "f1" and live["step_count"] == 90 and live["meta"]["rows"] == 90 and live["meta"]["model_version"] == eng.model_version
    assert live["meta"]["carry"] == s.prep.carry_list()
    b = eng.sm.deserialize(live["bundle"])
    assert same_bundle(b, s.bundle)
    # a resume: the stored bundle and carry, and the rest of the flight, give the R of the uninterrupted flight
    prep = E.RowPreparer(world.mean, world.std, carry=[np.nan if v is None else v for v in live["meta"]["carry"]])
    for r in x[90:]:
        z, m = prep.prepare(np.asarray(r, dtype=np.float32))
        _, b = eng.sm.step(eng.row_tensors(z, m), b)
    for r in x[90:]:
        s.feed(as_row(r))
    assert torch.equal(eng.sm.finalize(b), eng.sm.finalize(s.bundle)) and same_bundle(b, s.bundle)
    eng.finish(s)
    assert eng.store.get_live("N1") is None  # the end of the flight ends its live state


def test_checkpoint_json_has_no_nan(world):
    s = world.eng.new_session("N1", "f1")
    s.feed([None] * 23)
    s.checkpoint()  # the carry of a flight with no value at all is a list of nulls
    assert world.eng.store.get_live("N1")["meta"]["carry"] == [None] * 23


# ---------------------------------------------------------------------------------------------- maintenance and the stream lock
def test_a_maintenance_event_clears_the_live_state_and_keeps_the_reports(world):
    eng = world.eng
    eng.process_upload("N1", "f1", T.synth_flight(1, t=60).astype(np.float32))
    s = eng.new_session("N1", "f2")
    s.feed([1.0] * 23)
    s.checkpoint()
    assert eng.store.get_live("N1") is not None
    ev = eng.maintenance("N1", "2026-11-21T10:00:00+00:00", "oil change")
    assert ev["cleared_live_state"] is True and eng.store.get_live("N1") is None
    assert eng.store.count_reports("N1") == 1 and len(eng.store.get_embeddings("N1")[0]) == 1
    assert [m["description"] for m in eng.store.list_maintenance("N1")] == ["oil change"]


def test_a_maintenance_event_is_refused_while_a_stream_is_active(world):
    eng = world.eng
    assert eng.acquire_stream("N1") and not eng.acquire_stream("N1") and eng.acquire_stream("N2")
    assert eng.stream_active("N1")
    with pytest.raises(E.Conflict, match="stream"):
        eng.maintenance("N1", "2026-11-21T10:00:00+00:00", "x")
    assert eng.maintenance("N3", "2026-11-21T10:00:00+00:00", "other aircraft")["id"] >= 1
    assert not eng.store.aircraft_exists("N1")  # the refused event made no aircraft
    eng.release_stream("N1")
    eng.release_stream("N1")  # twice is harmless
    assert not eng.stream_active("N1") and eng.maintenance("N1", "2026-11-21T10:00:00+00:00", "now")["id"] >= 1


def test_two_flights_at_once_give_the_reports_of_two_flights_one_after_the_other(world):
    eng = world.eng
    xs = {f"N{i}": T.synth_flight(10 + i, t=150).astype(np.float32) for i in range(4)}
    out = {}

    def work(a):
        out[a] = eng.process_upload(a, "f1", xs[a])[0]

    ths = [threading.Thread(target=work, args=(a,)) for a in xs]
    [t.start() for t in ths]
    [t.join() for t in ths]
    for a, x in xs.items():
        alone, _ = world_alone(world, a, x)
        assert {**out[a].to_dict(), "aircraft_id": 0} == {**alone.to_dict(), "aircraft_id": 0}


def world_alone(world, a, x):
    root, _, _, _ = T.make_root(world.tmp / f"alone_{a}")
    eng = E.Engine.from_files(root, db_path=world.tmp / f"alone_{a}.sqlite", logs_dir=world.tmp / f"alone_{a}_logs", device="cpu", build_model=T.build_toy_from_spec)
    return eng.process_upload(a, "f1", x)
