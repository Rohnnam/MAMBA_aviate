"""P7.6 to P7.9. audit.er1 on made-up files: the stops, the baseline check against PB1.json, the cell, CR / CE / delta R2, the added columns, the LEACE row, the control, the records."""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pytest

import p7c_synth as sy
from audit import controls, er1, erasure, pb1, targets as tg
from audit.probes import Probe
from audit.synthetic import eval_groups

pytest.importorskip("concept_erasure")


@pytest.fixture(scope="module", autouse=True)
def made_up_ratios():
    """The made-up numbers do not reproduce the ratios of the data card: switch that STOP check off for this module (as the P6 tests do)."""
    mp = pytest.MonkeyPatch()
    mp.setattr(tg, "REFERENCE_RATIOS", {})
    yield
    mp.undo()


@pytest.fixture(autouse=True)
def analysis_module_is_not_leaked_between_tests():
    mp = pytest.MonkeyPatch()
    mp.delitem(sys.modules, "data.ncmapss_analysis", raising=False)
    yield
    mp.undo()


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("er1")
    e = sy.setup(root, planted=True)
    rc = er1.main(sy.argv_of(e))
    e.update(rc=rc, out=root / "out")
    e["info"] = json.loads((e["out"] / "ER1.json").read_text()) if rc == 0 else None
    return e


def fresh(tmp_path, planted=True):
    return sy.setup(tmp_path, planted=planted)


def stops(e, capsys, needle=None):
    rc = er1.main(sy.argv_of(e))
    out = capsys.readouterr().out
    assert rc == 2 and "STOP" in out, out
    assert not (Path(e["root"]) / "out").exists() or not any((Path(e["root"]) / "out").iterdir()), "a STOP wrote a record"
    if needle:
        assert needle in out, out
    return out


# ---------------------------------------------------------------------------------------------------- the rows
def test_rows_are_the_eight_of_the_plan_and_the_run_ids_are_those_of_p7b():
    rows = er1.variant_rows()
    assert [r[0] for r in rows] == sy.RUNS + ["LEACE"] and [r[1] for r in rows] == ["grl"] * 5 + ["f4", "regime", "leace"]
    assert [r[2] for r in rows[:6]] == [0.01, 0.1, 0.3, 1.0, 3.0, 10.0]
    p7_models = pytest.importorskip("models.p7_models")  # needs torch and the model code: laptop
    assert [r[0] for r in rows if r[1] != "leace"] == [rid for rid, _, _ in p7_models.planned_runs()]
    assert er1.BASE_ID == p7_models.BASELINE_RUN


def test_no_model_code_and_no_analysis_module_is_imported():
    code = "import sys; import audit.er1; bad = [m for m in sys.modules if m in ('models.p7_models', 'train.train_p7', 'audit.extract', 'data.ncmapss_analysis')]; assert not bad, bad"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    assert r.returncode == 0, r.stderr


# ---------------------------------------------------------------------------------------------------- the run
def test_run_finishes_and_writes_the_three_records(env):
    assert env["rc"] == 0
    for name in ("ER1.md", "ER1.json", "ER1_plot.svg"):
        assert (env["out"] / name).is_file(), name


def test_structure_of_the_json(env):
    info = env["info"]
    assert [r["id"] for r in info["rows"]] == sy.RUNS + ["LEACE"] and info["n_perm"] == 200 and info["secondary_unit"] == 11
    assert [r["id"] for r in info["references"]] == ["FstarN_ds02_s0", "FstarN_ds02_s1", "FstarN_ds02_s2"]
    for r in info["rows"]:
        assert set(r["groups"]) == {"eval", "secondary"}
        for m in r["groups"].values():
            assert {"cr", "ce", "cr_null", "ce_null", "delta_r2_w", "delta_r2_theta_tilde", "rul_probe_rmse", "s_w", "s_theta_tilde"} <= set(m)
    assert info["rows"][-1]["own_head_rmse"] is None and all(r["own_head_rmse"] for r in info["rows"][:-1])
    assert len(info["control"]["draws"]["delta_r2_w"]) == 100
    assert set(info["cells"]) == {"FstarN_ds02_s0", "FstarN_ds02_s1", "FstarN_ds02_s2", *sy.RUNS, "LEACE"}


def test_the_cell_is_the_cell_of_pb1(env):
    """er1.cell gives the numbers of the locked pb1.run_cell, and its W headline is the mean of the six W columns with the same permutations."""
    data = env["data"]
    groups, _ = eval_groups(data)
    _, y_cols = data.columns()
    perms = controls.make_permutations(data.unit[data.dev], 200)
    x = env["base_r"].astype(np.float64)
    mine = er1.cell(x, data, y_cols, perms, groups, env["y"])
    ref = pb1.run_cell(x, data, y_cols, perms, groups)
    for g in groups:
        for key in ("r2", "p", "null_median", "null_q95", "headline"):
            assert mine[g][key] == ref[g][key], (g, key)
        res = controls.permutation_test(Probe(x, data.unit, data.dev_units), y_cols[data.dev], y_cols[~data.dev], groups, perms)[g]
        r2, p = controls.headline(res, tg.W_COLS)
        assert mine[g]["headline_w"]["r2"] == r2 == pytest.approx(np.mean(mine[g]["r2"][7:13]))
        assert mine[g]["headline_w"]["p"] == p


def test_the_baseline_row_is_the_recomputed_pb1_cell(env):
    pb = json.loads((env["res"] / "PB1.json").read_text())["models"]["FstarN_ds02_s0"]["taps"]["R"]
    base = env["info"]["cells"]["FstarN_ds02_s0"]
    for g in ("eval", "secondary"):
        assert base[g]["headline"]["r2"] == pytest.approx(pb[g]["headline"]["r2"], abs=1e-5)
        assert base[g]["headline"]["p"] == pytest.approx(pb[g]["headline"]["p"], abs=1e-5)
    assert env["info"]["baseline_check"]["max_abs_diff"] <= 1e-5 and env["info"]["baseline_check"]["ids"] == er1.P6_IDS


def test_cr_ce_and_delta_follow_the_definitions(env):
    info = env["info"]
    b = info["references"][0]["groups"]["eval"]
    assert b["r2_theta_tilde"] > 0.3 and b["p_theta_tilde"] < 0.05 and b["r2_w"] > 0.3  # the planted baseline reads both
    for r in info["rows"]:
        m = r["groups"]["eval"]
        assert m["delta_r2_w"] == pytest.approx(m["r2_w"] - b["r2_w"], abs=1e-5)
        assert m["delta_r2_theta_tilde"] == pytest.approx(m["r2_theta_tilde"] - b["r2_theta_tilde"], abs=1e-5)
        assert m["cr"]["status"] == "defined" and m["cr"]["value"] == pytest.approx(1 - m["r2_w"] / b["r2_w"], abs=2e-5)
        assert m["ce"]["status"] == "defined" and m["ce"]["value"] == pytest.approx(1 - m["r2_theta_tilde"] / b["r2_theta_tilde"], abs=2e-5)


def test_the_planted_family_behaves_as_planted(env):
    """GRL rows keep less and less of W: CR rises with the part removed, theta_tilde stays; the F4 row (nothing kept) loses both; the LEACE row removes W."""
    rows = {r["id"]: r["groups"]["eval"] for r in env["info"]["rows"]}
    crs = [rows[i]["cr"]["value"] for i in sy.RUNS[:5]]
    assert crs[0] < 0.3 and crs[-1] > 0.8 and all(a <= b + 0.15 for a, b in zip(crs, crs[1:]))
    assert rows["GRL_l3_ds02_s0"]["ce"]["value"] < 0.3  # theta_tilde was kept
    assert rows["F4_ds02_s0"]["ce"]["value"] > 0.8 and rows["F4_ds02_s0"]["cr"]["value"] > 0.8
    assert rows["LEACE"]["cr"]["value"] > 0.8 and rows["LEACE"]["ce"]["value"] < 0.5


def test_claim_2_count_is_computed_from_the_rows(env):
    c2 = env["info"]["claim2"]
    assert c2["n_rows"] == 8 and c2["n_cr_and_ce_defined"] == 8 and c2["status_table_p11a_as_written"] == "SUPPORTED"
    md = (env["out"] / "ER1.md").read_text()
    assert "which gives **SUPPORTED**" in md and "does not set the status of Claim 2" in md


@pytest.mark.parametrize("n,status", [(0, "NOT SUPPORTED"), (1, "PARTIAL"), (2, "PARTIAL"), (3, "SUPPORTED"), (8, "SUPPORTED")])
def test_claim_2_status_thresholds(n, status):
    ok = {"status": "defined", "value": 0.1}
    bad = {"status": "undefined", "value": None}
    rows = [{"groups": {"eval": {"cr": ok, "ce": ok if i < n else bad, "cr_null": ok, "ce_null": ok}}} for i in range(8)]
    assert er1.claim2_count(rows)["status_table_p11a_as_written"] == status


def test_unplanted_baseline_gives_undefined_ce_and_not_supported(tmp_path, capsys):
    e = fresh(tmp_path, planted=False)
    assert er1.main(sy.argv_of(e)) == 0
    info = json.loads((tmp_path / "out" / "ER1.json").read_text())
    b = info["references"][0]["groups"]["eval"]
    assert b["r2_theta_tilde"] < 0 and info["claim2"]["n_cr_and_ce_defined"] == 0 and info["claim2"]["status_table_p11a_as_written"] == "NOT SUPPORTED"
    assert all(r["groups"]["eval"]["ce"]["status"] == "undefined" and r["groups"]["eval"]["ce"]["reason"] for r in info["rows"])
    md = (tmp_path / "out" / "ER1.md").read_text()
    assert "undefined" in md and "it is not a finding about erasure" in md
    svg = (tmp_path / "out" / "ER1_plot.svg").read_text()
    assert "No point: CE (or CR) is undefined for all rows." in svg
    assert er1.FC_NOTE in md


# ---------------------------------------------------------------------------------------------------- the formulas (made-up headlines, the numbers of the PB1 baseline)
def _h(r2, p, null):
    return {"r2": r2, "p": p, "null_median": null, "null_q95": null + 0.1}


def test_ce_is_undefined_for_a_negative_baseline_but_ce_null_is_defined():
    before = {"headline": _h(-0.283, 0.005, -0.865), "headline_w": _h(0.70, 0.005, -0.6)}
    after = {"headline": _h(-0.5, 0.2, -0.8), "headline_w": _h(-0.4, 0.5, -0.7)}
    m = er1.measures(before, after, 0.05)
    assert m["ce"]["status"] == "undefined" and "<= 0" in m["ce"]["reason"]
    assert m["cr"]["status"] == "defined" and m["cr"]["value"] == pytest.approx(1 + 0.4 / 0.70)  # above 1: no lower bound
    assert m["ce_null"]["status"] == "defined"
    s0, s1 = -0.283 + 0.865, -0.5 + 0.8
    assert m["ce_null"]["value"] == pytest.approx(1 - s1 / s0) and m["ce_null"]["s_before"] == pytest.approx(s0)
    assert m["delta_r2_theta_tilde"] == pytest.approx(-0.5 + 0.283)


def test_null_referenced_is_undefined_when_the_baseline_is_not_above_its_null():
    assert er1.null_referenced(_h(0.2, 0.2, -0.5), _h(0.1, 0.5, -0.5), 0.05)["status"] == "undefined"  # p >= P_SIG
    assert er1.null_referenced(_h(-0.9, 0.01, -0.5), _h(0.1, 0.5, -0.5), 0.05)["status"] == "undefined"  # S <= 0
    assert er1.null_referenced(_h(0.2, 0.05, -0.5), _h(0.1, 0.5, -0.5), 0.05)["status"] == "undefined"  # p < P_SIG is strict
    ok = er1.null_referenced(_h(0.2, 0.049, -0.5), _h(-0.9, 0.5, -0.5), 0.05)
    assert ok["status"] == "defined" and ok["value"] == pytest.approx(1 - (-0.4) / 0.7) and ok["value"] > 1


def test_seed_spread_and_flags(env):
    info = env["info"]
    refs = {r["id"]: r["groups"]["eval"] for r in info["references"]}
    sp = info["seed_spread"]["eval"]
    assert sp["w"] == pytest.approx(max(abs(refs[s]["delta_r2_w"]) for s in er1.SEED_IDS), abs=1e-5)
    assert sp["theta_tilde"] == pytest.approx(max(abs(refs[s]["delta_r2_theta_tilde"]) for s in er1.SEED_IDS), abs=1e-5)
    for r in info["rows"]:
        m = r["groups"]["eval"]
        assert m["beyond_seed_spread_w"] == (abs(m["delta_r2_w"]) > sp["w"]) and m["beyond_seed_spread_theta_tilde"] == (abs(m["delta_r2_theta_tilde"]) > sp["theta_tilde"])
    assert info["rows"][-1]["groups"]["eval"]["beyond_seed_spread_w"] is True  # LEACE removes the W signal, far more than a seed does


# ---------------------------------------------------------------------------------------------------- RUL columns
def test_rul_columns(env):
    info = env["info"]
    data, y = env["data"], env["y"]
    rep = np.load(env["p7"] / "GRL_l1_ds02_s0.npz")
    err = (rep["rul"].astype(np.float64) - y)[~data.dev]
    own = info["rows"][3]["own_head_rmse"]
    assert own["eval"] == pytest.approx(np.sqrt(np.mean(err**2)), abs=1e-5)
    unit_eval = data.unit[~data.dev]
    assert own["secondary"] == pytest.approx(np.sqrt(np.mean(err[unit_eval == 11] ** 2)), abs=1e-5)
    # the ridge probe for the RUL on dev R, by hand through the Probe class
    probe = Probe(rep["R"].astype(np.float64), data.unit, data.dev_units)
    pred, _ = probe.fit_predict(y[data.dev])
    assert info["rows"][3]["groups"]["eval"]["rul_probe_rmse"] == pytest.approx(np.sqrt(np.mean((y[~data.dev] - pred[:, 0]) ** 2)), abs=1e-5)
    mean_train = y[env["world"]["split"] == 0].mean()
    assert info["constant_predictor_rmse"]["eval"] == pytest.approx(np.sqrt(np.mean((y[~data.dev] - mean_train) ** 2)), abs=1e-5)


def test_a_meta_rmse_that_disagrees_with_the_arrays_stops(tmp_path, capsys):
    e = fresh(tmp_path)
    path = e["p7"] / "GRL_l1_ds02_s0.npz"
    z = dict(np.load(path))
    meta = json.loads(str(z["meta"]))
    meta["rmse"]["eval"] += 0.5
    z["meta"] = np.array(json.dumps(meta))
    np.savez(path, **z)
    sy.rewrite_manifest7(e)
    stops(e, capsys, "own head")


# ---------------------------------------------------------------------------------------------------- LEACE and the control
def test_leace_row_is_the_cell_of_the_erased_baseline(env):
    data = env["data"]
    erased, z_dev = er1.leace_erased(env["base_r"].astype(np.float64), data)
    z_ref = erasure.z_concept(data.wsum[data.dev], data.unit[data.dev], data.dev_units)
    assert np.array_equal(z_dev, z_ref)
    # dev rows: a linear probe for Z cannot read it (the G7.2 property)
    after = erasure.ridge_dev(erased[data.dev], z_dev, data.unit[data.dev], data.dev_units)
    assert max(after["r2_in_sample"]) <= 0.01
    groups, _ = eval_groups(data)
    _, y_cols = data.columns()
    perms = controls.make_permutations(data.unit[data.dev], 200)
    ref = er1.cell(erased, data, y_cols, perms, groups, env["y"])
    assert env["info"]["cells"]["LEACE"]["eval"]["headline"]["r2"] == pytest.approx(ref["eval"]["headline"]["r2"], abs=1e-5)
    assert env["info"]["cells"]["LEACE"]["eval"]["headline_w"]["p"] == pytest.approx(ref["eval"]["headline_w"]["p"], abs=1e-5)


def test_the_eraser_never_sees_an_eval_row(env):
    data = env["data"]
    x = env["base_r"].astype(np.float64)
    a, _ = er1.leace_erased(x, data)
    x2 = x.copy()
    x2[~data.dev] = 1e3 * np.random.default_rng(5).standard_normal(x2[~data.dev].shape)  # other EVAL rows
    b, _ = er1.leace_erased(x2, data)
    assert np.array_equal(a[data.dev], b[data.dev])  # the dev rows come out the same: the eraser was fit on dev rows only
    assert not np.allclose(a[~data.dev], b[~data.dev])  # the EVAL rows are only transformed


def test_random_concept_control(env):
    data = env["data"]
    c = env["info"]["control"]
    assert c["k"] == 100 and c["seed"] == 2000 and len(c["draws"]["delta_r2_theta_tilde"]) == 100
    # draw 0 by hand
    x = env["base_r"].astype(np.float64)
    z0 = np.random.default_rng(2000).standard_normal((int(data.dev.sum()), 6))
    xe = erasure.apply_leace(erasure.fit_leace(x[data.dev], z0), x)
    _, y_cols = data.columns()
    cols = list(tg.TILDE_COLS) + list(tg.W_COLS)
    r2 = Probe(xe, data.unit, data.dev_units).r2_eval(y_cols[data.dev][:, cols], y_cols[~data.dev][:, cols])
    base = env["info"]["references"][0]["groups"]["eval"]
    assert c["draws"]["delta_r2_w"][0] == pytest.approx(r2[3:].mean() - base["r2_w"], abs=2e-5)
    assert c["draws"]["delta_r2_theta_tilde"][0] == pytest.approx(r2[:3].mean() - base["r2_theta_tilde"], abs=2e-5)
    # a random concept does not remove W: delta R2_W is small next to the LEACE row
    leace = env["info"]["rows"][-1]["groups"]["eval"]
    assert abs(c["delta_r2_w"]["median"]) < 0.5 * abs(leace["delta_r2_w"])
    assert c["n_draws_delta_w_as_small_or_smaller"] <= 5  # at most a few random concepts lose as much W as LEACE does
    assert abs(c["n_draws_delta_w_as_small_or_smaller"] - int(np.sum(np.array(c["draws"]["delta_r2_w"]) <= c["leace_delta_r2_w"] + 2e-5))) <= 1
    assert c["delta_r2_w"]["min"] <= c["delta_r2_w"]["p05"] <= c["delta_r2_w"]["median"] <= c["delta_r2_w"]["p95"] <= c["delta_r2_w"]["max"]


def test_summarize_control_counts():
    ctrl = {"r2_w": np.array([0.5, 0.4, 0.3, 0.2]), "r2_theta_tilde": np.array([0.9, 0.8, 0.7, 0.6]), "rul_probe_rmse": np.array([1.0, 2.0, 3.0, 4.0])}
    s = er1.summarize_control(ctrl, 0.5, 0.9, -0.25, -0.2)  # draws: dW = 0, -.1, -.2, -.3 ; dT = 0, -.1, -.2, -.3
    assert s["n_draws_delta_w_as_small_or_smaller"] == 1 and s["n_draws_delta_theta_tilde_as_small_or_smaller"] == 2
    assert s["cr"]["median"] == pytest.approx(np.median(1 - np.array([0.5, 0.4, 0.3, 0.2]) / 0.5))
    assert er1.summarize_control(ctrl, -0.1, 0.9, 0, 0)["cr"] is None


# ---------------------------------------------------------------------------------------------------- STOPs (nothing is written)
def test_a_baseline_cell_that_differs_from_pb1_stops(tmp_path, capsys):
    e = fresh(tmp_path)
    p = e["res"] / "PB1.json"
    d = json.loads(p.read_text())
    d["models"]["FstarN_ds02_s1"]["taps"]["R"]["eval"]["r2"][4] += 1e-3
    p.write_text(json.dumps(d))
    stops(e, capsys, "differs from PB1.json")


def test_a_pb1_made_with_another_file_stops(tmp_path, capsys):
    e = fresh(tmp_path)
    p = e["res"] / "PB1.json"
    d = json.loads(p.read_text())
    d["rep_sha256"]["FstarN_ds02_s2"] = "0" * 64
    p.write_text(json.dumps(d))
    stops(e, capsys, "another representation file")


def test_no_variant_is_probed_before_the_baseline_check(tmp_path, capsys, monkeypatch):
    e = fresh(tmp_path)
    p = e["res"] / "PB1.json"
    d = json.loads(p.read_text())
    d["models"]["FstarN_ds02_s0"]["taps"]["R"]["secondary"]["p"][0] = 0.9
    p.write_text(json.dumps(d))
    seen = []
    real = er1.cell
    monkeypatch.setattr(er1, "cell", lambda x, *a, **k: (seen.append(1), real(x, *a, **k))[1])
    stops(e, capsys)
    assert len(seen) == 3  # the three F*-N cells only


@pytest.mark.parametrize("which,needle", [("g61", "G6.1"), ("g62", "G6.1")])
def test_g6_gates_must_be_on_record(tmp_path, capsys, which, needle):
    e = fresh(tmp_path)
    p = e["res"] / "PB_checks.json"
    d = json.loads(p.read_text())
    d[which]["pass"] = False
    p.write_text(json.dumps(d))
    stops(e, capsys, needle)


def test_g71_g72_must_be_on_record_for_the_files_in_use(tmp_path, capsys):
    e = fresh(tmp_path)
    p = e["res"] / "P7_checks.json"
    d = json.loads(p.read_text())
    d["g72"]["pass"] = False
    p.write_text(json.dumps(d))
    stops(e, capsys, "G7.1 and G7.2")


def test_a_missing_p7_checks_record_stops(tmp_path, capsys):
    e = fresh(tmp_path)
    (e["res"] / "P7_checks.json").unlink()
    stops(e, capsys, "is missing")


def test_g73_must_be_on_record(tmp_path, capsys):
    e = fresh(tmp_path)
    p = e["res"] / "P7_runs.json"
    d = json.loads(p.read_text())
    d["g73"]["pass"] = False
    p.write_text(json.dumps(d))
    stops(e, capsys, "G7.3")


def test_a_changed_representation_file_stops(tmp_path, capsys):
    e = fresh(tmp_path)
    path = e["p7"] / "REGN_ds02_s0.npz"
    z = dict(np.load(path))
    z["R"] = z["R"] + np.float32(1.0)
    np.savez(path, **z)  # the hash list is not rewritten
    stops(e, capsys, "differs from docs/results/P7_representations.sha256")


def test_best_pt_in_the_file_must_be_the_one_of_the_record(tmp_path, capsys):
    e = fresh(tmp_path)
    p = e["res"] / "P7_runs.json"
    d = json.loads(p.read_text())
    d["extraction"][2]["best_pt_sha256"] = "f" * 64
    p.write_text(json.dumps(d))
    stops(e, capsys, "best_pt_sha256")


def test_a_file_that_is_not_in_the_list_stops(tmp_path, capsys):
    e = fresh(tmp_path)
    lines = (e["res"] / "P7_representations.sha256").read_text().splitlines()[:-1]
    (e["res"] / "P7_representations.sha256").write_text("\n".join(lines) + "\n")
    stops(e, capsys, "is not in")


def test_another_cycle_order_stops(tmp_path, capsys):
    e = fresh(tmp_path)
    path = e["p7"] / "F4_ds02_s0.npz"
    z = dict(np.load(path))
    z["cycle"] = z["cycle"][::-1].copy()
    np.savez(path, **z)
    sy.rewrite_manifest7(e)
    stops(e, capsys, "'cycle' differs")


def test_another_y_stops(tmp_path, capsys):
    e = fresh(tmp_path)
    path = e["p7"] / "F4_ds02_s0.npz"
    z = dict(np.load(path))
    z["y"] = z["y"] + 1.0
    np.savez(path, **z)
    sy.rewrite_manifest7(e)
    stops(e, capsys, "y differs")


def test_a_representation_with_values_that_are_not_finite_stops(tmp_path, capsys):
    e = fresh(tmp_path)
    path = e["p7"] / "F4_ds02_s0.npz"
    z = dict(np.load(path))
    z["R"][5, 5] = np.nan
    np.savez(path, **z)
    sy.rewrite_manifest7(e)
    stops(e, capsys, "not finite")


def test_an_eraser_that_does_not_reproduce_the_g72_record_stops(tmp_path, capsys):
    e = fresh(tmp_path)
    p = e["res"] / "P7_checks.json"
    d = json.loads(p.read_text())
    d["g72"]["before"]["r2_in_sample"][0] += 0.01
    p.write_text(json.dumps(d))
    stops(e, capsys, "does not reproduce the G7.2 record")


def test_another_concept_erasure_version_stops(tmp_path, capsys):
    e = fresh(tmp_path)
    p = e["res"] / "P7_checks.json"
    d = json.loads(p.read_text())
    d["concept_erasure"] = "0.0.1"
    p.write_text(json.dumps(d))
    stops(e, capsys, "concept-erasure")


def test_a_wsum_file_that_is_not_the_one_of_the_record_stops(tmp_path, capsys):
    e = fresh(tmp_path)
    p = e["res"] / "P7_checks.json"
    d = json.loads(p.read_text())
    d["wsum_sha256"] = "1" * 64
    p.write_text(json.dumps(d))
    stops(e, capsys, "other representation or W-summary files")


# ---------------------------------------------------------------------------------------------------- the records
def test_a_second_run_gives_the_same_bytes(env, tmp_path):
    out2 = tmp_path / "out2"
    assert er1.main(sy.argv_of(env, out_dir=out2)) == 0
    for name in ("ER1.md", "ER1.json", "ER1_plot.svg"):
        assert (out2 / name).read_bytes() == (env["out"] / name).read_bytes(), name


def test_the_markdown_says_what_a_reader_needs(env):
    md = (env["out"] / "ER1.md").read_text()
    for needle in (
        "Table ER1: 3 EVAL units (headline row)", "Fc was not erased because the dev units have one flight class.", "N-CMAPSS is simulated data", "one seed", "no lower bound",
        "not corrected for the number of cells", "outside the dev range of the W summaries on every cycle", "A GRL adversary loss is not evidence of erasure", "do not enter Table P11-A",
        "Random-concept control for LEACE", "Secondary row: unit 11 only", "All targets: 3 EVAL units", "All targets: unit 11 only", "Checks made before any variant was probed", "RMSE of predicting the TRAIN mean",
        "GRL lambda 0.01", "F4 (GRL lambda 10)", "Regime normalization", "LEACE on F*-N seed 0", "F*-N seed 1 (reference)", "F*-N seed 2 (reference)",
    ):
        assert needle in md, needle
    assert "NaN" not in md and "nan" not in md.lower().replace("finance", "")
    assert "NaN" not in (env["out"] / "ER1.json").read_text()


def test_the_json_and_the_markdown_agree(env):
    md = (env["out"] / "ER1.md").read_text()
    for r in env["info"]["rows"]:
        m = r["groups"]["eval"]
        assert f"{m['delta_r2_w']:+.3f}" in md and f"{m['delta_r2_theta_tilde']:+.3f}" in md
        assert f"{m['cr']['value']:.3f}" in md


def test_no_eval_row_decides_which_rows_exist(env):
    """R15: the list of rows is fixed by the plan, not by a number. All 8 rows are in the table whatever they read."""
    assert [r["id"] for r in env["info"]["rows"]] == sy.RUNS + ["LEACE"]
