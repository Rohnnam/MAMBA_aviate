"""P6.10, P6.13. audit.pb1 on made-up files: the gate on G6.1 / G6.2, the manifest checks, the cells, Rule C1, the causal plan, the records."""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pytest

import p6d_synth as sy
from audit import pb1, targets as tg

PLANTED = {("FstarN_ds02_s0", "h2"): 3.0, ("FstarN_ds02_s0", "h3"): 1.0, ("FstarN_ds02_s0", "R"): 3.0, ("FstarN_ds02_s1", "R"): 3.0, ("FstarN_ds02_s2", "R"): 3.0}


@pytest.fixture(scope="module", autouse=True)
def made_up_ratios():
    """The made-up numbers do not reproduce the ratios of the data card: switch that STOP check off for this module (as the P6C tests do)."""
    mp = pytest.MonkeyPatch()
    mp.setattr(tg, "REFERENCE_RATIOS", {})
    yield
    mp.undo()


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("pb1")
    e = sy.setup(root, planted=PLANTED)
    out = root / "out"
    rc = pb1.main(sy.argv_of(e["world"], root, out_dir=out))
    e.update(out=out, rc=rc, info=json.loads((out / "PB1.json").read_text()), plan=json.loads((out / "PB2_plan.json").read_text()))
    return e


# ---------------------------------------------------------------------------------------------------- the list of models
def test_models_and_taps():
    ids = [m for m, _ in pb1.MODELS]
    assert ids == ["FstarN_ds02_s0", "FstarN_ds02_s1", "FstarN_ds02_s2", "A0N_ds02_s0", "A0N_ds02_s1", "A0N_ds02_s2", "C1_ds02_s0", "F1_ds02_s0", "F2_ds02_s0"]
    assert pb1.TAPS_OF_KIND["a0"] == ["h1", "h2", "h3", "h4", "R"] and pb1.TAPS_OF_KIND["fstar"] == ["ctx", "h1", "h2", "h3", "h4", "R"]
    assert pb1.EVAL_CODE == sy.ps.SPLIT_CODE["eval"]


def test_models_agree_with_the_extraction_module():
    ex = pytest.importorskip("audit.extract")  # needs torch: runs on the laptop
    assert [(s.id, s.kind) for s in ex.all_specs()] == list(pb1.MODELS)
    assert pb1.TAP_ORDER == ["ctx", "h1", "h2", "h3", "h4", "R"] and ex.N_BLOCKS == 4


def test_no_torch_and_no_extract_module():
    code = "import sys; import audit.pb1; assert 'torch' not in sys.modules, 'torch'; assert 'audit.extract' not in sys.modules, 'extract'"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    assert r.returncode == 0, r.stderr


# ---------------------------------------------------------------------------------------------------- the run
def test_run_finishes_and_writes_the_records(env):
    assert env["rc"] == 0
    for name in ("PB1.md", "PB1.json", "PB4.md", "PB4.json", "PB2_plan.json"):
        assert (env["out"] / name).is_file(), name


def test_structure_of_pb1_json(env):
    info = env["info"]
    assert list(info["models"]) == [m for m, _ in pb1.MODELS]
    assert len(info["target_names"]) == 13 and info["n_perm"] == 200 and info["secondary_unit"] == 11
    n_cells = 0
    for mid, kind in pb1.MODELS:
        taps = info["models"][mid]["taps"]
        assert list(taps) == pb1.TAPS_OF_KIND[kind]
        for tap, cells in taps.items():
            assert set(cells) == {"eval", "secondary"}
            for g in cells.values():
                assert all(len(g[k]) == 13 for k in ("r2", "p", "null_median", "null_q95")) and set(g["headline"]) == {"r2", "p", "null_median", "null_q95"}
                assert all(1 / 201 - 1e-6 <= p <= 1.0 for p in g["p"])
                n_cells += 1
    assert n_cells == 2 * (6 * 6 + 3 * 5)
    assert info["fc_accuracy"].startswith("n/a")
    assert info["rep_sha256"] == env["digests"]


def test_planted_signal_is_found_and_noise_is_not(env):
    cells = env["info"]["models"]["FstarN_ds02_s0"]["taps"]
    assert cells["h2"]["eval"]["headline"]["p"] < 0.05 and cells["h2"]["eval"]["headline"]["r2"] > 0.5
    assert cells["h2"]["eval"]["headline"]["r2"] > cells["h3"]["eval"]["headline"]["r2"] > cells["h1"]["eval"]["headline"]["r2"]
    assert cells["h2"]["eval"]["headline"]["null_median"] < cells["h2"]["eval"]["headline"]["r2"]
    for j in (3, 4, 5):  # theta_tilde_j columns of the planted tap
        assert cells["h2"]["eval"]["p"][j] < 0.05
    # taps that carry nothing: few alarms (5 % expected, 46 taps), and no R2 above 0.1 (on EVAL the R2 of noise is clearly below 0)
    noise = [c["eval"]["headline"] for mid, rec in env["info"]["models"].items() for tap, c in rec["taps"].items() if (mid, tap) not in PLANTED]
    assert len(noise) == 51 - len(PLANTED)
    assert sum(h["p"] < 0.05 for h in noise) <= 10 and max(h["r2"] for h in noise) < 0.1
    assert np.median([h["r2"] for h in noise]) < 0 and np.median([h["null_median"] for h in noise]) < 0


def test_the_unit_11_row_is_a_different_row(env):
    cell = env["info"]["models"]["FstarN_ds02_s0"]["taps"]["h2"]
    assert cell["eval"]["r2"] != cell["secondary"]["r2"]


def test_rule_c1_is_true_when_the_fstar_seeds_carry_the_signal(env):
    c1 = env["info"]["rule_c1"]
    for g in ("eval", "secondary"):
        assert set(c1[g]) >= {"p_by_seed", "cond1", "mean_r2_fstar", "comparator_r2", "max_comparator", "difference", "cond2", "c1", "margin"}
    r = c1["eval"]
    assert r["cond1"] and r["cond2"] and r["c1"] is True and r["margin"] == 0.05
    assert r["difference"] == pytest.approx(r["mean_r2_fstar"] - r["comparator_r2"][r["max_comparator"]])


def test_causal_plan(env):
    plan, data = env["plan"], env["data"]
    assert plan["model_id"] == "FstarN_ds02_s0" and plan["alphas"] == [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]
    assert plan["rep_sha256"] == env["digests"]["FstarN_ds02_s0"]
    assert [c["component"] for c in plan["components"]] == sy.ps.VARYING
    reps = np.load(env["reps_dir"] / "FstarN_ds02_s0.npz")
    y = reps["y"]
    for j, comp in enumerate(plan["components"]):
        assert comp["block"] == "h2"  # the planted block with the strongest signal, among h1..h3
        assert set(comp["r2_theta_tilde_by_block"]) == {"h1", "h2", "h3"}
        assert comp["r2_theta_tilde_by_block"]["h2"] == max(comp["r2_theta_tilde_by_block"].values())
        u = np.array(comp["u"])
        assert u.shape == (64,) and np.linalg.norm(u) == pytest.approx(1.0, abs=1e-9)
        assert abs(u[j]) > 0.5  # the direction of the probe points at the planted dimension
        std = np.array(comp["dev_std"])
        mean = np.array(comp["dev_mean"])
        x = reps["h2"].astype(np.float64)[data.dev]
        assert np.allclose(std, x.std(axis=0), rtol=1e-8) and np.allclose(mean, x.mean(axis=0), rtol=1e-8)
        assert comp["sigma"] == pytest.approx(((x - mean) / std @ u).std(), rel=1e-8)
        corr = np.corrcoef(data.theta[data.dev][:, j], y[data.dev])[0, 1]
        assert comp["expected_sign"] == int(np.sign(corr)) and comp["corr_theta_y_dev"] == pytest.approx(corr, abs=1e-6)
        assert comp["highest_r2_is_negative"] is False


def test_records_read_well(env):
    md = (env["out"] / "PB1.md").read_text()
    for needle in ("Rule C1 (R6.4) and R6.4b", "R6.4b, unit 11 only", "NOT corrected", "n/a: the dev units have one flight class", "null median / 95th pct",
                   "3 EVAL units (headline row)", "unit 11 only (secondary row)", "theta_tilde_j (beyond cycles and flight profile)", "FstarN_ds02_s0 | h2"):
        assert needle in md, needle
    assert "**" in md  # some cell has p < 0.05
    pb4 = (env["out"] / "PB4.md").read_text()
    assert "R6.4, 3 EVAL units: C1 = " in pb4 and "R6.4b, unit 11 only: C1 = " in pb4 and "does not change the status of Claim 1" in pb4


def test_pb1_lists_the_inputs_of_the_causal_check_and_says_when_the_best_r2_is_negative(env):
    ci = env["info"]["causal_inputs"]
    assert [c["component"] for c in ci] == [c["component"] for c in env["plan"]["components"]] and len(ci) == 3
    assert all(set(c) == {"component", "block", "r2_theta_tilde_by_block", "highest_r2_is_negative", "ridge_alpha", "expected_sign"} for c in ci)
    assert "u" not in ci[0] and "dev_std" not in ci[0]  # the directions live in PB2_plan.json only
    md = (env["out"] / "PB1.md").read_text()
    assert "Inputs of the causal check (R6.2" in md and "Highest R2 negative" in md
    i = md.index("Inputs of the causal check")
    assert md[i:i + 900].count("| no |") + md[i:i + 900].count("| YES |") == 3


def test_a_second_run_gives_the_same_bytes(env, tmp_path):
    out2 = tmp_path / "out2"
    assert pb1.main(sy.argv_of(env["world"], env["root"], out_dir=out2)) == 0
    for name in ("PB1.md", "PB1.json", "PB4.md", "PB4.json", "PB2_plan.json"):
        assert (out2 / name).read_bytes() == (env["out"] / name).read_bytes(), name


# ---------------------------------------------------------------------------------------------------- Rule C1
def _hl(r2, p):
    return {"eval": {"r2": r2, "p": p}, "secondary": {"r2": r2 - 0.1, "p": 0.5}}


def _headlines(f_r2=(0.20, 0.30, 0.25), f_p=(0.01, 0.02, 0.03), comp=(-0.10, 0.05, -0.30)):
    h = {m: _hl(r, p) for m, r, p in zip(pb1.FSTAR_SEEDS, f_r2, f_p)}
    h.update({m: _hl(r, 0.4) for m, r in zip(pb1.COMPARATORS, comp)})
    return h


def test_rule_c1_true():
    r = pb1.rule_c1(_headlines())["eval"]
    assert r["cond1"] and r["cond2"] and r["c1"]
    assert r["max_comparator"] == "F1_ds02_s0" and r["difference"] == pytest.approx(0.25 - 0.05)


def test_rule_c1_condition_1_needs_all_three_seeds():
    r = pb1.rule_c1(_headlines(f_p=(0.01, 0.02, 0.06)))["eval"]
    assert not r["cond1"] and r["cond2"] and not r["c1"]
    assert not pb1.rule_c1(_headlines(f_p=(0.01, 0.02, 0.05)))["eval"]["cond1"]  # p < 0.05 is strict


def test_rule_c1_condition_2_is_the_margin_over_the_best_comparator():
    h = _headlines(f_r2=(0.10, 0.10, 0.10), comp=(0.0, 0.06, -0.2))
    r = pb1.rule_c1(h)["eval"]
    assert r["difference"] == pytest.approx(0.04) and not r["cond2"] and not r["c1"]
    assert pb1.rule_c1(_headlines(f_r2=(0.10, 0.10, 0.10), comp=(0.0, 0.05, -0.2)))["eval"]["difference"] == pytest.approx(0.05)
    assert pb1.rule_c1(_headlines(f_r2=(0.11, 0.11, 0.11), comp=(0.0, 0.05, -0.2)))["eval"]["cond2"]


def test_rule_c1_can_be_true_with_every_r2_negative():
    h = _headlines(f_r2=(-0.2, -0.2, -0.2), f_p=(0.01, 0.01, 0.01), comp=(-0.5, -0.4, -0.9))
    r = pb1.rule_c1(h)["eval"]
    assert r["c1"] and r["mean_r2_fstar"] < 0


def test_rule_c1_secondary_row_is_separate():
    h = _headlines()
    r = pb1.rule_c1(h)
    assert r["eval"]["c1"] and not r["secondary"]["cond1"] and not r["secondary"]["c1"]  # p = 0.5 in the unit-11 row of the made-up headlines


# ---------------------------------------------------------------------------------------------------- STOP paths
def run_stop(e, tmp_path, capsys, mutate=None, **kw):
    root = tmp_path / "w"
    e2 = sy.setup(root, planted=PLANTED, **kw)
    if mutate:
        mutate(e2)
    rc = pb1.main(sy.argv_of(e2["world"], root, out_dir=root / "out"))
    out = capsys.readouterr().out
    return rc, out, root


def test_stop_when_g61_did_not_pass_and_no_representation_is_read(env, tmp_path, capsys):
    root = tmp_path / "w"
    e2 = sy.setup(root, planted=PLANTED, g61=False)
    argv = sy.argv_of(e2["world"], root, reps_dir=root / "does_not_exist", out_dir=root / "out")
    assert pb1.main(argv) == 2
    out = capsys.readouterr().out
    assert out.startswith("STOP:") and "does not say that G6.1 and G6.2 passed" in out  # the gate comes before the representation files
    assert not (root / "out").exists()


def test_stop_when_g62_did_not_pass(env, tmp_path, capsys):
    rc, out, root = run_stop(env, tmp_path, capsys, g62=False)
    assert rc == 2 and "G6.1 and G6.2" in out and not (root / "out").exists()


def test_stop_when_the_checks_record_is_missing(env, tmp_path, capsys):
    rc, out, root = run_stop(env, tmp_path, capsys, mutate=lambda e: (e["root"] / "docs" / "results" / "PB_checks.json").unlink())
    assert rc == 2 and "PB_checks.json" in out and "is missing" in out


def test_stop_when_the_checks_record_used_another_wsum_file(env, tmp_path, capsys):
    def mutate(e):
        sy.write_checks(e["root"], "0" * 64)

    rc, out, _ = run_stop(env, tmp_path, capsys, mutate=mutate)
    assert rc == 2 and "another W-summary file" in out


def test_stop_when_a_representation_file_is_missing(env, tmp_path, capsys):
    rc, out, root = run_stop(env, tmp_path, capsys, mutate=lambda e: (e["reps_dir"] / "F2_ds02_s0.npz").unlink())
    assert rc == 2 and "F2_ds02_s0.npz is missing" in out and not (root / "out" / "PB1.md").exists()


def test_stop_when_a_representation_file_differs_from_the_manifest(env, tmp_path, capsys):
    def mutate(e):
        p = e["reps_dir"] / "C1_ds02_s0.npz"
        z = dict(np.load(p))
        z["h1"] = z["h1"] + 1.0
        np.savez(p, **z)

    rc, out, _ = run_stop(env, tmp_path, capsys, mutate=mutate)
    assert rc == 2 and "differs from the representation manifest" in out


def test_stop_when_a_file_is_not_in_the_manifest(env, tmp_path, capsys):
    def mutate(e):
        lines = e["rep_manifest"].read_text().splitlines()
        e["rep_manifest"].write_text("\n".join(x for x in lines if "A0N_ds02_s2" not in x) + "\n")

    rc, out, _ = run_stop(env, tmp_path, capsys, mutate=mutate)
    assert rc == 2 and "A0N_ds02_s2.npz is not in the representation manifest" in out


def _rewrite(e, model_id, **changes):
    """Replace arrays of one representation file and update the manifest, so only the content is wrong."""
    p = e["reps_dir"] / f"{model_id}.npz"
    z = dict(np.load(p))
    z.update(changes)
    np.savez(p, **z)
    import hashlib

    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    lines = [f"{digest}  runs/P6_reps/{model_id}.npz" if f"{model_id}.npz" in x else x for x in e["rep_manifest"].read_text().splitlines()]
    e["rep_manifest"].write_text("\n".join(lines) + "\n")


def test_stop_when_the_cycles_are_in_another_order(env, tmp_path, capsys):
    def mutate(e):
        z = np.load(e["reps_dir"] / "F1_ds02_s0.npz")
        _rewrite(e, "F1_ds02_s0", cycle=z["cycle"][::-1].copy())

    rc, out, _ = run_stop(env, tmp_path, capsys, mutate=mutate)
    assert rc == 2 and "'cycle' differs from the targets" in out


def test_stop_when_the_split_differs(env, tmp_path, capsys):
    def mutate(e):
        z = np.load(e["reps_dir"] / "F1_ds02_s0.npz")
        s = z["split"].copy()
        s[0] = 2
        _rewrite(e, "F1_ds02_s0", split=s)

    rc, out, _ = run_stop(env, tmp_path, capsys, mutate=mutate)
    assert rc == 2 and "split differs" in out


def test_stop_when_a_tap_is_missing(env, tmp_path, capsys):
    def mutate(e):
        z = dict(np.load(e["reps_dir"] / "A0N_ds02_s0.npz"))
        z.pop("h3")
        _rewrite(e, "A0N_ds02_s0", **{})
        p = e["reps_dir"] / "A0N_ds02_s0.npz"
        np.savez(p, **z)
        import hashlib

        d = hashlib.sha256(p.read_bytes()).hexdigest()
        e["rep_manifest"].write_text("\n".join(f"{d}  runs/P6_reps/A0N_ds02_s0.npz" if "A0N_ds02_s0" in x else x for x in e["rep_manifest"].read_text().splitlines()) + "\n")

    rc, out, _ = run_stop(env, tmp_path, capsys, mutate=mutate)
    assert rc == 2 and "taps" in out and "expected" in out


def test_stop_when_a_representation_is_not_finite(env, tmp_path, capsys):
    def mutate(e):
        z = np.load(e["reps_dir"] / "F2_ds02_s0.npz")
        h = z["h1"].copy()
        h[3, 5] = np.nan
        _rewrite(e, "F2_ds02_s0", h1=h)

    rc, out, _ = run_stop(env, tmp_path, capsys, mutate=mutate)
    assert rc == 2 and "not finite" in out


# ---------------------------------------------------------------------------------------------------- small functions
def test_sig_floats_keeps_small_numbers_and_round_floats_uses_six_decimals():
    assert pb1.sig_floats({"a": [1.234567891234e-7, 123456.78912345]})["a"] == [1.234567891e-07, 123456.7891]
    assert pb1.round_floats({"a": 1.23456789, "b": np.float64(2.0000004), "c": np.int64(3)}) == {"a": 1.234568, "b": 2.0, "c": 3}


def test_a_negative_best_r2_is_flagged_in_the_plan(env):
    info = json.loads(json.dumps(env["info"]))
    for b in ("h1", "h2", "h3"):
        info["models"]["FstarN_ds02_s0"]["taps"][b]["eval"]["r2"] = [-0.5] * 13
    reps = {"FstarN_ds02_s0": {"taps": {b: np.load(env["reps_dir"] / "FstarN_ds02_s0.npz")[b].astype(np.float64) for b in ("h1", "h2", "h3")},
                               "sha256": env["digests"]["FstarN_ds02_s0"]}}  # fmt: skip
    y = np.load(env["reps_dir"] / "FstarN_ds02_s0.npz")["y"]
    cells = {mid: rec["taps"] for mid, rec in info["models"].items()}  # {model: {tap: {group: record}}}, as run_all returns it
    plan = pb1.causal_plan(cells, reps, env["data"], y)
    assert all(c["highest_r2_is_negative"] and c["block"] == "h1" for c in plan["components"])  # all equal: the first block wins a tie
