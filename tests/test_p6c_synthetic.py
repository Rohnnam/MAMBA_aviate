"""P6.9, G6.1. audit.synthetic: the draws, the pass rules of AMD-7, the record, and the run on made-up files."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pytest

import p6c_synth as ps
from audit import controls, probes, synthetic as sy
from audit import targets as tg


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return ps.make_world(tmp_path_factory.mktemp("s"), raw=False, wsum=True)


@pytest.fixture(scope="module")
def data(world):
    return tg.build_targets(tg.load_inputs(world["cache"], world["splits"]), reference={})


@pytest.fixture(scope="module")
def g61(data):
    return sy.run_g61(data, controls.make_permutations(data.unit[data.dev], 200), say=lambda *a: None)


def test_draw_definitions():
    v = sy.direction()
    assert v.shape == (64,) and np.linalg.norm(v) == pytest.approx(1.0)
    raw = np.random.default_rng(0).standard_normal(64)
    assert np.allclose(v, raw / np.linalg.norm(raw))
    assert np.array_equal(sy.noise_draw(7, 648), np.random.default_rng(1007).standard_normal((648, 64)))
    assert sy.signal_amplitude() == pytest.approx(np.sqrt(0.3 / 0.7))
    assert (sy.K_S1, sy.K_S2[0], sy.K_S2[-1], sy.K_S3[0], sy.K_S3[-1], sy.K_S4[0], sy.K_S4[-1]) == (0, 1, 20, 21, 40, 101, 120)
    assert len({sy.K_S1, *sy.K_S2, *sy.K_S3, *sy.K_S4}) == 1 + 20 + 20 + 20  # no draw is used twice
    assert (sy.N_DRAWS, sy.MAX_ALARMS) == (20, 4)


def test_z_uses_the_dev_cycles(data):
    z = sy.z_dev(data.c, data.dev)
    assert z[data.dev].mean() == pytest.approx(0, abs=1e-12) and z[data.dev].std() == pytest.approx(1)
    assert abs(z[~data.dev].mean()) > 0.01  # the EVAL rows are not centred: only dev rows set the mean and the deviation


def test_eval_groups_secondary_is_the_eval_unit_with_a_dev_flight_class(data):
    groups, unit = sy.eval_groups(data)
    assert unit == 11 and groups["eval"].sum() == 202 and groups["secondary"].sum() == 59
    assert np.array_equal(groups["secondary"], data.unit[~data.dev] == 11)


def test_structure_of_the_g61_record(g61):
    assert set(g61) >= {"S1", "S2", "S3", "S4", "pass", "secondary_unit", "n_draws", "max_alarms", "a"}
    assert len(g61["S1"]["items"]) == 3 and [x["component"] for x in g61["S1"]["items"]] == ps.VARYING
    assert len(g61["S2"]["draws"]) == len(g61["S3"]["draws"]) == len(g61["S4"]["draws"]) == 20
    assert [d["k"] for d in g61["S2"]["draws"]] == list(range(1, 21)) and [d["k"] for d in g61["S4"]["draws"]] == list(range(101, 121))
    assert len(g61["S4"]["targets"]) == 14 and "headline theta_tilde" in g61["S4"]["targets"] and "c" in g61["S4"]["targets"]
    assert g61["pass"] == all(g61[s]["pass"] for s in ("S1", "S2", "S3", "S4"))


def test_s1_a_planted_signal_is_found(g61):
    # The rule is p < 0.05. The R2 can be below zero even then: the EVAL units have their own mean of theta_tilde, and R2 is scored around the EVAL mean.
    assert g61["S1"]["pass"] and all(x["p"] < 0.05 for x in g61["S1"]["items"])


def test_the_run_is_deterministic(data, g61):
    again = sy.run_g61(data, controls.make_permutations(data.unit[data.dev], 200), say=lambda *a: None)
    assert json.dumps(again, sort_keys=True, default=float) == json.dumps(g61, sort_keys=True, default=float)


class Stub:
    """Replaces _test_rep. alarm(call_number, column) says whether the p-value of that cell is below 0.05."""

    def __init__(self, alarm, m_of):
        self.calls, self.alarm, self.m_of = 0, alarm, m_of

    def __call__(self, rep, data, y_cols, perms, groups):
        n, m = self.calls, y_cols.shape[1]
        self.calls += 1
        out = {}
        for g in ("eval", "secondary"):
            a = np.array([self.alarm(n, j) for j in range(m)])
            r2 = np.where(a, 1.0, -1.0)
            null = np.zeros((200, m))
            out[g] = {"r2": r2, "null": null, "p": controls.p_value(r2, null)}
        return out


def run_with(monkeypatch, data, alarm):
    monkeypatch.setattr(sy, "_test_rep", Stub(alarm, None))
    return sy.run_g61(data, controls.make_permutations(data.unit[data.dev], 5), say=lambda *a: None)


def test_pass_rules_at_the_boundary_of_four_alarms(monkeypatch, data):
    # call order: S1 (3 calls), S2 (20), S3 (20), S4 (20)
    c_col = tg.C_COL
    r = run_with(monkeypatch, data, lambda n, j: (n < 3) or (3 <= n < 3 + 4) or (23 <= n < 23 + 4) or (43 <= n < 43 + 4 and j == c_col))
    assert (r["S2"]["alarms"], r["S3"]["alarms"], r["S4"]["targets"]["c"]["alarms"]) == (4, 4, 4)
    assert r["S1"]["pass"] and r["S2"]["pass"] and r["S3"]["pass"] and r["S4"]["pass"] and r["pass"]
    r = run_with(monkeypatch, data, lambda n, j: (n < 3) or (3 <= n < 3 + 5))
    assert r["S2"]["alarms"] == 5 and not r["S2"]["pass"] and r["S3"]["pass"] and not r["pass"]
    r = run_with(monkeypatch, data, lambda n, j: (n < 3) or (23 <= n < 23 + 5))
    assert r["S3"]["alarms"] == 5 and not r["S3"]["pass"] and r["S2"]["pass"] and not r["pass"]


def test_s4_fails_if_any_one_target_has_five_alarms(monkeypatch, data):
    r = run_with(monkeypatch, data, lambda n, j: (n < 3) or (43 <= n < 43 + 5 and j == 9))  # column 9 = W:alt_max? any single target
    assert not r["S4"]["pass"] and not r["pass"]
    assert max(v["alarms"] for v in r["S4"]["targets"].values()) == 5
    assert sum(v["alarms"] > 4 for v in r["S4"]["targets"].values()) == 1


def test_s4_headline_is_judged_too(monkeypatch, data):
    # an alarm in all three theta_tilde columns at once gives an alarm of the headline (mean of three R2 above the null)
    r = run_with(monkeypatch, data, lambda n, j: (n < 3) or (43 <= n < 43 + 5 and j in tg.TILDE_COLS))
    assert r["S4"]["targets"]["headline theta_tilde"]["alarms"] == 5 and not r["S4"]["pass"]


def test_s1_needs_all_three_components(monkeypatch, data):
    r = run_with(monkeypatch, data, lambda n, j: n in (0, 1))  # the third component does not alarm
    assert not r["S1"]["pass"] and not r["pass"]


def test_the_markdown_record(data, g61, world):
    info = {"n_cycles": 648, "n_dev": 446, "n_eval": 202, "dev_units": data.dev_units, "eval_units": data.eval_units, "wsum_file": "f.npz", "wsum_sha256": "a" * 64,
            "wsum_source_sha256": "b" * 64, "n_fit": 446, "n_design_columns": 11, "ratios": data.ratios, "n_perm": 200, "w_range": tg.w_range_record(data),
            "g62": sy.check_g62(data.unit, data.dev_units), "g61": g61}  # fmt: skip
    md = sy.record_markdown(info)
    for key in ("G6.1", "G6.2", "S1", "S2", "S3", "S4", "option A", "W-summary ranges", "headline theta_tilde", "theta:HPT_eff_mod", "W:t2_max", "Nothing was redrawn"):
        assert key in md, key
    assert ("**G6.2: PASS." in md) == info["g62"]["pass"]
    json.dumps(info, default=lambda o: o.item() if hasattr(o, "item") else str(o))  # the JSON record can be written


def manifest_for(world, tmp_path, wrong=False):
    f = world["cache"] / "ds02_p6_wsummaries.npz"
    sha = "0" * 64 if wrong else hashlib.sha256(f.read_bytes()).hexdigest()
    m = tmp_path / "P6_inputs.sha256"
    m.write_text(f"{sha}  data/cache/ncmapss/ds02_p6_wsummaries.npz\n")
    return m


def main_args(world, tmp_path, manifest):
    return ["--cache-dir", str(world["cache"]), "--splits", str(world["splits"]), "--manifest", str(manifest),
            "--out-md", str(tmp_path / "PB_checks.md"), "--out-json", str(tmp_path / "PB_checks.json")]  # fmt: skip


@pytest.fixture
def small_perm(monkeypatch):
    monkeypatch.setattr(sy, "constants", lambda: {**probes.constants(), "N_PERM": 40})


def test_main_stops_when_the_ratios_differ_from_the_data_card(world, tmp_path, small_perm, capsys):
    rc = sy.main(main_args(world, tmp_path, manifest_for(world, tmp_path)))  # made-up data, real reference ratios
    assert rc == 2 and "STOP:" in capsys.readouterr().out and not (tmp_path / "PB_checks.md").exists()


def test_main_stops_when_the_manifest_does_not_match(world, tmp_path, small_perm, capsys, monkeypatch, data):
    monkeypatch.setattr(tg, "REFERENCE_RATIOS", {k: format(v, ".4g") for k, v in data.ratios.items()})
    rc = sy.main(main_args(world, tmp_path, manifest_for(world, tmp_path, wrong=True)))
    assert rc == 2 and "differs" in capsys.readouterr().out


def test_main_writes_the_records_and_returns_the_result(world, tmp_path, small_perm, capsys, monkeypatch, data):
    monkeypatch.setattr(tg, "REFERENCE_RATIOS", {k: format(v, ".4g") for k, v in data.ratios.items()})
    monkeypatch.setattr(sy, "MAX_ALARMS", 20)  # every draw count passes: the run must return 0
    rc = sy.main(main_args(world, tmp_path, manifest_for(world, tmp_path)))
    out = capsys.readouterr().out
    assert rc == 0, out
    rec = json.loads((tmp_path / "PB_checks.json").read_text())
    assert rec["g61"]["pass"] and rec["g62"]["pass"] and rec["n_perm"] == 40 and rec["wsum_sha256"] == hashlib.sha256((world["cache"] / "ds02_p6_wsummaries.npz").read_bytes()).hexdigest()
    md = (tmp_path / "PB_checks.md").read_text()
    assert "G6.1: PASS" in md and "G6.2: PASS" in md
    monkeypatch.setattr(sy, "MAX_ALARMS", -1)  # no draw count passes: the run must return 1 and say that P6 stops
    rc = sy.main(main_args(world, tmp_path, manifest_for(world, tmp_path)))
    assert rc == 1 and "P6 stops here" in capsys.readouterr().out
    assert "G6.1: FAIL" in (tmp_path / "PB_checks.md").read_text()
