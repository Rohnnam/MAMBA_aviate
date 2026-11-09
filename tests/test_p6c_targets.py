"""P6.7, G6.4, AMD-8. audit.targets: inputs, theta_tilde (dev fit, option A for EVAL), the check against the data card, the W-range record.
Made-up files (tests/p6c_synth.py); the real ratios of the data card are checked only against docs/table_p1b.json when that file is there."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pytest

import p6c_synth as ps
from audit import targets as tg
from audit.residualize import Residualizer

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return ps.make_world(tmp_path_factory.mktemp("w"), raw=False, wsum=True)


@pytest.fixture(scope="module")
def inp(world):
    return tg.load_inputs(world["cache"], world["splits"])


@pytest.fixture(scope="module")
def data(inp):
    return tg.build_targets(inp, reference={})


def edit_npz(path, **changes):
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    arrays.update(changes)
    np.savez(path, **arrays)


def test_load_inputs_reads_the_three_files(world, inp):
    assert inp["unit"].shape == (648,) and int(inp["dev"].sum()) == 446
    assert inp["dev_units"] == [2, 5, 10, 16, 18, 20] and inp["eval_units"] == [11, 14, 15]
    assert np.array_equal(inp["wsum"], world["wsum"]) and inp["w_names"] == ["alt_mean", "alt_max", "mach_mean", "tra_mean", "t2_mean", "t2_max"]
    assert inp["theta_names"] == ps.THETA_NAMES and inp["theta_cycle_mean"].shape == (648, 10)


def test_manifest_must_hold_the_sha256_of_the_wsummary_file(world, tmp_path):
    f = world["cache"] / "ds02_p6_wsummaries.npz"
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    m = tmp_path / "m.sha256"
    m.write_text(f"{sha}  data/cache/ncmapss/ds02_p6_wsummaries.npz\n")
    assert tg.load_inputs(world["cache"], world["splits"], manifest=m)["wsum_sha256"] == sha
    m.write_text(f"{'0' * 64}  data/cache/ncmapss/ds02_p6_wsummaries.npz\n")
    with pytest.raises(tg.InputMismatch, match="differs"):
        tg.load_inputs(world["cache"], world["splits"], manifest=m)
    m.write_text(f"{sha}  data/cache/ncmapss/other.npz\n")
    with pytest.raises(tg.InputMismatch, match="not in"):
        tg.load_inputs(world["cache"], world["splits"], manifest=m)


def test_files_that_disagree_stop_the_run(tmp_path):
    w = ps.make_world(tmp_path / "a", raw=False)
    edit_npz(w["cache"] / "ds02_analysis.npz", unit=w["unit"][::-1].copy())
    with pytest.raises(tg.InputMismatch, match="'unit'"):
        tg.load_inputs(w["cache"], w["splits"])
    w = ps.make_world(tmp_path / "b", raw=False)
    fc = w["fc"].copy()
    fc[5] = 1
    edit_npz(w["cache"] / "ds02_p6_wsummaries.npz", fc=fc)
    with pytest.raises(tg.InputMismatch, match="'fc'"):
        tg.load_inputs(w["cache"], w["splits"])
    w = ps.make_world(tmp_path / "c", raw=False)
    edit_npz(w["cache"] / "ds02_p6_wsummaries.npz", names=np.array(["alt_mean", "alt_max", "mach_mean", "tra_mean", "t2_mean", "t2_min"]))
    with pytest.raises(tg.InputMismatch, match="summaries"):
        tg.load_inputs(w["cache"], w["splits"])
    w = ps.make_world(tmp_path / "d", raw=False, wsum=False)
    with pytest.raises(tg.InputMismatch, match="build_p6_wsummaries"):
        tg.load_inputs(w["cache"], w["splits"])
    w = ps.make_world(tmp_path / "e", raw=False)
    sp = json.loads(w["splits"].read_text())
    sp["eval_units"] = [11, 14]
    w["splits"].write_text(json.dumps(sp))
    with pytest.raises(tg.InputMismatch, match="splits file"):
        tg.load_inputs(w["cache"], w["splits"])


def test_theta_is_the_cycle_mean_of_the_three_varying_components_and_c_is_the_cycle_number(world, data):
    assert data.theta_names == ps.VARYING == list(tg.EXPECTED_VARYING)
    assert np.array_equal(data.theta, world["theta_cycle_mean"][:, [6, 8, 9]])
    assert np.array_equal(data.c, world["cycle"].astype(float)) and data.c.dtype == float
    assert data.theta.shape == data.theta_tilde.shape == (648, 3) and data.wsum.shape == (648, 6)


def test_dev_theta_tilde_is_the_residual_of_the_design_and_orthogonal_to_it(world, data):
    assert (data.n_fit, data.n_design_columns) == (446, 11)
    t = data.theta_tilde[data.dev]
    assert np.allclose(t.mean(axis=0), 0, atol=1e-12)
    assert np.abs([np.corrcoef(t[:, j], data.c[data.dev])[0, 1] for j in range(3)]).max() < 1e-9
    for k in range(6):
        assert np.abs([np.corrcoef(t[:, j], data.wsum[data.dev, k])[0, 1] for j in range(3)]).max() < 1e-9
    # same numbers as a direct use of the locked residualizer
    rz = Residualizer(5).fit(data.theta[data.dev], data.c[data.dev], data.fc[data.dev], data.wsum[data.dev], data.unit[data.dev], data.dev_units)
    assert np.allclose(t, rz.residual(data.theta[data.dev], data.c[data.dev], data.fc[data.dev], data.wsum[data.dev]), atol=1e-14)


def test_eval_theta_tilde_uses_option_a_the_one_dev_flight_class(world, data):
    rz = Residualizer(5).fit(data.theta[data.dev], data.c[data.dev], data.fc[data.dev], data.wsum[data.dev], data.unit[data.dev], data.dev_units)
    assert set(data.fc[data.dev].tolist()) == {3} and set(data.fc[~data.dev].tolist()) == {1, 2, 3}
    ev = ~data.dev
    with pytest.raises(ValueError, match="were not in the fit rows"):
        rz.residual(data.theta[ev], data.c[ev], data.fc[ev], data.wsum[ev])  # why option A exists: the locked residualizer stops on Fc 1 and 2
    want = rz.residual(data.theta[ev], data.c[ev], np.full(int(ev.sum()), 3), data.wsum[ev])
    assert np.allclose(data.theta_tilde[ev], want, atol=1e-14)


def test_option_a_asserts_exactly_one_fc_level():
    rng = np.random.default_rng(0)
    n = 60
    c, w = np.arange(1.0, n + 1), rng.standard_normal((n, 6))
    one = Residualizer(5).fit(rng.standard_normal(n), c, np.full(n, 3), w, np.full(n, 2), [2])
    assert tg.eval_fc_option_a(one, np.array([1, 2, 3, 3])).tolist() == [3, 3, 3, 3]
    two = Residualizer(5).fit(rng.standard_normal(n), c, np.arange(n) % 2 + 2, w, np.full(n, 2), [2])
    with pytest.raises(AssertionError, match="exactly one Fc level"):
        tg.eval_fc_option_a(two, np.array([1, 2]))


def test_g64_the_residualizer_is_fitted_on_dev_units_only(data):
    rz = Residualizer(5)
    with pytest.raises(AssertionError, match="outside the allowed"):
        rz.fit(data.theta, data.c, data.fc, data.wsum, data.unit, data.dev_units)  # all 648 cycles: EVAL units are in the rows


def test_other_varying_components_stop_the_run(inp):
    bad = dict(inp)
    t = np.array(inp["theta_cycle_mean"])
    t[:, 0] += np.arange(t.shape[0]) * 0.01  # fan_eff_mod starts to vary
    bad["theta_cycle_mean"] = t
    with pytest.raises(tg.InputMismatch, match="varying theta components"):
        tg.build_targets(bad, reference={})


def test_reference_ratios_are_checked_to_four_digits(data):
    assert tg.REFERENCE_RATIOS == {"HPT_eff_mod": "0.07591", "LPT_eff_mod": "0.7905", "LPT_flow_mod": "0.7989"}
    with pytest.raises(tg.InputMismatch, match="data card"):
        tg.check_reference_ratios(data.ratios)  # made-up data cannot reproduce the real ratios
    own = {k: format(v, ".4g") for k, v in data.ratios.items()}
    tg.check_reference_ratios(data.ratios, own)
    off = dict(own, LPT_eff_mod=format(data.ratios["LPT_eff_mod"] * 1.001, ".4g"))
    with pytest.raises(tg.InputMismatch, match="LPT_eff_mod"):
        tg.check_reference_ratios(data.ratios, off)


def test_reference_ratios_equal_the_data_card_when_the_card_is_in_the_repository():
    card = ROOT / "docs" / "table_p1b.json"
    if not card.is_file():
        pytest.skip("docs/table_p1b.json is not here")
    sub = next(s for s in json.loads(card.read_text())["subsets"] if s["subset"] == "DS02")
    got = {c["name"]: format(c["ratio"], ".4g") for c in sub["components"] if c["varying"]}
    assert got == tg.REFERENCE_RATIOS


def test_columns_and_groups(data):
    names, mat = data.columns()
    assert mat.shape == (648, 13) and len(names) == 13
    assert [names[i].split(":")[0] for i in tg.THETA_COLS] == ["theta"] * 3 and [names[i].split(":")[0] for i in tg.TILDE_COLS] == ["theta_tilde"] * 3
    assert names[tg.C_COL] == "c" and [names[i].split(":")[0] for i in tg.W_COLS] == ["W"] * 6
    assert np.array_equal(mat[:, tg.TILDE_COLS], data.theta_tilde) and np.array_equal(mat[:, tg.C_COL], data.c)


def test_w_range_record_counts_the_cycles_outside_the_dev_range(data):
    rec = tg.w_range_record(data)
    w, dev, unit = data.wsum, data.dev, data.unit
    for j, row in enumerate(rec["rows"]):
        assert row["dev_min"] == w[dev, j].min() and row["dev_max"] == w[dev, j].max()
        for u in (11, 14, 15):
            v = w[unit == u, j]
            assert row["units"][u]["outside"] == pytest.approx(float(((v < row["dev_min"]) | (v > row["dev_max"])).mean()))
    out = ((w < w[dev].min(0)) | (w > w[dev].max(0))).any(axis=1)
    assert rec["any_outside_all_eval"] == pytest.approx(float(out[~dev].mean()))
    assert rec["any_outside_by_unit"][14] > rec["any_outside_by_unit"][11]  # the made-up unit 14 is different, as the real one is
    text = "\n".join(tg.w_range_markdown(rec, data.eval_units))
    assert "alt_mean" in text and "unit 14" in text and "outside the dev range" in text
