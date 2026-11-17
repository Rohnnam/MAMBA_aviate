"""P8.9 (DEC-62). The seven instances of Table P8-B as datasets: which flights stay, which numbers are planted, and that the check catches a wrong plant."""
import pickle

import numpy as np
import pytest

from audit import p8_constants as pc
from audit import p8_suite as su
from audit.p8_plant import TransformedDataset, plant_drift, plant_oat

import p8c_rig as rig


@pytest.fixture
def ctx():
    return rig.make_ctx()


def test_the_seven_instances_follow_the_plan_constants():
    s = su.specs()
    c = pc.constants()
    assert tuple(s) == su.ORDER == ("F5a", "F5b", "F5c", "F6", "F7a", "F7b", "F7c")
    assert [s[f"F5{x}"]["k"] for x in "abc"] == c["F5_OAT_SIGMAS"] == [0.5, 1.0, 2.0]
    assert [s[f"F7{x}"]["channel"] for x in "abc"] == c["F7_CHANNELS"] == ["E1 CHT1", "E1 OilT", "volt1"]
    assert all(s[f"F7{x}"]["sigma"] == c["F7_SIGMA"] for x in "abc")
    assert {i: s[i]["expected"] for i in s} == {"F5a": "CONTEXT-DRIVEN", "F5b": "CONTEXT-DRIVEN", "F5c": "CONTEXT-DRIVEN", "F6": "CONTEXT-DRIVEN",
                                                "F7a": "VALIDATED", "F7b": "VALIDATED", "F7c": "VALIDATED"}
    assert (su.FOLD, su.SEED, su.DEC) == (0, 0, "DEC-62")
    with pytest.raises(KeyError):
        su.spec_of("F8")  # F8 is the F* run, not an instance


def test_the_context_needs_the_channels_by_name():
    tr, va = rig.FakeDS(range(10)), rig.FakeDS(range(100, 110))
    names = [n for n in rig.CHANNELS if n != "volt1"]
    with pytest.raises(KeyError, match="volt1"):
        su.make_context(tr, va, names, np.ones(22), np.ones(22), {i: 30.0 for i in range(10)}, lambda mi: 0, 1.0)


def test_the_median_is_that_of_the_train_flights_only(ctx):
    d = [ctx["duration_of"][i] for i in ctx["train"].ids]
    assert ctx["median_duration"] == float(np.median(d))
    assert ctx["sigma_oat"] == ctx["sigma_dev"][rig.OAT_COL]


def test_f6_removes_short_before_and_long_after_and_keeps_the_median(ctx):
    sp = su.spec_of("F6")
    m = ctx["median_duration"]
    kept = su.kept_ids(sp, ctx["val"].ids, ctx)
    for i in ctx["val"].ids:
        y, d = i % 2, ctx["duration_of"][i]
        want = (d >= m) if y == 1 else (d <= m)
        assert (i in kept) == want
    # a flight exactly at the median stays, whatever its label
    for mi in (100, 101):  # an after-flight and a before-flight
        ctx2 = dict(ctx, median_duration=float(ctx["duration_of"][mi]))
        assert mi in su.kept_ids(sp, ctx["val"].ids, ctx2)
    assert 0 < len(kept) < len(ctx["val"].ids)
    assert su.kept_ids(su.spec_of("F5a"), ctx["val"].ids, ctx) == list(ctx["val"].ids)  # F5 and F7 remove nothing
    assert su.kept_ids(su.spec_of("F7c"), ctx["train"].ids, ctx) == list(ctx["train"].ids)


@pytest.mark.parametrize("name", list(su.ORDER))
def test_every_instance_passes_its_own_check(ctx, name):
    sp = su.spec_of(name)
    tr, va = su.datasets_for(sp, ctx)
    assert su.verify_plant(sp, ctx, ctx["train"], tr) >= 8
    assert su.verify_plant(sp, ctx, ctx["val"], va) >= 8
    assert len(tr) == su.counts(sp, ctx)["train"]["n_kept"] and len(va) == su.counts(sp, ctx)["val"]["n_kept"]


def test_f5_shifts_oat_of_before_flights_by_k_sigma_in_z_units(ctx):
    sp = su.spec_of("F5c")  # k = 2
    _, va = su.datasets_for(sp, ctx)
    want = 2.0 * ctx["sigma_dev"][rig.OAT_COL] / ctx["std_fold"][rig.OAT_COL]
    a, b = ctx["val"].item(101), va.item(101)  # a before-flight
    d = b["x"].astype(np.float64) - a["x"]
    assert np.allclose(d[:2, rig.OAT_COL], 0.0) and np.allclose(d[2:, rig.OAT_COL], want, atol=1e-5)  # from the first observed row
    other = np.delete(np.arange(23), rig.OAT_COL)
    assert np.array_equal(a["x"][:, other], b["x"][:, other]) and np.array_equal(a["miss"], b["miss"])
    assert np.array_equal(ctx["val"].item(100)["x"], va.item(100)["x"])  # an after-flight is not changed


def test_f7_ramps_to_sigma_over_the_flight(ctx):
    sp = su.spec_of("F7b")  # E1 OilT, column 5
    _, va = su.datasets_for(sp, ctx)
    col = rig.CHANNELS.index("E1 OilT")
    end = 1.0 * ctx["sigma_dev"][col] / ctx["std_fold"][col]
    a, b = ctx["val"].item(103), va.item(103)
    d = (b["x"].astype(np.float64) - a["x"])[:, col]
    first = int(np.argmax(~a["miss"][:, col]))
    t = a["x"].shape[0]
    assert np.allclose(d[:first], 0.0) and d[-1] == pytest.approx(end, abs=1e-5)
    assert np.allclose(d[first:], end * (np.arange(t) / (t - 1))[first:], atol=1e-5)
    assert np.array_equal(np.delete(a["x"], col, axis=1), np.delete(b["x"], col, axis=1))


def test_the_transform_can_be_sent_to_a_worker_process(ctx):
    for name in ("F5a", "F7c"):
        _, va = su.datasets_for(su.spec_of(name), ctx)
        again = pickle.loads(pickle.dumps(va))
        assert np.array_equal(again.item(101)["x"], va.item(101)["x"])
    assert su.transform_fn(su.spec_of("F6"), ctx) is None


def test_the_check_catches_a_wrong_plant(ctx):
    sp = su.spec_of("F5b")
    col = rig.OAT_COL
    good = su.transform_fn(sp, ctx)
    # wrong size
    bad = lambda it: plant_oat(it, 1.0, ctx["sigma_oat"] * 1.5, ctx["std_fold"][col], col)  # noqa: E731
    with pytest.raises(AssertionError, match="expected"):
        su.verify_plant(sp, ctx, ctx["val"], TransformedDataset(ctx["val"], bad))
    # wrong channel
    bad = lambda it: plant_oat(it, 1.0, ctx["sigma_oat"], ctx["std_fold"][col], 19)  # noqa: E731
    with pytest.raises(AssertionError):
        su.verify_plant(sp, ctx, ctx["val"], TransformedDataset(ctx["val"], bad))
    # nothing planted
    with pytest.raises(AssertionError, match="nothing was checked|expected"):
        su.verify_plant(sp, ctx, ctx["val"], TransformedDataset(ctx["val"], None))
    # after-flights planted too
    bad = lambda it: dict(good(dict(it, y_binary=1)), y_binary=it["y_binary"])  # noqa: E731
    with pytest.raises(AssertionError):
        su.verify_plant(sp, ctx, ctx["val"], TransformedDataset(ctx["val"], bad))
    # F6: a flight that the rule removes is still there, or one that stays is missing
    f6 = su.spec_of("F6")
    with pytest.raises(AssertionError, match="not the kept flights"):
        su.verify_plant(f6, ctx, ctx["val"], TransformedDataset(ctx["val"], None))
    kept = su.kept_ids(f6, ctx["val"].ids, ctx)
    with pytest.raises(AssertionError, match="not the kept flights"):
        su.verify_plant(f6, ctx, ctx["val"], TransformedDataset(ctx["val"], None, ids=kept[1:]))
    # F7 with the wrong end shift
    f7 = su.spec_of("F7a")
    c3 = rig.CHANNELS.index("E1 CHT1")
    bad = lambda it: plant_drift(it, 2.0, ctx["sigma_dev"][c3], ctx["std_fold"][c3], c3)  # noqa: E731
    with pytest.raises(AssertionError, match="expected"):
        su.verify_plant(f7, ctx, ctx["val"], TransformedDataset(ctx["val"], bad))


def test_the_limits_of_the_smoke_run_cut_after_the_rule(ctx):
    sp = su.spec_of("F6")
    tr, va = su.datasets_for(sp, ctx, limit_train=10, limit_val=6)
    kept_tr = su.kept_ids(sp, ctx["train"].ids, ctx)
    assert tr.ids == kept_tr[:10] and len(va) == 6
    tr5, _ = su.datasets_for(su.spec_of("F5a"), ctx, limit_train=10)
    assert tr5.ids == ctx["train"].ids[:10]


def test_describe_and_counts_say_what_was_done(ctx):
    d = su.describe(su.spec_of("F5a"), ctx)
    assert d["k"] == 0.5 and d["channel"] == "OAT" and d["shift_raw"] == pytest.approx(0.5 * ctx["sigma_oat"]) and d["shift_z"] == pytest.approx(d["shift_raw"] / ctx["std_fold"][rig.OAT_COL])
    d = su.describe(su.spec_of("F7c"), ctx)
    assert d["channel"] == "volt1" and d["channel_id"] == 9 and d["f7_sigma"] == 1.0
    d = su.describe(su.spec_of("F6"), ctx)
    assert d["median_duration"] == ctx["median_duration"]
    c = su.counts(su.spec_of("F6"), ctx)
    assert c["train"]["n"] == 48 and c["train"]["n_kept"] + c["train"]["n_removed"] == 48
    assert c["val"]["before_kept"] + c["val"]["after_kept"] == c["val"]["n_kept"]
    c5 = su.counts(su.spec_of("F5a"), ctx)
    assert c5["train"]["n_removed"] == 0 and c5["val"]["before_kept"] == 12


def test_verify_plant_knows_the_smoke_limit():
    c = rig.make_ctx(range(0, 130), range(200, 280))
    for name in ("F5a", "F6", "F7a"):
        sp = su.spec_of(name)
        tr, _ = su.datasets_for(sp, c, 64, 64)
        assert su.verify_plant(sp, c, c["train"], tr, limit=64) >= 8
        with pytest.raises(AssertionError, match="not the kept flights"):
            su.verify_plant(sp, c, c["train"], tr)  # without the limit the cut is not the full set
