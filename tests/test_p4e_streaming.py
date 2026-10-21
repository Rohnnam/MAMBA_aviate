"""P4E. Tests of models/streaming.py (the StateBundle, step, finalize, serialize, deserialize) and of the P4E checks. CPU, 'ref' mixer.
The phase machine is the real one (data/phases.py). The model is small (d_model 32). The flights are synthetic, with the phase ids made by the same machine."""
import copy
import io
import json

import numpy as np
import pytest
import torch

from data.phases import N_PHASES, PhaseConfig, PhaseMachine
from models import fleetstate as fs
from models.streaming import StateBundle, StreamingModel, same_bundle, phase_to_tensors, tensors_to_phase
from tests.test_p3_models import SIZES, make_inputs
from tests.test_p4a_fleetstate import randomize
from train import p4_checks as chk

BASE = dict(FIELD_WINDOW_S=60, IAS_TAXI_MAX_KT=40, H_TAXI_MAX_FT=100, H_TAKEOFF_MAX_FT=300, H_CRUISE_MIN_FT=700, VSPD_LEVEL_FPM=300, CONFIRM_S=15)
REV3 = dict(BASE, LOGIC_REV=3, GROUND_CONFIRM_S=30, TREND_S=5)


def cfg(rev=3):
    return PhaseConfig.from_thresholds(REV3 if rev == 3 else BASE)


def profile(nan_every=0):
    """taxi, take-off roll, climb, cruise, descent, landing roll, taxi. (alt ft, ias kt, vspd ft/min), one row per second."""
    alt, ias, vs = [], [], []

    def seg(n, a0, a1, i0, i1, v):
        for k in range(n):
            f = k / max(n - 1, 1)
            alt.append(a0 + (a1 - a0) * f)
            ias.append(i0 + (i1 - i0) * f)
            vs.append(v)

    seg(80, 1000, 1000, 3, 3, 0)
    seg(30, 1000, 1000, 5, 70, 0)
    seg(100, 1000, 3000, 70, 90, 1200)
    seg(60, 3000, 3000, 110, 110, 0)
    seg(100, 3000, 1000, 100, 70, -1200)
    seg(40, 1000, 1000, 65, 20, 0)
    seg(80, 1000, 1000, 5, 3, 0)
    raw = np.stack([alt, ias, vs], axis=1).astype(np.float64)
    if nan_every:
        raw[::nan_every, :] = np.nan
        raw[3::7, 2] = np.nan
    return raw


def js(d):
    return json.dumps(d, sort_keys=True)  # NaN is written as NaN


def phases_of(raw, c):
    pm = PhaseMachine(c)
    return [pm.step(*r) for r in raw]


def flight(raw, c, seed=0):
    t = raw.shape[0]
    inp = make_inputs([t], seed=seed)
    inp["phase"] = torch.tensor([phases_of(raw, c)], dtype=torch.long)
    return inp


def a3(d=32, seed=0, w=6, ssm="mamba1", phase_delta=True, after=(2, 4), randomize_e_p=True):
    torch.manual_seed(seed)
    kw = dict(headdim=16, d_state=64) if ssm == "mamba2" else {}
    m = fs.FleetState(SIZES, d_model=d, backend="ref", swa_after=after, swa_window=w, swa_heads=4, name="A3", phase_delta=phase_delta, ssm=ssm, **kw).eval()
    randomize(m)
    if phase_delta and randomize_e_p:
        chk._randomize_e_p(m)
    return m


@pytest.fixture(scope="module")
def world():
    c = cfg()
    raw = profile(nan_every=0)
    return c, raw, flight(raw, c)


# ---------------------------------------------------------------------------------------------- stream = parallel
def test_stream_equals_parallel_and_phases_equal_training(world, constants):
    c, raw, inp = world
    sm = StreamingModel(a3(), c)
    res = chk.check_g4e1(sm, [(inp, raw)], constants["TOL_REL_EQUIV"])
    assert res["pass"], res
    assert res["phases_equal_to_training_path"]
    assert len(set(phases_of(raw, c))) >= 4  # the profile really goes through the phases


def test_stream_with_missing_values(constants):
    c = cfg()
    raw = profile(nan_every=11)
    inp = flight(raw, c)
    sm = StreamingModel(a3(), c)
    assert chk.check_g4e1(sm, [(inp, raw)], constants["TOL_REL_EQUIV"])["pass"]


def test_mamba2_stream_equals_parallel(world, constants):
    c, raw, inp = world
    sm = StreamingModel(a3(ssm="mamba2"), c)
    assert chk.check_g4e1(sm, [(inp, raw)], constants["TOL_REL_EQUIV"])["pass"]


def test_model_without_phase_delta_needs_no_raw_phase(world, constants):
    c, raw, inp = world
    m = a3(phase_delta=False, after=())
    sm = StreamingModel(m, c)
    b = sm.new_bundle()
    row = {k: v[:, 0] for k, v in inp.items() if k.startswith(("x_", "m_"))}
    out, b = sm.step(row, b)
    assert out["phase"] is None and b.step_count == 1
    assert repr(b.phase) == repr(sm.new_bundle().phase)  # the phase machine is not stepped (NaN != NaN, so compare the text)


def test_model_with_phase_delta_needs_raw_phase(world):
    c, raw, inp = world
    sm = StreamingModel(a3(), c)
    row = {k: v[:, 0] for k, v in inp.items() if k.startswith(("x_", "m_"))}
    with pytest.raises(KeyError):
        sm.step(row, sm.new_bundle())
    row["raw_phase"] = torch.zeros(2)
    with pytest.raises(ValueError):
        sm.step(row, sm.new_bundle())


def test_step_does_not_change_the_input_bundle(world):
    c, raw, inp = world
    sm = StreamingModel(a3(), c)
    b0 = sm.new_bundle()
    keep = copy.deepcopy(b0)
    row = {k: v[:, 0] for k, v in inp.items() if k.startswith(("x_", "m_"))}
    row["raw_phase"] = torch.as_tensor(raw[0])
    _, b1 = sm.step(row, b0)
    assert same_bundle(b0, keep) and b1.step_count == 1 and not same_bundle(b0, b1)


# ---------------------------------------------------------------------------------------------- zero state, reset
def test_new_bundle_is_zero_and_reset_gives_a_fresh_flight(world):
    c, raw, inp = world
    sm = StreamingModel(a3(), c)
    b = sm.new_bundle()
    assert float(b.state["sum"].abs().sum()) == 0.0 and float(b.state["count"].sum()) == 0.0 and b.step_count == 0
    first, _, _ = chk.stream_flight(sm, inp, raw, stop=50)
    again = sm.reset()
    assert same_bundle(again, b)
    second, _, _ = chk.stream_flight(sm, inp, raw, bundle=again, stop=50)
    assert same_bundle(first, second)  # a second flight does not see the first


# ---------------------------------------------------------------------------------------------- serialize
def test_serialize_in_the_middle_and_continue_is_exact(world):
    c, raw, inp = world
    m = a3()
    sm, other = StreamingModel(m, c), StreamingModel(m, c)
    res = chk.check_g4e2(sm, other, [(inp, raw)])
    assert res["pass"], res
    assert res["cut_steps"] == [raw.shape[0] // 2]


def test_roundtrip_of_a_bundle_is_exact(world):
    c, raw, inp = world
    sm = StreamingModel(a3(), c)
    b, _, _ = chk.stream_flight(sm, inp, raw, stop=200)
    back = sm.deserialize(sm.serialize(b))
    assert same_bundle(b, back)
    assert isinstance(back, StateBundle) and back.step_count == 200


def test_size_does_not_depend_on_the_number_of_steps(world):
    c, raw, inp = world
    sm = StreamingModel(a3(), c)
    res = chk.check_g4e3(sm, inp, raw, steps=(10, 70, 400))
    assert res["pass"] and res["same_as_zero_bundle"], res
    assert len(set(res["bytes"].values())) == 1


def test_phase_state_roundtrips_with_nan(world):
    c, raw, inp = world
    pm = PhaseMachine(c)
    for r in raw[:5]:
        pm.step(float("nan"), float("nan"), float("nan"))
    sd = pm.state_dict()
    back = tensors_to_phase(phase_to_tensors(sd, c.field_window_s))
    assert js(back) == js(sd)
    for r in raw[:90]:
        pm.step(*r)
    sd = pm.state_dict()
    assert js(tensors_to_phase(phase_to_tensors(sd, c.field_window_s))) == js(sd)
    with pytest.raises(ValueError):
        phase_to_tensors(sd, 10)


def test_a_bundle_of_another_model_is_rejected(world):
    c, raw, inp = world
    sm = StreamingModel(a3(), c)
    data = sm.serialize(sm.new_bundle())
    other = StreamingModel(a3(seed=5), c)
    with pytest.raises(ValueError):
        other.deserialize(data)
    with pytest.raises(ValueError):
        other.step({}, sm.new_bundle())
    with pytest.raises(ValueError):
        other.finalize(sm.new_bundle())


def test_other_phase_thresholds_are_rejected(world):
    c, raw, inp = world
    m = a3()
    data = StreamingModel(m, c).serialize(StreamingModel(m, c).new_bundle())
    c2 = PhaseConfig.from_thresholds(dict(REV3, CONFIRM_S=16))
    with pytest.raises(ValueError):
        StreamingModel(m, c2).deserialize(data)


def test_garbage_and_wrong_shapes_are_rejected(world):
    c, raw, inp = world
    m = a3()
    sm = StreamingModel(m, c)
    with pytest.raises(Exception):
        sm.deserialize(b"not a bundle")
    buf = io.BytesIO()
    torch.save({"x": torch.zeros(2)}, buf)
    with pytest.raises(ValueError):
        sm.deserialize(buf.getvalue())
    payload = sm._payload(sm.new_bundle())
    payload["state"]["sum"] = torch.zeros(1, 7)
    buf = io.BytesIO()
    torch.save(payload, buf)
    with pytest.raises(ValueError):
        sm.deserialize(buf.getvalue())
    payload = sm._payload(sm.new_bundle())
    payload["format"] = 99
    buf = io.BytesIO()
    torch.save(payload, buf)
    with pytest.raises(ValueError):
        sm.deserialize(buf.getvalue())


def test_finalize_is_the_running_mean(world):
    c, raw, inp = world
    sm = StreamingModel(a3(), c)
    b, out, _ = chk.stream_flight(sm, inp, raw, stop=40)
    assert torch.equal(sm.finalize(b), out["R"])
    assert torch.allclose(sm.finalize(b), b.state["sum"] / 40.0)
    assert sm.finalize(sm.new_bundle()).shape == (1, 32) and float(sm.finalize(sm.new_bundle()).abs().sum()) == 0.0


# ---------------------------------------------------------------------------------------------- the checks can fail
def test_g4e1_fails_when_the_phases_differ(world, constants):
    c, raw, inp = world
    bad = dict(inp)
    bad["phase"] = (inp["phase"] + 1) % N_PHASES
    res = chk.check_g4e1(StreamingModel(a3(), c), [(bad, raw)], 10.0)
    assert not res["pass"] and not res["phases_equal_to_training_path"]


def test_g4e1_fails_when_the_stream_is_wrong(world, constants):
    c, raw, inp = world
    sm = StreamingModel(a3(), c)
    real = sm.step

    def broken(row, bundle, valid=None):
        row = dict(row)
        row["x_monitoring"] = row["x_monitoring"] + 0.5
        return real(row, bundle, valid)

    sm.step = broken
    assert not chk.check_g4e1(sm, [(inp, raw)], 1e-3)["pass"]


def test_g4e2_fails_when_a_counter_is_lost(world):
    c, raw, inp = world
    m = a3()
    sm, other = StreamingModel(m, c), StreamingModel(m, c)
    real = other.deserialize

    def lossy(data):
        b = real(data)
        return StateBundle(state=b.state, phase=b.phase, step_count=0, meta=b.meta)

    other.deserialize = lossy
    assert not chk.check_g4e2(sm, other, [(inp, raw)])["pass"]


def test_g4e2_fails_when_the_phase_state_is_lost(world):
    c, raw, inp = world
    m = a3()
    sm, other = StreamingModel(m, c), StreamingModel(m, c)
    real = other.deserialize

    def lossy(data):
        b = real(data)
        return StateBundle(state=b.state, phase=PhaseMachine(c).state_dict(), step_count=b.step_count, meta=b.meta)

    other.deserialize = lossy
    assert not chk.check_g4e2(sm, other, [(inp, raw)])["pass"]


def test_g4e3_fails_when_the_size_grows(world):
    c, raw, inp = world

    class Growing(StreamingModel):
        def serialize(self, bundle):
            return super().serialize(bundle) + b"x" * bundle.step_count

    res = chk.check_g4e3(Growing(a3(), c), inp, raw, steps=(10, 70, 400))
    assert not res["pass"]


# ---------------------------------------------------------------------------------------------- records
def test_r4e1_sizes_grow_with_d_model(world):
    c, raw, inp = world
    m32 = a3(d=32)
    m64 = chk.variant_of(m32, d_model=64).eval()
    sizes = chk.record_r4e1({"d32": m32, "d64": m64}, c)
    assert sizes["d64"] > sizes["d32"] > 0
    m2 = a3(ssm="mamba2")
    m2b = chk.variant_of(m2, d_model=64)
    assert m2b.config["ssm"] == "mamba2" and m2b.config["headdim"] == 16 and m2b.d_model == 64


def test_the_stream_bytes_are_the_tensor_bytes_plus_a_small_overhead(world):
    c, raw, inp = world
    sm = StreamingModel(a3(), c)
    b = sm.new_bundle()
    n = StreamingModel.tensor_bytes(b, c.field_window_s)
    total = len(sm.serialize(b))
    assert n < total < n + 20000


def test_main_accepts_sub_e():
    import inspect
    assert "E" in inspect.getsource(chk.main) and chk.run_sub_e
