"""P4A. The check functions of train/p4_checks.py, on synthetic data (CPU). The real-data run is done on the laptop."""
import math

import pytest
import torch

from models import fleetstate as fs
from tests.p3_synth import make_groups, GROUP_SIZES
from tests.test_p3_models import SIZES, make_inputs
from train import p4_checks as pc


def model(seed=0):
    torch.manual_seed(seed)
    return fs.FleetState(SIZES, d_model=32, backend="ref").eval()


def test_g4a1_passes_for_the_real_model():
    r = pc.check_g4a1(model(), make_inputs([12, 9, 15]))
    assert r["pass"] and r["heads_input_equals_pooled_health_output"] and r["differs_from_pooled_context_output"]


def test_g4a1_fails_when_a_head_reads_something_else():
    class Bad(fs.FleetState):
        def forward(self, inputs):
            h, mask = self.encode(inputs)
            r = self.pool(h, mask) + 0.1  # a head input that is not the pooled health output
            b, i = self._heads(r)
            return {"binary_logit": b, "issue_logits": i, "R": r}

    torch.manual_seed(0)
    r = pc.check_g4a1(Bad(SIZES, d_model=32, backend="ref").eval(), make_inputs([12, 9]))
    assert not r["pass"] and not r["heads_input_equals_pooled_health_output"]


def test_g4a2_passes_and_fails():
    groups = {"operational": torch.arange(0, 5), "monitoring": torch.arange(5, 21), "mixed": torch.arange(21, 23)}
    m = model()
    inp = make_inputs([10, 8])
    assert pc.check_g4a2(m, inp, groups)["pass"]
    bad = {**groups, "monitoring": torch.arange(3, 21)}  # channel 3 and 4 are operational too
    r = pc.check_g4a2(m, inp, bad)
    assert not r["pass"] and not r["indices_disjoint"]


def test_g4a3_passes_and_fails_by_tolerance():
    m = model()
    flights = [make_inputs([r], seed=s) for s, r in enumerate([14, 9])]
    ok = pc.check_g4a3(m, flights, 1e-3)
    assert ok["pass"] and ok["n_flights"] == 2 and ok["lengths"] == [14, 9] and set(ok["max_rel_err"]) == {"h", "R", "binary_logit", "issue_logits"}
    assert not pc.check_g4a3(m, flights, 0.0)["pass"]  # an exact match is not expected in float arithmetic


def test_g4a3_fails_for_a_broken_step_path():
    m = model()
    flights = [make_inputs([12])]
    orig = fs.FleetState.step

    def broken(self, row, state, valid=None):
        out, new = orig(self, row, state, valid)
        out["h"] = out["h"] * 1.5
        return out, new

    fs.FleetState.step = broken
    try:
        assert not pc.check_g4a3(m, flights, 1e-3)["pass"]
    finally:
        fs.FleetState.step = orig


def test_loss_decreases_rule():
    down = [2.0] * 10 + [1.5] * 80 + [1.0] * 10
    assert pc.loss_decreases(down) == (True, 2.0, 1.0)
    assert not pc.loss_decreases([1.0] * 100)[0]  # equal is not a decrease
    assert not pc.loss_decreases([1.0] * 10 + [2.0] * 90)[0]
    assert not pc.loss_decreases(down[:15])[0]  # too short
    assert not pc.loss_decreases([2.0] * 10 + [float("nan")] * 80 + [1.0] * 10)[0]
    assert pc.G4A4_STEPS == 100 and pc.G4A4_WINDOW == 10


def test_rel_err_matches_the_plan_formula():
    a, b = torch.tensor([1.0, 2.0]), torch.tensor([1.0, 4.0])
    assert pc.rel_err(a, b) == pytest.approx(2.0 / (4.0 + 1e-8))


# ---------------------------------------------------------------------------------------------- the whole run, on synthetic data
@pytest.fixture
def world(monkeypatch, tmp_path):
    import json  # noqa: F401
    from data import datasets as dd
    from data import ngafid as ng
    import train.batch_sizes as bsz
    import train.checks as chk
    import utils.runlog as rl
    from tests.p3_synth import SynthDS, make_store

    store = make_store()
    ds = SynthDS(n=80)
    monkeypatch.setattr(ng, "NgafidStore", lambda *a, **k: store)
    monkeypatch.setattr(dd, "fold_datasets", lambda s, kind, k, **kw: (ds, SynthDS(n=8, seed=1)))
    monkeypatch.setattr(dd, "channel_groups", lambda s: {g: torch.arange(a, b) for g, (a, b) in {"operational": (0, 3), "monitoring": (3, 7), "mixed": (7, 9)}.items()})
    monkeypatch.setattr(chk, "check_fold", lambda *a, **k: {})
    monkeypatch.setattr(bsz, "batch_size_for", lambda m: 16)
    real = rl.RunLog
    monkeypatch.setattr(rl, "RunLog", lambda rid, cfg, root="runs": real(rid, cfg, root=tmp_path / "runs"))
    monkeypatch.setattr(pc, "G4A4_STEPS", 20)
    return tmp_path


def test_run_sub_a_writes_the_result_and_the_run_directory(world):
    import json

    r = pc.run_sub_a(n_flights=3, out=str(world / "out" / "P4A.json"), device="cpu")
    saved = json.loads((world / "out" / "P4A.json").read_text())
    assert set(saved["checks"]) == {"G4A.1", "G4A.2", "G4A.3", "G4A.4"} and saved["model"] == "A1"
    assert saved["checks"]["G4A.1"]["pass"] and saved["checks"]["G4A.2"]["pass"] and saved["checks"]["G4A.3"]["pass"]
    assert saved["checks"]["G4A.3"]["n_flights"] == 3 and len(saved["checks"]["G4A.3"]["flight_ids"]) == 3
    assert saved["checks"]["G4A.4"]["steps"] == 20 and saved["pass"] == all(c["pass"] for c in saved["checks"].values())
    assert r["pass"] == saved["pass"]
    assert (world / "runs" / "P4A_g4a4_A1" / "metrics.json").exists()


def test_main_exit_code_follows_the_result(world, monkeypatch):
    monkeypatch.setattr(pc, "run_sub_a", lambda *a, **k: {"pass": True})
    assert pc.main(["--sub", "A"]) == 0
    monkeypatch.setattr(pc, "run_sub_a", lambda *a, **k: {"pass": False})
    assert pc.main(["--sub", "A"]) == 3
