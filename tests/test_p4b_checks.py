"""P4B. The whole run of `python -m train.p4_checks --sub B` on synthetic data (CPU). The real-data run is done on the laptop."""
import json

from tests.test_p4a_checks import world  # noqa: F401  (fixture)
from train import p4_checks as pc


def test_run_sub_b_writes_the_result_and_the_run_directory(world):
    r = pc.run_sub_b(n_flights=2, out=str(world / "out" / "P4B.json"), device="cpu")
    saved = json.loads((world / "out" / "P4B.json").read_text())
    assert set(saved["checks"]) == {"G4B.1", "G4B.2", "G4B.3"} and saved["model"] == "A2"
    assert saved["swa"] == {"swa_after": [2, 4], "swa_window": 128, "swa_heads": 4}
    assert all(saved["checks"][k]["pass"] for k in saved["checks"]) and saved["pass"] is True and r["pass"] is True
    assert saved["checks"]["G4B.1"]["length"] == 3 * 128
    assert saved["checks"]["G4B.3"]["n_flights"] == 2 and len(saved["checks"]["G4B.3"]["flight_ids"]) == 2
    rec = saved["records"]["I4B.1"]
    assert rec["steps"] == 20 and rec["losses_finite"] is True and "error" not in rec
    assert (world / "runs" / "P4B_smoke_A2" / "metrics.json").exists() or (world / "runs" / "P4B_smoke_A2").exists()


def test_a_failed_smoke_run_is_a_record_and_not_a_gate(world, monkeypatch):
    from train import train_ngafid as tt

    def boom(*a, **k):
        raise RuntimeError("out of memory (simulated)")

    monkeypatch.setattr(tt, "fit", boom)
    r = pc.run_sub_b(n_flights=1, out=str(world / "out" / "P4B.json"), device="cpu")
    assert "error" in r["records"]["I4B.1"] and r["pass"] is True


def test_main_dispatches_sub_b(world, monkeypatch):
    monkeypatch.setattr(pc, "run_sub_b", lambda *a, **k: {"pass": True})
    assert pc.main(["--sub", "B"]) == 0
    monkeypatch.setattr(pc, "run_sub_b", lambda *a, **k: {"pass": False})
    assert pc.main(["--sub", "B"]) == 3
