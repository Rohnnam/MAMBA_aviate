"""P4C. The whole run of `python -m train.p4_checks --sub C` on synthetic data (CPU). The real-data run is done on the laptop."""
import json

from tests.test_p4a_checks import world  # noqa: F401  (fixture)
from train import p4_checks as pc


def test_run_sub_c_writes_the_result(world, monkeypatch):
    monkeypatch.setattr(pc, "SMOKE_STEPS", 20)
    r = pc.run_sub_c(n_flights=2, out=str(world / "out" / "P4C.json"), device="cpu")
    saved = json.loads((world / "out" / "P4C.json").read_text())
    assert set(saved["checks"]) == {"G4C.1", "G4C.2", "G4C.3"} and saved["model"] == "A3"
    assert all(saved["checks"][k]["pass"] for k in saved["checks"]) and saved["pass"] is True and r["pass"] is True
    g1 = saved["checks"]["G4C.1"]
    assert g1["n_flights"] == 2 and g1["e_p_sd"] == 2.0 and g1["effect_over_worst_error"] > 100
    assert saved["checks"]["G4C.2"]["n_tables"] == 6 and saved["checks"]["G4C.3"]["weights_equal"] is True
    rr = saved["records"]["R4C.1"]
    assert rr["epoch_time_ratio_A3_over_A2"] > 0 and rr["A2"]["losses_finite"] and rr["A3"]["losses_finite"] and rr["A3"]["epochs_timed"] >= 1
    fb = saved["records"]["FB4C.1"]
    assert fb["uses_scan_ref"] is True and fb["trigger"] == (fb["ratio"] > 4)  # on CPU the ref scan is used


def test_a_failed_timing_run_is_a_record_and_not_a_gate(world, monkeypatch):
    from train import train_ngafid as tt

    def boom(*a, **k):
        raise RuntimeError("out of memory (simulated)")

    monkeypatch.setattr(tt, "fit", boom)
    r = pc.run_sub_c(n_flights=1, out=str(world / "out" / "P4C.json"), device="cpu")
    rec = r["records"]["R4C.1"]
    assert "error" in rec and [a["batch_size"] for a in rec["attempts"]] == [16, 8] and r["pass"] is True
    assert r["records"]["FB4C.1"]["trigger"] is False


def test_main_dispatches_sub_c(world, monkeypatch):
    monkeypatch.setattr(pc, "run_sub_c", lambda *a, **k: {"pass": True})
    assert pc.main(["--sub", "C"]) == 0
    monkeypatch.setattr(pc, "run_sub_c", lambda *a, **k: {"pass": False})
    assert pc.main(["--sub", "C"]) == 3
