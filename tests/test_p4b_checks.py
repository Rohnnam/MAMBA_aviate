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
    assert rec["steps"] == 20 and rec["losses_finite"] is True and "error" not in rec and rec["fits_at_batch_size"] == 16
    assert (world / "runs" / "P4B_smoke_A2").exists()


def test_a_failed_smoke_run_is_a_record_and_not_a_gate(world, monkeypatch):
    from train import train_ngafid as tt

    def boom(*a, **k):
        raise RuntimeError("out of memory (simulated)")

    monkeypatch.setattr(tt, "fit", boom)
    r = pc.run_sub_b(n_flights=1, out=str(world / "out" / "P4B.json"), device="cpu")
    rec = r["records"]["I4B.1"]
    assert "error" in rec and rec["fits_at_batch_size"] is None and r["pass"] is True
    assert [a["batch_size"] for a in rec["attempts"]] == [16, 8, 4]


def test_smoke_falls_back_to_a_smaller_batch_size_and_takes_a_free_run_id(world, monkeypatch):
    from train import train_ngafid as tt

    (world / "runs" / "P4B_smoke_A2").mkdir(parents=True)  # a crashed earlier attempt
    real = tt.fit

    def fit(model, tr, va, groups, cfg, d, device=None, **k):
        if cfg.batch_size > 8:
            raise RuntimeError("CUDA out of memory (simulated)")
        return real(model, tr, va, groups, cfg, d, device=device, **k)

    monkeypatch.setattr(tt, "fit", fit)
    r = pc.run_sub_b(n_flights=1, out=str(world / "out" / "P4B.json"), device="cpu")
    rec = r["records"]["I4B.1"]
    assert rec["fits_at_batch_size"] == 8 and [a["ok"] for a in rec["attempts"]] == [False, True]
    assert rec["attempts"][0]["run_dir"] == "P4B_smoke_A2_r2" and rec["attempts"][1]["run_dir"] == "P4B_smoke_A2_r3"


def test_open_runlog_takes_the_first_free_id(tmp_path):
    made = []

    class Log:
        def __init__(self, rid, meta, root="runs"):
            if rid in ("x", "x_r2"):
                raise FileExistsError(rid)
            made.append(rid)

    log, rid = pc._open_runlog(Log, "x", {})
    assert rid == "x_r3" and made == ["x_r3"]
