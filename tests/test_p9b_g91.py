"""P9B: grounding/g91.py. Small trial counts here (seconds); the real gate has 1,000 trials and runs on the laptop (scripts/run_p9b.sh)."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from grounding import g91

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def test_design_constants_are_the_ones_of_dec69_and_the_plan():
    assert g91.WINDOW == (0.88, 0.92)
    assert g91.N_TRIALS == 1000
    assert (g91.N_CAL, g91.N_TEST, g91.K, g91.SEED, g91.ALPHA, g91.Z_SD) == (500, 500, 19, 0, 0.1, 2.0)
    assert [(k, v) for k, _, v in g91.CELLS] == [("aps", 1.0), ("aps", 0.5), ("aps", 2.0), ("lac", 1.0), ("lac", 0.5), ("lac", 2.0), ("rul", 0.0), ("rul", 5.0)]
    assert g91.BROKEN == (None, "aps_mismatch", "lac_level", "rul_half")


def test_alpha_is_the_plan_constant_when_the_config_exists():
    cfg = REPO / "configs" / "plan_constants.yaml"
    if not cfg.is_file():
        pytest.skip("configs/plan_constants.yaml is not in this checkout")
    import yaml

    assert float(yaml.safe_load(cfg.read_text(encoding="utf-8"))["service"]["CONFORMAL_ALPHA"]) == g91.ALPHA


def test_smoke_run_has_the_record_shape_and_is_deterministic():
    a = g91.run(n_trials=25)
    b = g91.run(n_trials=25)
    assert a == b
    assert a["schema"] == "p9_g91/1" and a["gate"] == "G9.1" and a["window"] == [0.88, 0.92] and a["broken"] is None
    assert len(a["cells"]) == 8 and a["n_trials"] == 25
    for c in a["cells"]:
        assert set(c) >= {"procedure", "variant", "parameter", "n_trials", "mean_coverage", "sd_coverage", "min_coverage", "max_coverage", "mean_size_or_width", "in_window"}
        assert c["min_coverage"] <= c["mean_coverage"] <= c["max_coverage"]
    json.dumps(a, allow_nan=False)


def test_the_correct_design_passes_in_every_cell():
    r = g91.run(n_trials=40)
    assert r["ok"], [(c["procedure"], c["variant"], round(c["mean_coverage"], 4)) for c in r["cells"]]
    for c in r["cells"]:
        assert abs(c["mean_coverage"] - 0.9) < 0.012


def test_the_check_can_fail_for_each_sabotaged_procedure():
    """Self-test of the gate: a wrong procedure must leave the window in at least one cell of its kind."""
    out = {b: g91.run(n_trials=40, broken=b) for b in g91.BROKEN if b}
    for b, r in out.items():
        assert not r["ok"], b
    lac = {c["variant"]: c for c in out["lac_level"]["cells"] if c["procedure"] == "lac"}
    assert all(not c["in_window"] and c["mean_coverage"] > 0.92 for c in lac.values())          # level alpha / 2 gives about 0.95
    rul = [c for c in out["rul_half"]["cells"] if c["procedure"] == "rul"]
    assert all(not c["in_window"] and c["mean_coverage"] < 0.8 for c in rul)                     # half the quantile gives about 0.6
    aps = [c for c in out["aps_mismatch"]["cells"] if c["procedure"] == "aps"]
    assert any(not c["in_window"] for c in aps)                                                  # U = 1 on the test side only; not every cell leaves the window
    # a sabotage of one kind does not move the cells of the other kinds
    assert all(c["in_window"] for c in out["lac_level"]["cells"] if c["procedure"] != "lac")


def test_unknown_sabotage_name_is_refused():
    with pytest.raises(ValueError):
        g91.run(n_trials=2, broken="nope")


def test_trials_are_independent_streams_of_the_documented_seed():
    c = g91.CELLS.index(("lac", "calibrated", 1.0))
    a = g91.trial("lac", 1.0, np.random.default_rng([0, 3, c]))
    b = g91.trial("lac", 1.0, np.random.default_rng([0, 3, c]))
    d = g91.trial("lac", 1.0, np.random.default_rng([0, 4, c]))
    assert a == b and a != d


def test_main_writes_the_record_and_the_exit_code_follows_ok(tmp_path, capsys):
    out = tmp_path / "res" / "g.json"
    rc = g91.main(["--out", str(out), "--trials", "20"])
    assert rc == 0
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert rec["ok"] is True and rec["n_trials"] == 20
    assert "G9.1: PASS" in capsys.readouterr().out
    assert not list(out.parent.glob("*.tmp"))


def test_main_exit_code_is_1_when_a_cell_is_out(tmp_path, monkeypatch, capsys):
    real = g91.run
    monkeypatch.setattr(g91, "run", lambda n_trials=g91.N_TRIALS: real(n_trials=n_trials, broken="lac_level"))
    rc = g91.main(["--out", str(tmp_path / "g.json"), "--trials", "20"])
    assert rc == 1
    assert "G9.1: FAIL" in capsys.readouterr().out
    assert json.loads((tmp_path / "g.json").read_text(encoding="utf-8"))["ok"] is False
