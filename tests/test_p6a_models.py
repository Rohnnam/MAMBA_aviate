"""P6.1, P6.2. F1 and F2 parameter counts and forward pass (DEC-50 c). CPU, reference backend."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch

from data.datasets import collate_ncmapss
from models.ncmapss_models import build_rul_model, ncmapss_inputs
from models.p6_models import EXPECTED_PARAMS, N_HEALTH, P6Dataset, build_p6_model
from p6_synth import make_store


def test_parameter_counts_match_dec50():
    fstar_n = build_rul_model("fstar", 37.6, 22.6, backend="ref")
    f1, f2 = build_p6_model("f1", 37.6, 22.6, backend="ref"), build_p6_model("f2", 37.6, 22.6, backend="ref")
    assert fstar_n.n_params == 207_105  # DEC-47 preflight
    assert f2.n_params == EXPECTED_PARAMS["f2"] == fstar_n.n_params
    assert f1.n_params == EXPECTED_PARAMS["f1"] == fstar_n.n_params - 26 * 64 == 205_441


def test_f1_and_f2_record_their_groups():
    assert build_p6_model("f1", 0.0, 1.0, backend="ref").config["input_groups"] == {"operational": 4, "monitoring": 1, "mixed": 0}
    assert build_p6_model("f2", 0.0, 1.0, backend="ref").config["input_groups"] == {"operational": 4, "monitoring": 14, "mixed": 0}


def test_forward_runs_and_gives_one_rul_per_cycle(tmp_path):
    store, stats = make_store(tmp_path)
    for variant in ("f1", "f2"):
        ds = P6Dataset(store, "train", stats["mean"], stats["std"], variant)
        model = build_p6_model(variant, 5.0, 2.0, backend="ref").eval()
        b = collate_ncmapss([ds[0], ds[1], ds[2]])
        with torch.no_grad():
            out = model(ncmapss_inputs(b))
        assert out["rul"].shape == (3,) and out["R"].shape == (3, 64)
        assert torch.isfinite(out["rul"]).all() and N_HEALTH[variant] == model.config["input_groups"]["monitoring"]
