"""P5.12, Table E3 (train/p5_e3.py) on synthetic data (CPU; the GPU parts run on the laptop)."""
import numpy as np
import pytest
import torch

from models import fleetstate as fs
from tests.test_p3_models import SIZES
from train import p5_e3 as e3


def small_fstar(seed=0):
    torch.manual_seed(seed)
    return fs.FleetState(SIZES, d_model=32, backend="ref").eval()


def test_the_transformer_step_equals_its_parallel_mode():
    torch.manual_seed(0)
    m = e3.CausalTransformer(n_in=10, d_model=32).eval()
    x = torch.randn(1, 24, 10)
    with torch.no_grad():
        par = m(x)
        cache = m.init_cache(24, "cpu")
        steps = torch.cat([m.step(x[:, t], cache).unsqueeze(1) for t in range(24)], dim=1)
    assert cache["pos"] == 24
    assert (par - steps).abs().max() / (par.abs().max() + 1e-8) < 1e-5


def test_the_transformer_is_causal():
    torch.manual_seed(0)
    m = e3.CausalTransformer(n_in=6, d_model=32).eval()
    x = torch.randn(1, 20, 6)
    y = x.clone()
    y[:, 12:] += 5.0
    with torch.no_grad():
        a, b = m(x), m(y)
    assert torch.allclose(a[:, :12], b[:, :12], atol=1e-6) and not torch.allclose(a[:, 12:], b[:, 12:], atol=1e-3)


def test_the_cache_has_the_size_of_a_global_kv_cache():
    m = e3.CausalTransformer(n_in=6, d_model=64)
    for n in (10, 100):
        # 4 layers x (K and V) x n steps x d_model floats of 4 bytes, plus the 8-byte position counter
        assert m.cache_bytes(m.init_cache(n, "cpu")) == 4 * 2 * n * 64 * 4 + 8
    assert (e3.BASE_LAYERS, e3.BASE_HEADS) == (4, 4)  # D23: 4 layers


def test_a_full_cache_raises():
    m = e3.CausalTransformer(n_in=6, d_model=32).eval()
    cache = m.init_cache(2, "cpu")
    with torch.no_grad():
        m.step(torch.zeros(1, 6), cache)
        m.step(torch.zeros(1, 6), cache)
        with pytest.raises(IndexError):
            m.step(torch.zeros(1, 6), cache)


def test_latency_stats_on_known_values():
    s = e3.latency_stats([1.0] * 100 + [3.0] * 100)
    assert s["n_steps"] == 200 and s["mean_ms"] == 2.0 and s["mean_first_100_ms"] == 1.0 and s["mean_last_100_ms"] == 3.0 and s["max_ms"] == 3.0
    assert abs(s["steps_per_second"] - 500.0) < 1e-9


def runners(device="cpu"):
    dev = torch.device(device)
    f = small_fstar()
    t = e3.CausalTransformer(2 * sum(SIZES.values()), d_model=32).eval()
    return e3.FStarRunner(f, SIZES, dev, n_rows=7), e3.TransformerRunner(t, SIZES, dev, n_rows=7)


def test_the_fstar_bundle_has_the_same_size_after_many_steps():
    f, _ = runners()
    f.start()
    at0 = f.state_bytes()
    for i in range(25):
        f.step(i)
    assert f.state_bytes() == at0 and at0["serialized_bytes"] > at0["tensor_bytes"] > 0


def test_the_transformer_runner_state_is_the_cache():
    _, t = runners()
    t.start(40)
    assert t.state_bytes()["serialized_bytes"] == t.model.cache_bytes(t.cache) == 4 * 2 * 40 * 32 * 4 + 8
    for i in range(40):
        t.step(i)
    assert t.cache["pos"] == 40


def test_release_frees_the_state():
    f, t = runners()
    f.start(); t.start(40)
    f.release(); t.release()
    assert f.bundle is None and t.cache is None


@pytest.mark.parametrize("which", [0, 1])
def test_measure_latency_on_the_cpu(which):
    r = runners()[which]
    s = e3.measure_latency(r, torch.device("cpu"), n_steps=30, warmup=3)
    assert s["n_steps"] == 30 and s["mean_ms"] > 0 and s["p99_ms"] >= s["median_ms"] > 0 and s["max_ms"] >= s["p99_ms"]


def test_memory_needs_a_gpu():
    with pytest.raises(RuntimeError):
        e3.measure_memory(runners()[0], torch.device("cpu"), 10)


def fake_result():
    mem = lambda n, ser, tens, pk, ms: {"length": n, "serialized_bytes_at_step_0": ser, "serialized_bytes": ser, "tensor_bytes": tens, "peak_above_baseline_mb": pk, "peak_total_mb": pk + 1, "baseline_mb": 1.0, "mean_ms_per_step": ms}  # noqa: E731
    lat = {"n_steps": 1000, "mean_ms": 2.0, "median_ms": 1.9, "p95_ms": 2.5, "p99_ms": 3.0, "max_ms": 4.0, "mean_first_100_ms": 1.8, "mean_last_100_ms": 2.2, "steps_per_second": 500.0}
    return {"settings": {"latency_steps": 1000, "warmup_steps": 50, "lengths": [1000, 4000], "batch": 1, "dtype": "float32", "baseline": {"layers": 4, "heads": 4, "ffn_mult": 4, "d_model": 64}},
            "params": {"fstar": 208980, "transformer": 200000}, "devices": {"cpu": {"name": "cpu", "torch_threads": 8, "fstar_backend": "ref"}, "cuda": {"name": "GPU", "torch_threads": None, "fstar_backend": "fused"}},
            "latency": {"F*": {"cpu": lat, "cuda": lat}, "transformer": {"cpu": lat, "cuda": lat}},
            "memory": {"F*": [mem(1000, 27000, 26000, 0.5, 3.0), mem(4000, 27000, 26000, 0.5, 3.0)],
                       "transformer": [mem(1000, 2048008, 2048008, 3.0, 1.5), mem(4000, 8192008, 8192008, 9.0, 2.5)]}}


def test_markdown_has_the_tables_and_the_caveats():
    md = e3.markdown(fake_result(), {"n_flights": 10, "max_rel_err": {"R": 1e-6, "binary_logit": 2e-6, "issue_logits": 3e-6}, "tolerance": 0.001})
    assert "# Table E3" in md and "| F* | CPU |" in md and "| transformer | GPU |" in md
    assert "| 1,000 | 27,000 | 27,000 | 26,000 |" in md and "| 4,000 |" in md and "2,048,008" in md
    assert "Stream against parallel (G5.3)" in md and "describe this code, not the two architectures in general" in md and "CPU peak memory is not measured" in md
    assert "208,980" in md and "random weights" in md


def test_markdown_without_a_gpu_says_so():
    r = fake_result()
    r["memory"], r["latency"] = {}, {k: {"cpu": v["cpu"]} for k, v in r["latency"].items()}
    r["devices"] = {"cpu": r["devices"]["cpu"]}
    assert "memory table was not measured" in e3.markdown(r)


def test_run_benchmark_runs_on_synthetic_sizes():
    res = e3.run_benchmark(SIZES, "A1x_d64_m1", 64, latency_steps=12, lengths=(15, 30), warmup=2, log=lambda m: None)
    assert set(res["latency"]) == {"F*", "transformer"} and "cpu" in res["latency"]["F*"]
    assert res["params"]["fstar"] > 0 and res["params"]["transformer"] > 0
    if torch.cuda.is_available():
        f = res["memory"]["F*"]
        assert [m["length"] for m in f] == [15, 30] and f[0]["serialized_bytes"] == f[1]["serialized_bytes"] == f[0]["serialized_bytes_at_step_0"]
        t = res["memory"]["transformer"]
        assert t[1]["serialized_bytes"] > t[0]["serialized_bytes"]
    else:
        assert res["memory"] == {} and res["fstar_state_bytes_at_step_0"]["serialized_bytes"] > 0
