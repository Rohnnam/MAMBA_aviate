"""P3.7. The search rule and one trial, on CPU. The real search (GPU, longest DEV flight) runs on the laptop."""
import math

import pytest
import torch

from data.datasets import collate_ngafid
from tests.p3_synth import GROUP_SIZES, Dummy, SynthDS, make_groups, make_store
from train import batch_size_search as bs


class FakeOOM(torch.cuda.OutOfMemoryError):
    pass


def attempt_factory(limit, calls):
    def attempt(b):
        calls.append(b)
        return {"batch_size": b, "ok": b <= limit, "error": None if b <= limit else "out of memory"}
    return attempt


@pytest.mark.parametrize("limit,want", [(100, 32), (31, 16), (16, 16), (15, 8), (7, 4), (4, 4), (3, None)])
def test_search_takes_the_largest_that_fits(limit, want):
    calls = []
    chosen, trials = bs.search([32, 16, 8, 4], attempt_factory(limit, calls))
    assert chosen == want
    assert calls == [b for b in [32, 16, 8, 4] if b >= (want or 0)] if want else calls == [32, 16, 8, 4]
    assert len(trials) == len(calls)


def test_longest_dev_flight_ignores_the_holdout():
    s = make_store()
    for i, h in s.headers.items():
        h.length = 100 + i
    longest_hold = max(s.holdout)
    s.headers[longest_hold].length = 10**6  # the longest flight of all is in the HOLDOUT. It must not be chosen.
    mi, n = bs.longest_dev_flight(s)
    assert mi == max(s.dev) and n == 100 + max(s.dev)


def make_batch(b):
    ds = SynthDS(n=4)
    return collate_ngafid([ds[0]] * b)


def trial(model_fn, b=4, **kw):
    bs.GROUPS_HOLDER["groups"] = make_groups()
    return bs.try_batch_size(model_fn, make_batch(b), None, "cpu", **kw)


def test_a_trial_that_fits_is_ok():
    r = trial(lambda: Dummy(GROUP_SIZES), steps=3, precision="fp32")
    assert r["ok"] and r["error"] is None and r["batch_size"] == 4 and r["seconds_per_step"] > 0


def test_a_trial_runs_the_optimizer_steps():
    seen = {"steps": 0}

    class Counting(Dummy):
        def forward(self, inputs):
            seen["steps"] += 1
            return super().forward(inputs)

    trial(lambda: Counting(GROUP_SIZES), steps=3, precision="fp32")
    assert seen["steps"] == 3


def test_oom_is_a_failed_trial_not_a_crash():
    class Boom(Dummy):
        def forward(self, inputs):
            raise FakeOOM("CUDA out of memory. Tried to allocate")

    r = trial(lambda: Boom(GROUP_SIZES), precision="fp32")
    assert not r["ok"] and r["error"] == "out of memory"


def test_a_runtime_error_with_oom_text_counts_as_oom():
    class Boom(Dummy):
        def forward(self, inputs):
            raise RuntimeError("CUDA error: out of memory")

    assert trial(lambda: Boom(GROUP_SIZES), precision="fp32")["error"] == "out of memory"


def test_another_error_is_not_hidden():
    class Bug(Dummy):
        def forward(self, inputs):
            raise ValueError("a bug")

    with pytest.raises(ValueError):
        trial(lambda: Bug(GROUP_SIZES), precision="fp32")


def test_defaults_are_the_plan_values():
    assert bs.PROXY == {"d_model": 128, "n_blocks": 6}
    from models.registry import load_constants

    assert load_constants()["training"]["BATCH_SIZE_CANDIDATES"] == [32, 16, 8, 4]


def test_a_trial_changes_the_weights():
    model = Dummy(GROUP_SIZES)
    before = [p.detach().clone() for p in model.parameters()]
    assert trial(lambda: model, steps=2, precision="fp32")["ok"]
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
