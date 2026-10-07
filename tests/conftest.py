"""Shared test helpers. Constants come from configs/plan_constants.yaml (the single source)."""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_constants():
    data = yaml.safe_load((ROOT / "configs" / "plan_constants.yaml").read_text())
    flat = {}
    for section in data.values():
        for name, value in section.items():
            if name in flat:
                raise ValueError(f"duplicate constant name: {name}")
            flat[name] = value
    return flat


@pytest.fixture(scope="session")
def constants():
    return load_constants()


@pytest.fixture(scope="session")
def rel_err():
    """PLAN 4.3: relative error = max|a - b| / (max|b| + 1e-8)."""

    def _rel_err(a, b):
        a = a.detach().float().cpu()
        b = b.detach().float().cpu()
        return ((a - b).abs().max() / (b.abs().max() + 1e-8)).item()

    return _rel_err
