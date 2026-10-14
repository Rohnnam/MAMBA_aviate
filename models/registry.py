"""P3.2. The model registry. Training scripts build a model from a config name through `build_model`.

A model class takes `inputs` (the dict of data.datasets.split_channels) and returns a dict with
`binary_logit` (B,), `issue_logits` (B, 19), and `R` (B, d). See models/vanilla.py.

`build_model(name, group_sizes=None, backend="auto")`
    group_sizes: {group: number of channels}. None reads configs/channels_ngafid.yaml.
    backend:     'auto', 'fused', or 'ref' (the mixer of the Mamba blocks).
    The model values come from configs/plan_constants.yaml. A caller cannot override them (PLAN: do not tune A0).

P4 and later phases add their names here. The registry never changes a name that exists.
"""
from __future__ import annotations

import importlib
from pathlib import Path

import yaml

from models.vanilla import A0

ROOT = Path(__file__).resolve().parents[1]
CONSTANTS_YAML = ROOT / "configs" / "plan_constants.yaml"

_BUILDERS: dict = {}


def register(name):
    """Decorator. `@register("X")` on a function `f(group_sizes, backend) -> model`."""

    def deco(fn):
        if name in _BUILDERS:
            raise ValueError(f"model name {name!r} is already registered")
        _BUILDERS[name] = fn
        return fn

    return deco


def model_names():
    return sorted(_BUILDERS)


def load_constants(path=None):
    return yaml.safe_load(Path(path or CONSTANTS_YAML).read_text(encoding="utf-8"))


def default_group_sizes(channels_path=None):
    """{group: number of channels} from configs/channels_ngafid.yaml."""
    from data.ngafid import load_channels

    _, groups = load_channels(channels_path)
    return {g: len(idx) for g, idx in groups.items()}


def build_model(name, group_sizes=None, backend="auto"):
    if name not in _BUILDERS:
        raise KeyError(f"unknown model {name!r}. Registered: {model_names()}")
    if group_sizes is None:
        group_sizes = default_group_sizes()
    return _BUILDERS[name](group_sizes, backend)


@register("A0")
def _build_a0(group_sizes, backend):
    arch = load_constants()["architecture"]
    a0 = arch["A0"]
    # The values below are PLAN 4.3. If the constants file says something else, stop. Do not adapt.
    expected = {"stacks": 1, "blocks": 4, "ssm": "mamba1", "d_model": 64, "swa": False, "phase_delta": False}
    for k, v in expected.items():
        if a0[k] != v:
            raise ValueError(f"plan_constants.yaml A0.{k} is {a0[k]!r}. PLAN 4.3 says {v!r}. Stop.")
    return A0(
        group_sizes, d_model=a0["d_model"], n_blocks=a0["blocks"], d_state=arch["D_STATE"], d_conv=arch["D_CONV"],
        expand=arch["EXPAND"], backend=backend,
    )


@register("InceptionTime")
def _build_inception(group_sizes, backend):
    """P3.9. tsai InceptionTime with its default values, binary head only. `backend` has no meaning here."""
    from models.inception_baseline import InceptionTimeBaseline

    return InceptionTimeBaseline(group_sizes)


# Model modules of later phases. PLAN P4A.4: P4 registers its model here, but this file is locked at lock-P3.
# So the registry loads these modules by name, if they exist. A module registers itself with
# `from models.registry import register`. A missing module is skipped. An error inside a module is raised.
_AUTOLOAD = ("models.fleetstate",)


def _autoload():
    for name in _AUTOLOAD:
        try:
            importlib.import_module(name)
        except ModuleNotFoundError as e:
            if e.name != name:
                raise


_autoload()
