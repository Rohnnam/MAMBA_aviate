"""P5. Model names for the P5 grid and the ablation (PLAN P5.1 to P5.6). The registry (locked at lock-P3 and lock-P4) cannot take a size or a window as an argument,
and train/train_ngafid.py (locked) builds a model by name. So every combination of the grids has a name (DEC-37). Import this module to register them.

Name grammar:
    A1x_d<D>_<m1|m2>           A1: two-stack only
    A1px_d<D>_<m1|m2>          A1p: A1 + phase-delta in every block of both stacks, no SWA (DEC-45: the model that tests phase-delta without SWA)
    A2x_d<D>_w<W>_<m1|m2>      A2: A1 + sliding-window attention after health blocks SWA_POSITION, window W, SWA_HEADS heads
    A3x_d<D>_w<W>_<m1|m2>      A3: A2 + phase-delta in every block of both stacks. This is F-full of PLAN P5.1.
    D in D_MODEL_GRID, W in SWA_W_GRID, m1 = mamba1 (state 16), m2 = mamba2 (state MAMBA2_D_STATE, headdim MAMBA2_HEADDIM, DEC-35).
Every other value comes from configs/plan_constants.yaml. With D = 64, W = 128 and m1, the names A1x, A2x and A3x build the same models as A1, A2 and A3 (a test checks it).
The learning rate is not part of the name: it is the --lr argument of train.train_p5.

    python -m train.train_p5 --model A3x_d64_w128_m1 --kind dev --fold 0 --batch-size 16 --lr 3.0e-4 --run-id <id>
"""
from __future__ import annotations

from models.fleetstate import MAMBA2_D_STATE, MAMBA2_HEADDIM, FleetState
from models.registry import load_constants, register

SSM_CODE = {"m1": "mamba1", "m2": "mamba2"}
BASES = ("A1x", "A1px", "A2x", "A3x")
NO_WINDOW = ("A1x", "A1px")  # the bases whose name has no window


def grid_name(base, d_model, window=None, ssm="m1"):
    if base not in BASES or ssm not in SSM_CODE:
        raise ValueError(f"unknown base {base!r} or ssm {ssm!r}")
    if base in NO_WINDOW:
        return f"{base}_d{int(d_model)}_{ssm}"
    return f"{base}_d{int(d_model)}_w{int(window)}_{ssm}"


def parse_name(name):
    """(base, d_model, window or None, ssm code). Raises ValueError for a name that is not of the grammar."""
    parts = name.split("_")
    try:
        base, d, ssm = parts[0], int(parts[1][1:]), parts[-1]
        if parts[1][0] != "d" or base not in BASES or ssm not in SSM_CODE:
            raise ValueError
        if base in NO_WINDOW:
            if len(parts) != 3:
                raise ValueError
            return base, d, None, ssm
        if len(parts) != 4 or parts[2][0] != "w":
            raise ValueError
        return base, d, int(parts[2][1:]), ssm
    except (IndexError, ValueError):
        raise ValueError(f"{name!r} is not a grid model name (A1x_d<D>_<m1|m2>, A1px_d<D>_<m1|m2>, A2x_d<D>_w<W>_<m1|m2>, A3x_d<D>_w<W>_<m1|m2>)") from None


def make_builder(base, d_model, window, ssm):
    def build(group_sizes, backend):
        arch = load_constants()["architecture"]
        m2 = ssm == "m2"
        kw = dict(
            d_model=d_model, l_c=arch["L_C"], l_h=arch["L_H"], d_state=MAMBA2_D_STATE if m2 else arch["D_STATE"], d_conv=arch["D_CONV"],
            expand=arch["EXPAND"], backend=backend, name=grid_name(base, d_model, window, ssm), ssm=SSM_CODE[ssm],
        )
        if m2:
            kw["headdim"] = MAMBA2_HEADDIM
        if base in ("A2x", "A3x"):
            kw.update(swa_after=arch["SWA_POSITION"], swa_window=window, swa_heads=arch["SWA_HEADS"])
        if base == "A3x":
            kw["phase_delta"] = True
        if base == "A1px":
            kw["phase_delta"] = True  # no swa_after: no SWA
        return FleetState(group_sizes, **kw)

    return build


def grid_names():
    arch = load_constants()["architecture"]
    names = []
    for ssm in SSM_CODE:
        for d in arch["D_MODEL_GRID"]:
            names.append(grid_name("A1x", d, None, ssm))
            names.append(grid_name("A1px", d, None, ssm))
            for w in arch["SWA_W_GRID"]:
                names += [grid_name("A2x", d, w, ssm), grid_name("A3x", d, w, ssm)]
    return names


def register_all():
    from models import registry

    for name in grid_names():
        if name in registry._BUILDERS:
            continue
        base, d, w, ssm = parse_name(name)
        register(name)(make_builder(base, d, w, ssm))


register_all()
