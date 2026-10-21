"""P4E. Stream mode and state (PLAN P4E.1 to P4E.5, decisions D1, D20, D3). The service side of FleetState.

A StateBundle is everything the model needs to continue a flight after any step:
    state        the model state of FleetState.init_state: per Mamba block the conv state and the SSM state, per SWA layer the ring buffer
                 (keys, values, pointer, number of filled slots), the running sum and the count for R (D3)
    phase        the state of data.phases.PhaseMachine (PLAN P4E.1: the phase segmenter state). Plain Python values.
    step_count   the number of steps seen
    meta         format version, hash of the model (config without the backend, and all weights), hash of the phase thresholds
The bundle is for one flight of one aircraft: batch size 1. A new bundle is zero (D1, D20): the state resets at the start of each flight.

    sm = StreamingModel(model)                 model: FleetState, in eval mode, after training (the model hash is taken here)
    bundle = sm.new_bundle()                   zero state. The same call resets a bundle at the start of a flight (P4E.5)
    out, bundle = sm.step(row, bundle)         P4E.2. A new bundle is returned. The input bundle is not changed.
    r = sm.finalize(bundle)                    P4E.3. R (1, d_model): the running mean of the health-stack output
    data = sm.serialize(bundle)                P4E.4. bytes (torch.save to a byte buffer)
    bundle = sm.deserialize(data)              checks the format, the model hash, the phase hash and every shape

row (one time step)
    x_<group> (1, C), m_<group> (1, C)   the model input of the step: causal forward fill, z-score, mask (data.ngafid.prepare_input). The caller makes it.
    raw_phase  (3,) or (1, 3)            raw AltMSL, IAS, VSpd of the step, NaN where missing. Needed only when the model has phase_delta.
                                         The phase id comes from PhaseMachine.step. It is the same function that made the training phases (check G2.6).
out: the output dict of FleetState.step (h, R, binary_logit, issue_logits) and `phase` (int, or None without phase_delta).

The size of a serialized bundle does not depend on the number of steps: every tensor has a fixed shape, the phase window is padded to FIELD_WINDOW_S,
and the counters are int64 tensors (G4E.3). Not in the bundle (PLAN P4E.1 does not list it): the carried values of the forward fill. The caller holds them.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
from dataclasses import asdict, dataclass

import torch

from data.phases import N_PHASES, PhaseMachine, load_phase_config

FORMAT = 1
_N_INTS = 3 + 2 * N_PHASES  # t, active, landed, run (N_PHASES), run_air (N_PHASES)
_N_FLOATS = 5  # last (3), v, field_elev


@dataclass(frozen=True)
class StateBundle:
    state: dict
    phase: dict
    step_count: int
    meta: dict


# ---------------------------------------------------------------------------------------------- helpers
def _map(fn, obj):
    if isinstance(obj, torch.Tensor):
        return fn(obj)
    if isinstance(obj, dict):
        return {k: _map(fn, v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_map(fn, v) for v in obj]
    return obj


def _leaves(obj, prefix=""):
    if isinstance(obj, torch.Tensor):
        yield prefix, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _leaves(v, f"{prefix}/{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _leaves(v, f"{prefix}/{i}")


def _host(t):
    """A compact CPU copy: a view (the conv state is a slice) must not drag its whole storage into the file."""
    return t.detach().to("cpu").contiguous().clone()


def model_hash(model):
    """sha256 of the model config (without the backend: a bundle moves between the fused and the reference mixer) and of every weight."""
    cfg = {k: v for k, v in model.config.items() if k != "backend"}
    h = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode())
    for name, p in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(str(tuple(p.shape)).encode())
        h.update(p.detach().to("cpu").contiguous().numpy().tobytes())
    return h.hexdigest()


def phase_hash(cfg):
    return hashlib.sha256(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest()


def phase_to_tensors(sd, window_size):
    """The PhaseMachine state as fixed-size tensors. NaN stays NaN. The window is padded to FIELD_WINDOW_S."""
    if len(sd["window"]) > window_size:
        raise ValueError(f"the phase window has {len(sd['window'])} values, more than FIELD_WINDOW_S {window_size}")
    ints = [sd["t"], sd["active"], int(sd["landed"]), *sd["run"], *sd["run_air"]]
    floats = [*sd["last"], sd["v"], sd["field_elev"]]
    window = list(sd["window"]) + [float("nan")] * (window_size - len(sd["window"]))
    return {"ints": torch.tensor(ints, dtype=torch.int64), "floats": torch.tensor(floats, dtype=torch.float64),
            "window": torch.tensor(window, dtype=torch.float64), "n_window": torch.tensor(len(sd["window"]), dtype=torch.int64)}


def tensors_to_phase(d):
    ints, floats = d["ints"].tolist(), d["floats"].tolist()
    n = int(d["n_window"])
    return {"t": int(ints[0]), "active": int(ints[1]), "landed": bool(ints[2]), "run": [int(x) for x in ints[3:3 + N_PHASES]],
            "run_air": [int(x) for x in ints[3 + N_PHASES:3 + 2 * N_PHASES]], "last": floats[:3], "v": floats[3], "field_elev": floats[4],
            "window": d["window"].tolist()[:n]}


# ---------------------------------------------------------------------------------------------- the streaming model
class StreamingModel:
    def __init__(self, model, phase_config=None):
        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.phase_config = phase_config or load_phase_config()
        self.model_hash = model_hash(model)
        self.phase_hash = phase_hash(self.phase_config)
        self._pm = PhaseMachine(self.phase_config)

    # -- P4E.5 and the zero bundle (D1, D20)
    def new_bundle(self):
        return StateBundle(
            state=self.model.init_state(1, self.device),
            phase=PhaseMachine(self.phase_config).state_dict(),
            step_count=0,
            meta={"format": FORMAT, "model_hash": self.model_hash, "phase_hash": self.phase_hash},
        )

    reset = new_bundle

    def _check(self, bundle):
        if bundle.meta.get("model_hash") != self.model_hash or bundle.meta.get("phase_hash") != self.phase_hash:
            raise ValueError("the bundle belongs to another model or other phase thresholds")

    # -- P4E.2
    def step(self, row, bundle, valid=None):
        self._check(bundle)
        m = self.model
        mrow = {k: v for k, v in row.items() if k.startswith(("x_", "m_"))}
        pid, phase = None, bundle.phase
        if m.phase_delta:
            if "raw_phase" not in row:
                raise KeyError("the model has phase_delta: the row needs raw_phase (AltMSL, IAS, VSpd)")
            raw = torch.as_tensor(row["raw_phase"]).reshape(-1).double().tolist()
            if len(raw) != 3:
                raise ValueError(f"raw_phase must hold 3 values (AltMSL, IAS, VSpd), not {len(raw)}")
            self._pm.load_state_dict(bundle.phase)
            pid = int(self._pm.step(*raw))
            phase = self._pm.state_dict()
            mrow["phase"] = torch.full((1,), pid, dtype=torch.long, device=self.device)
        with torch.no_grad():
            out, state = m.step(mrow, bundle.state, valid)
        out = dict(out, phase=pid)
        return out, StateBundle(state=state, phase=phase, step_count=bundle.step_count + 1, meta=bundle.meta)

    # -- P4E.3
    def finalize(self, bundle):
        self._check(bundle)
        return bundle.state["sum"] / bundle.state["count"].clamp(min=1.0).unsqueeze(-1)

    # -- P4E.4
    def _payload(self, bundle):
        return {
            "format": bundle.meta["format"], "model_hash": bundle.meta["model_hash"], "phase_hash": bundle.meta["phase_hash"],
            "step_count": torch.tensor(bundle.step_count, dtype=torch.int64),
            "state": _map(_host, bundle.state),
            "phase": phase_to_tensors(bundle.phase, self.phase_config.field_window_s),
        }

    def serialize(self, bundle):
        self._check(bundle)
        buf = io.BytesIO()
        torch.save(self._payload(bundle), buf)
        return buf.getvalue()

    def deserialize(self, data):
        loaded = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        want = self._payload(self.new_bundle())
        if not isinstance(loaded, dict) or set(loaded) != set(want):
            raise ValueError("the bytes are not a StateBundle of this format")
        if loaded["format"] != FORMAT:
            raise ValueError(f"StateBundle format {loaded['format']!r}, expected {FORMAT}")
        if loaded["model_hash"] != self.model_hash or loaded["phase_hash"] != self.phase_hash:
            raise ValueError("the bundle belongs to another model or other phase thresholds")
        a, b = dict(_leaves(loaded)), dict(_leaves(want))
        if set(a) != set(b):
            raise ValueError("the StateBundle has other tensors than this model")
        for k in b:
            if a[k].shape != b[k].shape or a[k].dtype != b[k].dtype:
                raise ValueError(f"StateBundle tensor {k}: shape {tuple(a[k].shape)} {a[k].dtype}, expected {tuple(b[k].shape)} {b[k].dtype}")
        state = _map(lambda t: t.to(self.device), loaded["state"])
        return StateBundle(state=state, phase=tensors_to_phase(loaded["phase"]), step_count=int(loaded["step_count"]),
                           meta={"format": loaded["format"], "model_hash": loaded["model_hash"], "phase_hash": loaded["phase_hash"]})

    # -- sizes (R4E.1)
    @staticmethod
    def tensor_bytes(bundle, phase_window_size=None):
        """The bytes of the tensors of a bundle, without the file format. The phase part is counted as it is stored."""
        n = sum(t.numel() * t.element_size() for _, t in _leaves(bundle.state))
        n += 8  # step_count
        n += _N_INTS * 8 + _N_FLOATS * 8 + 8
        n += (phase_window_size if phase_window_size is not None else 0) * 8
        return n


def same_bundle(a, b):
    """Exact equality of two bundles: every tensor bit for bit, the phase state and the counters."""
    if a.step_count != b.step_count or a.meta != b.meta:
        return False
    la, lb = dict(_leaves(a.state)), dict(_leaves(b.state))
    if set(la) != set(lb) or not all(torch.equal(la[k].cpu(), lb[k].cpu()) for k in la):
        return False
    pa, pb = copy.deepcopy(a.phase), copy.deepcopy(b.phase)
    return json.dumps(pa, sort_keys=True) == json.dumps(pb, sort_keys=True)  # NaN is written as NaN on both sides
