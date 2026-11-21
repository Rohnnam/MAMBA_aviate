"""The service constants of configs/plan_constants.yaml (section `service`, PLAN 4.7). Every key must equal the PLAN value, as in audit/p8_constants.py."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PLAN_SERVICE = {"CONFORMAL_ALPHA": 0.1, "EMBED_FIFO": 50, "WS_SCORE_INTERVAL_S": 10}


def service_constants(path=None) -> dict:
    """{CONFORMAL_ALPHA, EMBED_FIFO, WS_SCORE_INTERVAL_S} from the YAML; stops (ValueError) if a key is missing or differs from the PLAN."""
    p = Path(path or ROOT / "configs" / "plan_constants.yaml")
    sec = yaml.safe_load(p.read_text(encoding="utf-8")).get("service")
    if not isinstance(sec, dict):
        raise ValueError(f"{p}: section service is missing")
    out = {}
    for k, want in PLAN_SERVICE.items():
        if k not in sec:
            raise ValueError(f"{p}: service.{k} is missing")
        if sec[k] != want:
            raise ValueError(f"{p}: service.{k} is {sec[k]!r}, the PLAN says {want!r}")
        out[k] = sec[k]
    return out
