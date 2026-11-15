"""P8. The constants of the NGAFID audit (PLAN 4.6, section ngafid_audit of configs/plan_constants.yaml).

The PLAN values are written here once more. `constants()` reads the YAML and raises ValueError if a value differs from the PLAN,
so a changed constants file cannot change the audit without being seen. NumPy-free, torch-free.
"""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

PLAN_CONSTANTS = {
    "OVERLAP_K": 3,
    "N_PERM_AUDIT": 200,
    "OP_SUMMARIES": ["alt_mean", "ias_mean", "oat_mean", "duration", "vspd_std"],
    "DTW_POINTS": 256,
    "MATCH_KEEP_QUANTILE": 0.5,
    "IG_STEPS": 32,
    "IG_STEPS_FALLBACK": 64,
    "IG_COMPLETENESS_TOL": 0.05,
    "MIN_CLASS_FLIGHTS": 50,
    "ATTR_BAND": 0.05,
    "REMOVAL_DROP_MIN": 0.05,
    "Z_GRID": [1.64, 1.96, 2.58],
    "REFF_GRID": [5, 10, 20],
    "LOUD_GRID": [1.0, 1.3, 1.6],
    "DELTA_GRID": [0.02, 0.05, 0.10],
    "TAU_GRID": [0.4, 0.5, 0.6, 0.7],
    "DEFAULT_THRESHOLDS": {"Z_STAR": 1.96, "REFF_STAR": 10, "LOUD_STAR": 1.3, "DELTA_STAR": 0.05, "TAU_STAR": 0.5},
    "F5_OAT_SIGMAS": [0.5, 1.0, 2.0],
    "F7_CHANNELS": ["E1 CHT1", "E1 OilT", "volt1"],
    "F7_SIGMA": 1.0,
}

# DEC-60: the quadrature rule of the integrated gradients in P8 and its node count. The node count is the PLAN's IG_STEPS_FALLBACK, so no PLAN constant changes.
IG_RULE = "gauss_legendre"


def ig_settings(path=None):
    """(rule, nodes) of the integrated gradients in P8: ("gauss_legendre", IG_STEPS_FALLBACK)."""
    return IG_RULE, int(constants(path)["IG_STEPS_FALLBACK"])


# The threshold names, in the order of the grid product of P8.12 (Z, REFF, LOUD, DELTA, TAU).
THRESHOLD_KEYS = ["Z_STAR", "REFF_STAR", "LOUD_STAR", "DELTA_STAR", "TAU_STAR"]
GRID_KEYS = ["Z_GRID", "REFF_GRID", "LOUD_GRID", "DELTA_GRID", "TAU_GRID"]


def constants(path=None) -> dict:
    """The audit constants as a dict. Every key of the YAML section must equal the PLAN value."""
    p = Path(path or ROOT / "configs" / "plan_constants.yaml")
    sec = yaml.safe_load(p.read_text(encoding="utf-8")).get("ngafid_audit")
    if not isinstance(sec, dict):
        raise ValueError(f"{p}: section ngafid_audit is missing")
    out = {}
    for k, want in PLAN_CONSTANTS.items():
        if k not in sec:
            raise ValueError(f"{p}: ngafid_audit.{k} is missing")
        got = sec[k]
        if got != want:
            raise ValueError(f"{p}: ngafid_audit.{k} is {got!r}, the PLAN says {want!r}")
        out[k] = got
    return out


def load_thresholds(path=None) -> dict:
    """The five thresholds of configs/audit_thresholds.yaml as a dict (Z_STAR, REFF_STAR, LOUD_STAR, DELTA_STAR, TAU_STAR) plus the record fields."""
    p = Path(path or ROOT / "configs" / "audit_thresholds.yaml")
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(d, dict) or d.get("schema") != "audit_thresholds/1":
        raise ValueError(f"{p}: not an audit_thresholds/1 file")
    for k in THRESHOLD_KEYS:
        if not isinstance(d.get(k), (int, float)) or isinstance(d.get(k), bool):
            raise ValueError(f"{p}: {k} is missing or not a number")
    return d
