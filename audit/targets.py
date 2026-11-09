"""P6.7. Targets of the probe bench. PLAN P6.7, D11, DEC-50 (b) and AMD-8.

One row per cycle of the model file (648 cycles: 301 TRAIN, 145 VAL, 202 EVAL), in the order of the model file.

    theta_j        mean of the theta rows of the cycle, from the analysis file (theta_cycle_mean), for the varying components
    theta_tilde_j  theta_j minus the fit of the residualizer (audit/residualize.py), fitted on the dev cycles only
    c              the cycle number of the unit
    W summaries    the 6 W_SUMMARIES of the cycle, from the raw rows (scripts/build_p6_wsummaries.py)
    Fc             not a target here: the dev units have one flight class, a classifier cannot be fit (AMD-8, PB1 "n/a")

AMD-8 (option A): the dev units have one Fc level, so the residualizer has no Fc column and stops for an EVAL cycle with another
level. The theta_tilde of an EVAL cycle is the residual of the dev fit after its Fc label is set to the one dev level.
`eval_fc_option_a` asserts that the fit has exactly one level. audit/residualize.py is not changed.

Check before anything is built on the targets (STOP, not a gate): the residualizer refitted on the dev cycles reproduces the
ratios Var(theta_tilde) / Var(theta) of the data card to 4 significant digits (0.07591, 0.7905, 0.7989).

Only the probe bench reads the analysis file (P2.9); the reader is imported inside `load_inputs`. NumPy and PyYAML only.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from audit.probes import constants
from audit.residualize import SPLINE_KNOTS, W_SUMMARIES, Residualizer, variance_ratio

ROOT = Path(__file__).resolve().parents[1]

EXPECTED_VARYING = ("HPT_eff_mod", "LPT_eff_mod", "LPT_flow_mod")
# Var(theta_tilde) / Var(theta) of the data card (docs/table_p1b.json, P1.15), as printed with 4 significant digits.
REFERENCE_RATIOS = {"HPT_eff_mod": "0.07591", "LPT_eff_mod": "0.7905", "LPT_flow_mod": "0.7989"}
WSUM_NAME = "{subset}_p6_wsummaries.npz"
WSUM_KEYS = ("unit", "cycle", "fc", "n_raw", "wsum", "names", "source_sha256", "source_file")
N_DESIGN_COLUMNS = 11  # intercept, 4 spline columns, 0 Fc columns, 6 W columns


class InputMismatch(RuntimeError):
    """The files that the targets are built from do not agree with each other or with the data card. P6 stops."""


# ---------------------------------------------------------------------------------------------- files


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_manifest(path) -> dict:
    """{file name: SHA-256} from a file with lines '<sha256>  <path>'."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            out[Path(name.strip().lstrip("*")).name] = digest
    return out


def load_inputs(cache_dir=None, splits_path=None, wsum_path=None, manifest=None) -> dict:
    """Read the model file (unit, cycle, Fc, split), the analysis file (theta), and the W-summary file. Check that they agree."""
    import data.ncmapss as nc  # the model-side reader, used here only for the paths and the splits file

    splits = nc.load_splits(splits_path)
    model_name, _ = nc.file_names(splits["subset"])
    cdir = Path(cache_dir or nc.CACHE_DIR)
    with np.load(cdir / model_name, allow_pickle=False) as z:
        model = {k: z[k] for k in ("unit", "cycle", "fc", "split", "n_raw")}
    from data.ncmapss_analysis import load_analysis  # the probe bench is the only reader of this file (P2.9)

    an = load_analysis(cache_dir=cdir, splits_path=splits_path)
    for k in ("unit", "cycle", "split"):
        if not np.array_equal(model[k], an[k]):
            raise InputMismatch(f"the analysis file and the model file differ in '{k}'")
    wpath = Path(wsum_path or cdir / WSUM_NAME.format(subset=str(splits["subset"]).lower()))
    if not wpath.is_file():
        raise InputMismatch(f"{wpath} is missing. Run scripts/build_p6_wsummaries.py.")
    if manifest is not None:
        want = read_manifest(manifest).get(wpath.name)
        if want is None:
            raise InputMismatch(f"{wpath.name} is not in {manifest}")
        if sha256_file(wpath) != want:
            raise InputMismatch(f"{wpath} differs from {manifest}")
    with np.load(wpath, allow_pickle=False) as z:
        missing = [k for k in WSUM_KEYS if k not in z.files]
        if missing:
            raise InputMismatch(f"{wpath}: missing arrays {missing}")
        ws = {k: z[k] for k in WSUM_KEYS}
    for k in ("unit", "cycle", "fc", "n_raw"):
        if not np.array_equal(ws[k], model[k]):
            raise InputMismatch(f"the W-summary file and the model file differ in '{k}'")
    if [str(s) for s in ws["names"]] != list(W_SUMMARIES):
        raise InputMismatch(f"the W-summary file has the summaries {[str(s) for s in ws['names']]}, W_SUMMARIES is {W_SUMMARIES}")

    split = model["split"]
    dev = np.isin(split, [nc.SPLIT_CODE["train"], nc.SPLIT_CODE["val"]])
    dev_units = sorted({int(u) for u in model["unit"][dev]})
    eval_units = sorted({int(u) for u in model["unit"][~dev]})
    if dev_units != sorted(int(u) for u in splits["dev_units"]) or eval_units != sorted(int(u) for u in splits["eval_units"]):
        raise InputMismatch(f"the units of the model file (dev {dev_units}, EVAL {eval_units}) differ from the splits file")
    return {
        "unit": model["unit"], "cycle": model["cycle"], "fc": model["fc"], "split": split, "dev": dev,
        "dev_units": dev_units, "eval_units": eval_units,
        "theta_cycle_mean": an["theta_cycle_mean"], "theta_names": [str(s) for s in an["theta_names"]],
        "wsum": ws["wsum"], "w_names": [str(s) for s in ws["names"]],
        "wsum_sha256": sha256_file(wpath), "wsum_file": wpath.name, "wsum_source_sha256": str(ws["source_sha256"]),
    }  # fmt: skip


# ---------------------------------------------------------------------------------------------- targets


def eval_fc_option_a(rz, fc):
    """AMD-8, option A: the Fc label of every row is set to the one Fc level of the dev fit. Asserts that the fit has exactly one level."""
    levels = np.asarray(rz.fc_levels_)
    if levels.size != 1:
        raise AssertionError(f"option A needs exactly one Fc level in the dev fit. The fit has {levels.tolist()}")
    fc = np.asarray(fc)
    return np.full(fc.shape, levels[0], dtype=fc.dtype)


def check_reference_ratios(ratios: dict, reference=None):
    """STOP unless every ratio prints, with 4 significant digits, as the value of the data card."""
    reference = REFERENCE_RATIOS if reference is None else reference
    bad = []
    for name, want in reference.items():
        got = format(float(ratios[name]), ".4g") if name in ratios else None
        if got != want:
            bad.append(f"{name}: {got} here, {want} in the data card")
    if bad:
        raise InputMismatch("the residualizer does not reproduce the ratios of the data card: " + "; ".join(bad))


@dataclass
class P6Data:
    unit: np.ndarray
    cycle: np.ndarray
    fc: np.ndarray
    dev: np.ndarray
    dev_units: list
    eval_units: list
    theta_names: list
    theta: np.ndarray  # (n, 3)
    theta_tilde: np.ndarray  # (n, 3)
    c: np.ndarray  # (n,)
    wsum: np.ndarray  # (n, 6)
    w_names: list
    ratios: dict = field(default_factory=dict)
    n_fit: int = 0
    n_design_columns: int = 0

    @property
    def n(self):
        return int(self.unit.shape[0])

    def columns(self):
        """(names, matrix (n, 13)): theta (3), theta_tilde (3), c, the 6 W summaries."""
        names = [f"theta:{s}" for s in self.theta_names] + [f"theta_tilde:{s}" for s in self.theta_names] + ["c"] + [f"W:{s}" for s in self.w_names]
        mat = np.column_stack([self.theta, self.theta_tilde, self.c, self.wsum]).astype(np.float64)
        return names, mat


# Column groups of `P6Data.columns()`.
THETA_COLS = [0, 1, 2]
TILDE_COLS = [3, 4, 5]
C_COL = 6
W_COLS = [7, 8, 9, 10, 11, 12]


def build_targets(inp: dict, reference=None, expected_varying=None) -> P6Data:
    """theta, theta_tilde (dev fit, option A for EVAL), c, and the W summaries. Raises InputMismatch on any disagreement with the data card.

    `reference` and `expected_varying` are for the unit tests (made-up numbers). The real run uses the defaults: REFERENCE_RATIOS and EXPECTED_VARYING.
    """
    expected_varying = EXPECTED_VARYING if expected_varying is None else tuple(expected_varying)
    dev, unit, fc = inp["dev"], inp["unit"], inp["fc"]
    tcm, names = np.asarray(inp["theta_cycle_mean"], dtype=np.float64), list(inp["theta_names"])
    var = tcm[dev].var(axis=0)  # population variance over the dev cycles
    varying = [names[j] for j in np.flatnonzero(var > constants()["THETA_VAR_MIN"])]
    if varying != list(expected_varying):
        raise InputMismatch(f"the varying theta components over the dev cycles are {varying}, expected {list(expected_varying)}")
    theta = tcm[:, [names.index(s) for s in varying]]
    c = np.asarray(inp["cycle"], dtype=np.float64)
    wsum = np.asarray(inp["wsum"], dtype=np.float64)

    rz = Residualizer(SPLINE_KNOTS)
    rz.fit(theta[dev], c[dev], fc[dev], wsum[dev], unit[dev], inp["dev_units"])  # G6.4: dev units only, the class raises on any other unit
    if rz.n_fit_ != int(dev.sum()) or rz.n_columns_ != N_DESIGN_COLUMNS:
        raise InputMismatch(f"the residualizer has {rz.n_fit_} fit rows and {rz.n_columns_} columns, expected {int(dev.sum())} and {N_DESIGN_COLUMNS}")
    fc_used = np.where(dev, fc, eval_fc_option_a(rz, fc))
    tilde = rz.residual(theta, c, fc_used, wsum)
    ratios = {s: float(r) for s, r in zip(varying, variance_ratio(theta[dev], tilde[dev]))}
    check_reference_ratios(ratios, reference)
    return P6Data(
        unit=unit, cycle=inp["cycle"], fc=fc, dev=dev, dev_units=list(inp["dev_units"]), eval_units=list(inp["eval_units"]),
        theta_names=varying, theta=theta, theta_tilde=tilde, c=c, wsum=wsum, w_names=list(inp["w_names"]),
        ratios=ratios, n_fit=int(rz.n_fit_), n_design_columns=int(rz.n_columns_),
    )  # fmt: skip


# ---------------------------------------------------------------------------------------------- RECORD: W-summary ranges


def w_range_record(data: P6Data) -> dict:
    """Dev range of each W summary against each EVAL unit, and the share of EVAL cycles outside the dev range (AMD-8)."""
    w, dev, unit = data.wsum, data.dev, data.unit
    lo, hi = w[dev].min(axis=0), w[dev].max(axis=0)
    outside = (w < lo) | (w > hi)
    rows = []
    for j, name in enumerate(data.w_names):
        per_unit = {}
        for u in data.eval_units:
            v = w[unit == u, j]
            per_unit[u] = {"min": float(v.min()), "max": float(v.max()), "outside": float(outside[unit == u, j].mean())}
        rows.append({"name": name, "dev_min": float(lo[j]), "dev_max": float(hi[j]), "units": per_unit,
                     "outside_all_eval": float(outside[~dev, j].mean())})  # fmt: skip
    any_out = outside.any(axis=1)
    return {
        "rows": rows,
        "any_outside_by_unit": {u: float(any_out[unit == u].mean()) for u in data.eval_units},
        "any_outside_all_eval": float(any_out[~dev].mean()),
        "n_eval_cycles": int((~dev).sum()),
        "n_cycles_by_unit": {u: int((unit == u).sum()) for u in data.eval_units},
    }


def w_range_markdown(rec: dict, eval_units) -> list:
    head = "| W summary | dev min | dev max | " + " | ".join(f"unit {u} min to max (% outside dev range)" for u in eval_units) + " | all EVAL (% outside) |"
    lines = [head, "|" + "---|" * (4 + len(eval_units))]
    for r in rec["rows"]:
        cells = [f"{r['units'][u]['min']:.4g} to {r['units'][u]['max']:.4g} ({100 * r['units'][u]['outside']:.0f} %)" for u in eval_units]
        lines.append(f"| {r['name']} | {r['dev_min']:.4g} | {r['dev_max']:.4g} | " + " | ".join(cells) + f" | {100 * r['outside_all_eval']:.0f} % |")
    shares = ", ".join(f"unit {u} {100 * rec['any_outside_by_unit'][u]:.0f} % of {rec['n_cycles_by_unit'][u]}" for u in eval_units)
    lines += ["", f"Cycles with at least one W summary outside the dev range: {shares}; all EVAL cycles {100 * rec['any_outside_all_eval']:.0f} % of {rec['n_eval_cycles']}."]
    return lines
