"""P2.12, P2.13. Make the phase review plots.

    python scripts/make_phase_plots.py --round 1

20 DEV flights are selected with seed 0: numpy.random.default_rng(0).choice(sorted DEV ids, 20, replace=False).
The selection depends on nothing else, so round 2 shows the same 20 flights (it is checked against round 1, and the script stops if they differ).

Each plot has three panels that share the time axis: AltMSL (with the field elevation and the height lines of Table P2-A),
IAS (with the taxi speed), and VSpd (with the +/- level limit). The coloured bands behind the traces are the phases that
data/phases.py gives. The bands come from the same code path as the training batches (NgafidDataset): what you review is what the model gets.

Output, in docs/phase_validation/round<r>/
    plot_01_<master_index>.png ... plot_20_<master_index>.png
    review.md        a table for the user (P2.14): PASS or FAIL for each plot. An existing review.md is never replaced.
    meta.json        the selection, the thresholds, the checksum of configs/phases.yaml, and the phase runs of each flight

The script reads DEV flights from the cache only. It never opens a HOLDOUT flight.
It stops if the round folder already holds plots (--force writes them again over the same names; nothing is deleted) or if review.md already holds a PASS or FAIL.

    python scripts/make_phase_plots.py --round 1 --count [--write]
counts the PASS and FAIL of review.md and says whether G2.5 holds. --write also saves result.json (with the checksum of review.md).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data import datasets as ds  # noqa: E402
from data import ngafid as ng  # noqa: E402
from data import phases as ph  # noqa: E402
from data import stats as st  # noqa: E402

OUT_BASE = ROOT / "docs" / "phase_validation"
CONSTANTS_YAML = ROOT / "configs" / "plan_constants.yaml"
SEED = 0
# Okabe-Ito colours. The phase name is also written on every band that is wide enough, so colour is not the only cue.
PHASE_COLOURS = {
    "TAXI": "#999999",
    "TAKEOFF": "#E69F00",
    "CLIMB": "#56B4E9",
    "CRUISE": "#009E73",
    "DESCENT": "#D55E00",
    "APPROACH_LANDING": "#CC79A7",
}


PHASE_CODES = {"TAXI": "TAXI", "TAKEOFF": "TKOF", "CLIMB": "CLIMB", "CRUISE": "CRUISE", "DESCENT": "DESC", "APPROACH_LANDING": "APPR"}


class Stop(Exception):
    pass


def say(msg):
    print(msg, flush=True)


def load_review_constants(path=None):
    """PHASE_REVIEW_FLIGHTS, PHASE_REVIEW_PASS_MIN, PHASE_REVIEW_ROUNDS_MAX from configs/plan_constants.yaml."""
    import yaml

    d = yaml.safe_load(Path(path or CONSTANTS_YAML).read_text(encoding="utf-8"))["phase_segmenter"]
    return int(d["PHASE_REVIEW_FLIGHTS"]), int(d["PHASE_REVIEW_PASS_MIN"]), int(d["PHASE_REVIEW_ROUNDS_MAX"])


def select_flights(dev_ids, n, seed=SEED):
    ids = sorted(int(i) for i in dev_ids)
    if len(ids) < n:
        raise Stop(f"{len(ids)} DEV flights, {n} needed")
    rng = np.random.default_rng(seed)
    return [int(i) for i in rng.choice(np.array(ids), size=n, replace=False)]


def table_rows(path):
    """[(plot number, verdict cell)] of the table rows of review.md."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.strip().startswith("|") and len(cells) >= 4 and re.fullmatch(r"\d+", cells[0]):
            out.append((int(cells[0]), cells[3]))
    return out


def review_has_verdicts(path):
    """True if the user has written anything in the verdict column."""
    return Path(path).is_file() and any(v for _, v in table_rows(path))


def review_template(round_no, selection, files, cfg_info):
    th = cfg_info.get("thresholds") or {}  # the heights in the list below are those of the round (PLAN 4.4 values when none are given)
    h_take, h_cruise = (f"{th.get(k, d):g}" for k, d in (("H_TAKEOFF_MAX_FT", 300), ("H_CRUISE_MIN_FT", 1000)))
    L = [
        f"# Phase review, round {round_no}",
        "",
        "P2.14. This file is yours. Write PASS or FAIL in the last column for each plot. Nothing else is needed.",
        f"G2.5 passes with {cfg_info['pass_min']} PASS or more of {len(selection)}.",
        "",
        "How to look at a plot: the three traces are AltMSL, IAS, and VSpd. The coloured bands are the phases the code gives.",
        "Mark PASS if the bands fit what the traces show:",
        "- TAXI while the aircraft is slow and on the ground (IAS under the dashed line, height near 0).",
        f"- TAKEOFF from the start of the roll until about {h_take} ft above the field.",
        f"- CLIMB while it climbs above that. CRUISE while it is level and higher than {h_cruise} ft above the field.",
        f"- DESCENT while it descends above {h_cruise} ft above the field. APPROACH_LANDING while it descends below that.",
        "- The order is plausible, and no band flickers on and off.",
        "This list is how Claude reads Table P2-A. Your own judgement decides PASS or FAIL.",
        "",
        f"Thresholds of this round: `configs/phases.yaml` (round {cfg_info['round']}, sha256 {cfg_info['sha256'][:12]}). The values are in `meta.json`.",
        "",
        "| # | File | Master Index | PASS or FAIL | Note |",
        "|---|---|---|---|---|",
    ]
    for k, (mi, fn) in enumerate(zip(selection, files), 1):
        L.append(f"| {k:02d} | {fn} | {mi} | | |")
    L += [""]
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------- the review (P2.14, G2.5)
def read_verdicts(path, n_expected):
    """{plot number: 'PASS' or 'FAIL'} from the table of review.md. Stops if a row is missing, doubled, or not PASS or FAIL."""
    rows, bad = {}, []
    for k, cell in table_rows(path):
        v = cell.replace("*", "").strip().upper()
        if k in rows:
            raise Stop(f"{path}: plot {k:02d} is listed twice")
        if v not in ("PASS", "FAIL"):
            bad.append(f"{k:02d} ({cell!r})")
        rows[k] = v
    if sorted(rows) != list(range(1, n_expected + 1)):
        raise Stop(f"{path}: expected the rows 1 to {n_expected}, found {sorted(rows)}")
    if bad:
        raise Stop(f"{path}: these plots have no PASS or FAIL: {', '.join(bad)}")
    return rows


def count_review(*, round_no, out_base=None, constants_path=None, write=False, log=say):
    n_flights, pass_min, _ = load_review_constants(constants_path)
    out = Path(out_base or OUT_BASE) / f"round{round_no}"
    review = out / "review.md"
    if not review.is_file():
        raise Stop(f"{review} is missing")
    verdicts = read_verdicts(review, n_flights)
    n_pass = sum(v == "PASS" for v in verdicts.values())
    res = {
        "schema": "phase_review_result/1",
        "round": round_no,
        "n_pass": n_pass,
        "n_fail": n_flights - n_pass,
        "n_flights": n_flights,
        "pass_min": pass_min,
        "g2_5": "PASS" if n_pass >= pass_min else "FAIL",
        "verdicts": {f"{k:02d}": v for k, v in sorted(verdicts.items())},
        "review_md_sha256": st.sha256_file(review),
    }
    log(f"round {round_no}: {n_pass} PASS, {n_flights - n_pass} FAIL of {n_flights}. G2.5 needs {pass_min}: {res['g2_5']}.")
    if write:
        st.write_json_atomic(out / "result.json", res)
        log(f"{out / 'result.json'}: written")
    return res


# ---------------------------------------------------------------------------------------------- one plot
def flight_traces(store, mi, mean, std, phase_cfg):
    """(alt, ias, vspd, phase) of one flight. The traces are the raw values (inf is missing). The phases are the ones a batch holds."""
    d = ds.NgafidDataset(store, [mi], mean, std, phase_cfg)
    phase = d.item(mi)["phase"]
    fl = store.load(mi)
    cols = []
    for c in d.phase_cols:
        col = fl.x[:, c].astype(np.float64)
        col[fl.nan_mask[:, c]] = np.nan
        cols.append(col)
    return cols[0], cols[1], cols[2], phase


def plot_flight(path, k, mi, meta, alt, ias, vs, phase, cfg):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    t = np.arange(len(phase)) / 60.0
    fe = np.nan
    if np.isfinite(alt[: cfg.field_window_s]).any():
        fe = float(np.nanmedian(alt[: cfg.field_window_s]))  # the value the machine ends up with after FIELD_WINDOW_S seconds
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    runs = ph.phase_segments(phase)
    for ax in axes:
        for pid, s, e in runs:
            ax.axvspan(s / 60.0, e / 60.0, color=PHASE_COLOURS[ph.PHASES[pid]], alpha=0.28, lw=0)
    a0, a1, a2 = axes
    a0.plot(t, alt, color="#222222", lw=1.1)
    a0.set_ylabel("AltMSL (ft, assumed)")
    if np.isfinite(fe):
        for dh, ls in ((0, "-"), (cfg.h_taxi_max_ft, ":"), (cfg.h_takeoff_max_ft, "--"), (cfg.h_cruise_min_ft, "-.")):
            a0.axhline(fe + dh, color="#444444", lw=0.7, ls=ls)
    a1.plot(t, ias, color="#222222", lw=1.1)
    a1.axhline(cfg.ias_taxi_max_kt, color="#444444", lw=0.7, ls="--")
    a1.set_ylabel("IAS (kt, assumed)")
    a2.plot(t, vs, color="#222222", lw=1.1)
    for sgn in (1, -1):
        a2.axhline(sgn * cfg.vspd_level_fpm, color="#444444", lw=0.7, ls="--")
    a2.axhline(0, color="#444444", lw=0.5)
    a2.set_ylabel("VSpd (ft/min, assumed)")
    a2.set_xlabel(
        f"minutes since the first row (one row = one second).  Lines: field elevation (solid), +{cfg.h_taxi_max_ft:g} ft (dotted), "
        f"+{cfg.h_takeoff_max_ft:g} ft (dashed), +{cfg.h_cruise_min_ft:g} ft (dash-dot) above the field; IAS {cfg.ias_taxi_max_kt:g} kt; VSpd +/-{cfg.vspd_level_fpm:g}",
        fontsize=8,
    )
    for ax in axes:
        ax.set_xlim(0, max(len(phase), 1) / 60.0)
    # short phase codes on the bands that are wide enough (the legend has the full names)
    ymax = a0.get_ylim()[1]
    for pid, s, e in runs:
        if (e - s) >= max(30, 0.05 * len(phase)):
            a0.text((s + e) / 120.0, ymax, PHASE_CODES[ph.PHASES[pid]], fontsize=7, ha="center", va="top", color="#111111")
    n_nan = [int(np.isnan(v).sum()) for v in (alt, ias, vs)]
    fig.suptitle(
        f"{k:02d}   Master Index {mi}   {len(phase)} s   {'before' if meta.before_after else 'after'} maintenance, class {meta.target_class}   "
        f"missing rows: AltMSL {n_nan[0]}, IAS {n_nan[1]}, VSpd {n_nan[2]}",
        fontsize=10,
    )
    fig.legend(
        handles=[Patch(facecolor=PHASE_COLOURS[n], alpha=0.5, label=n) for n in ph.PHASES], loc="lower center", ncol=6, fontsize=8, frameon=False
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- the round
def run(
    *, round_no, out_base=None, cache_dir=None, header_path=None, splits_path=None, channels_path=None, config_path=None, manifest_path=None,
    constants_path=None, force=False, log=say,
):
    n_flights, pass_min, rounds_max = load_review_constants(constants_path)
    if not 1 <= round_no <= rounds_max:
        raise Stop(f"round must be 1 to {rounds_max} (PHASE_REVIEW_ROUNDS_MAX = {rounds_max})")
    out_base = Path(out_base or OUT_BASE)
    out = out_base / f"round{round_no}"
    config_path = Path(config_path or ph.DEFAULT_CONFIG)
    cfg = ph.load_phase_config(config_path)
    import yaml

    cfg_doc = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if int(cfg_doc.get("round", 1)) != round_no:
        raise Stop(f"{config_path} says round {cfg_doc.get('round')}, and this run is round {round_no}. Set `round` in the file first (FB2.1).")
    store = ng.NgafidStore(cache_dir, header_path, splits_path, channels_path)
    dev = sorted(store.dev)
    if set(dev) & store.holdout:
        raise Stop("a HOLDOUT flight is in the DEV list")
    selection = select_flights(dev, n_flights)

    if round_no == 2:
        prev = out_base / "round1" / "meta.json"
        if not prev.is_file():
            raise Stop(f"{prev} is missing. Round 2 follows round 1.")
        if json.loads(prev.read_text(encoding="utf-8"))["selection"] != selection:
            raise Stop("the 20 flights differ from round 1. Round 2 must show the same flights.")
    if review_has_verdicts(out / "review.md"):
        raise Stop(f"{out / 'review.md'} already holds PASS or FAIL results. Nothing is written.")
    old = sorted(out.glob("plot_*.png")) if out.exists() else []
    if old and not force:
        raise Stop(f"{out} already holds {len(old)} plots. Use --force to make them again.")
    out.mkdir(parents=True, exist_ok=True)
    if old:
        log(f"--force: the {len(old)} plot files of this round are written again (same names, replaced in place; nothing is deleted).")

    mean, std = np.zeros(store.n_channels), np.ones(store.n_channels)  # the inputs x are not used here
    files, meta_flights = [], []
    for k, mi in enumerate(selection, 1):
        alt, ias, vs, phase = flight_traces(store, mi, mean, std, cfg)
        fn = f"plot_{k:02d}_{mi}.png"
        plot_flight(out / fn, k, mi, store.meta(mi), alt, ias, vs, phase, cfg)
        files.append(fn)
        meta_flights.append(
            {
                "k": k,
                "master_index": mi,
                "file": fn,
                "rows": int(len(phase)),
                "runs": [[ph.PHASES[p], int(s), int(e)] for p, s, e in ph.phase_segments(phase)],
            }
        )
        log(f"{fn}: {len(phase)} rows, {len(meta_flights[-1]['runs'])} phase runs")

    cfg_info = {"round": round_no, "sha256": st.sha256_file(config_path), "pass_min": pass_min, "thresholds": cfg_doc["thresholds"]}
    meta = {
        "schema": "phase_validation/1",
        "round": round_no,
        "seed": SEED,
        "n_flights": n_flights,
        "pass_min": pass_min,
        "selection_rule": f"numpy.random.default_rng({SEED}).choice(sorted DEV master indices, {n_flights}, replace=False)",
        "selection": selection,
        "config": {"path": str(config_path.name), "sha256": cfg_info["sha256"], "thresholds": cfg_doc["thresholds"], "source": cfg_doc.get("source")},
        "cache_manifest_sha256": st.sha256_file(manifest_path or ng.MANIFEST_JSON) if Path(manifest_path or ng.MANIFEST_JSON).is_file() else None,
        "flights": meta_flights,
    }
    st.write_json_atomic(out / "meta.json", meta)
    review = out / "review.md"
    if not review.exists():
        review.write_text(review_template(round_no, selection, files, cfg_info), encoding="utf-8")
        log(f"{review}: template written. P2.14 is your task: PASS or FAIL for each plot.")
    else:
        log(f"{review}: exists, left as it is.")
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round", type=int, required=True, dest="round_no")
    ap.add_argument("--force", action="store_true", help="make the plots of this round again (the review file is not touched)")
    ap.add_argument("--count", action="store_true", help="count PASS and FAIL in review.md (G2.5) instead of making plots")
    ap.add_argument("--write", action="store_true", help="with --count: write result.json into the round folder")
    a = ap.parse_args()
    try:
        if a.count:
            count_review(round_no=a.round_no, write=a.write)
        else:
            run(round_no=a.round_no, force=a.force)
    except (Stop, ValueError, KeyError, FileNotFoundError) as e:
        print(f"STOP: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
