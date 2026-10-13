"""P2.14, the final check. AltMSL sheets of the 20 review flights, with the phase bands.

    python scripts/phase_sheet.py --round 2

The user's last look at P2 (DEC-17): does each phase band fit the AltMSL trace next to it?
10 flights per image, 2 columns x 5 rows, in docs/phase_validation/round<r>/:
    altmsl_sheet_1.png   flights 1 to 10 of the round
    altmsl_sheet_2.png   flights 11 to 20
    altmsl_sheets.json   which flight is on which sheet, the checksum of each image, of meta.json and of configs/phases.yaml
Each panel shows AltMSL, the field elevation (solid line), the height of H_CRUISE_MIN_FT above the field (dash-dot) and the phase bands
(the colours and the codes of the review plots). It shows no IAS, no VSpd and no verdict of the reviewer.

The flights, the phases and the settings are those of the review plots of the round. The script stops if configs/phases.yaml is not the
file that the plots were made with (checksum in meta.json), or if the phases it computes are not the runs in meta.json.
It reads DEV flights from the cache only. It never opens a HOLDOUT flight (R14). It stops if the sheets exist (--force writes them again over
the same names; nothing is deleted).
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data import ngafid as ng  # noqa: E402
from data import phases as ph  # noqa: E402
from data import stats as st  # noqa: E402
from scripts import make_phase_plots as mp  # noqa: E402

Stop = mp.Stop
OUT_BASE = mp.OUT_BASE
SCHEMA = "phase_sheet/1"
COLS, ROWS = 2, 5
PER_SHEET = COLS * ROWS
FIG_INCHES = (16.0, 12.5)
DPI = 100
SHEETS_JSON = "altmsl_sheets.json"


def say(msg):
    print(msg, flush=True)


def sheet_name(i):
    return f"altmsl_sheet_{i}.png"


def split_sheets(n):
    """[(first index, last index + 1)] of the flights on each sheet: 10 per sheet, in order."""
    return [(a, min(a + PER_SHEET, n)) for a in range(0, n, PER_SHEET)]


def field_elevation(alt, cfg):
    """The value the state machine ends up with after FIELD_WINDOW_S seconds (as in the review plots). NaN if there is no AltMSL."""
    w = alt[: cfg.field_window_s]
    return float(np.nanmedian(w)) if np.isfinite(w).any() else float("nan")


def draw_panel(ax, k, mi, alt, phase, cfg):
    """One flight: the phase bands, the AltMSL trace, the field elevation and the H_CRUISE_MIN_FT line."""
    n = len(phase)
    t = np.arange(n) / 60.0
    runs = ph.phase_segments(phase)
    for pid, s, e in runs:
        ax.axvspan(s / 60.0, e / 60.0, color=mp.PHASE_COLOURS[ph.PHASES[pid]], alpha=0.28, lw=0)
    ax.plot(t, alt, color="#222222", lw=0.9)
    fe = field_elevation(alt, cfg)
    if np.isfinite(fe):
        ax.axhline(fe, color="#444444", lw=0.6, ls="-")
        ax.axhline(fe + cfg.h_cruise_min_ft, color="#444444", lw=0.6, ls="-.")
    ax.set_xlim(0, max(n, 1) / 60.0)
    ax.set_title(f"{k:02d}   Master Index {mi}   {n / 60.0:.0f} min", fontsize=9, loc="left")
    ax.set_ylabel("AltMSL (ft)", fontsize=7)
    ax.set_xlabel("minutes", fontsize=7)
    ax.tick_params(labelsize=7)
    ymax = ax.get_ylim()[1]
    for pid, s, e in runs:
        if (e - s) >= max(30, 0.05 * n):
            ax.text((s + e) / 120.0, ymax, mp.PHASE_CODES[ph.PHASES[pid]], fontsize=6, ha="center", va="top", color="#111111")
    return ax


def draw_sheet(panels, cfg, title):
    """A figure with one panel per entry of panels = [(k, master index, alt, phase)]. Panels are filled row by row."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(ROWS, COLS, figsize=FIG_INCHES)
    flat = list(np.atleast_1d(axes).flatten())
    for ax, (k, mi, alt, phase) in zip(flat, panels):
        draw_panel(ax, k, mi, alt, phase, cfg)
    for ax in flat[len(panels):]:
        ax.set_visible(False)
    fig.suptitle(title, fontsize=10)
    fig.legend(
        handles=[Patch(facecolor=mp.PHASE_COLOURS[nm], alpha=0.5, label=nm) for nm in ph.PHASES], loc="lower center", ncol=6, fontsize=8, frameon=False
    )
    fig.text(
        0.5, 0.027,
        f"Lines: field elevation (solid), +{cfg.h_cruise_min_ft:g} ft above the field = H_CRUISE_MIN_FT (dash-dot). One row = one second.",
        fontsize=7, ha="center",
    )
    fig.tight_layout(rect=(0, 0.045, 1, 0.97))
    return fig


def png_bytes(fig):
    import matplotlib.pyplot as plt

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI)
    plt.close(fig)
    return buf.getvalue()


def run(*, round_no, out_base=None, cache_dir=None, header_path=None, splits_path=None, channels_path=None, config_path=None, force=False, log=say):
    out = Path(out_base or OUT_BASE) / f"round{round_no}"
    meta_p = out / "meta.json"
    if not meta_p.is_file():
        raise Stop(f"{meta_p} is missing. Make the plots of round {round_no} first (scripts/make_phase_plots.py).")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    if meta.get("schema") != "phase_validation/1" or int(meta.get("round", 0)) != round_no:
        raise Stop(f"{meta_p} is not the meta file of round {round_no}")
    config_path = Path(config_path or ph.DEFAULT_CONFIG)
    if st.sha256_file(config_path) != meta["config"]["sha256"]:
        raise Stop(f"{config_path.name} is not the file that the plots of round {round_no} were made with (the checksum in meta.json differs). Nothing was written.")
    cfg = ph.load_phase_config(config_path)
    flights = meta["flights"]
    if [f["k"] for f in flights] != list(range(1, len(flights) + 1)) or [f["master_index"] for f in flights] != meta["selection"]:
        raise Stop(f"{meta_p}: the flights are not 1 to {len(flights)} in the order of the selection")
    n = len(flights)
    parts = split_sheets(n)
    names = [out / sheet_name(i) for i in range(1, len(parts) + 1)]
    old = [p for p in names + [out / SHEETS_JSON] if p.exists()]
    if old and not force:
        raise Stop(f"{out} already holds {len(old)} sheet files. Use --force to make them again.")
    store = ng.NgafidStore(cache_dir, header_path, splits_path, channels_path)
    dev = set(store.dev)
    if dev & set(store.holdout):
        raise Stop("a HOLDOUT flight is in the DEV list")
    stray = [f["master_index"] for f in flights if f["master_index"] not in dev]
    if stray:
        raise Stop(f"flights that are not DEV flights: {stray}. Nothing was written.")
    if old:
        log(f"--force: the {len(old)} sheet files of this round are written again (same names, replaced in place; nothing is deleted).")

    mean, std = np.zeros(store.n_channels), np.ones(store.n_channels)  # the inputs x are not used here
    data = []
    for f in flights:
        alt, _ias, _vs, phase = mp.flight_traces(store, f["master_index"], mean, std, cfg)
        runs = [[ph.PHASES[p], int(s), int(e)] for p, s, e in ph.phase_segments(phase)]
        if len(phase) != f["rows"] or runs != f["runs"]:
            raise Stop(f"the phases of plot {f['k']:02d} (Master Index {f['master_index']}) are not the runs in meta.json. Nothing was written.")
        data.append((f["k"], f["master_index"], alt, phase))

    cfg_sha12 = st.sha256_file(config_path)[:12]
    sheets = []
    for i, ((a, b), path) in enumerate(zip(parts, names), 1):
        title = f"Round {round_no}: AltMSL with the phase bands, flights {a + 1} to {b} of {n}   (settings sha256 {cfg_sha12})"
        raw = png_bytes(draw_sheet(data[a:b], cfg, title))
        ng.write_bytes_atomic(path, raw)
        sheets.append({"file": path.name, "plots": [d[0] for d in data[a:b]], "master_index": [d[1] for d in data[a:b]], "sha256": st.sha256_file(path)})
        log(f"{path}: flights {a + 1} to {b}")
    st.write_json_atomic(
        out / SHEETS_JSON,
        {"schema": SCHEMA, "round": round_no, "config_sha256": meta["config"]["sha256"], "meta_sha256": st.sha256_file(meta_p), "sheets": sheets},
    )
    log(f"{out / SHEETS_JSON}: written")
    return sheets


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--round", type=int, required=True, dest="round_no")
    ap.add_argument("--force", action="store_true", help="make the sheets of this round again (same names, replaced in place)")
    a = ap.parse_args()
    try:
        run(round_no=a.round_no, force=a.force)
    except (Stop, ValueError, KeyError, FileNotFoundError) as e:
        print(f"STOP: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
