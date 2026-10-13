"""P2.14 / FB2.1 diagnosis, part 2. Read-only. It changes no setting and no rule, and it chooses nothing.

Part 1 (scripts/phase_diag.py) counted the problems on the 600 DEV flights of the first draw ("exploration sample", seed 1).
It left two questions open, and this script answers them on the same 600 flights:

  A. WHERE is the "late TAXI"? Part 1 said that in 96 of the 99 flights that CONFIRM_S 15 adds, the first TAKEOFF window is 15 s or
     more (quartiles 29 / 32 / 36 s). Then the takeoff is confirmed, and the 20 s of TAXI at IAS 60 kt or more must be somewhere else
     in the flight. This part finds that band: is it the first band, which phase comes before it, how far into the flight it is, how
     many seconds are fast, and how high the aircraft is. It also prints the bands of six flights, as case files.
  B. Can VSPD_LEVEL_FPM (one of the 7 values that FB2.1 allows) reduce the short bands? Part 1: 81 % of the short bands are at 1500 ft or
     more above the field, in cruise, and the signals are mostly not near a threshold ("other"), so the vertical speed swings wide.
     This part measures VSPD_LEVEL_FPM 300 .. 800 with CONFIRM_S 10 and 15 on the same measures as Rule P, and counts how many flights keep
     a CLIMB, DESCENT, APPROACH_LANDING, CRUISE and TAKEOFF band (a large VSPD_LEVEL_FPM can remove labels, e.g. a normal approach is
     about 400 ft/min).
     It is a table. It chooses nothing. A rule that chooses will be written and committed first, and it will run on a second draw of
     DEV flights (seed 2, no flight of the first draw), so that the rule is not tested on the flights that suggested it.

    python scripts/phase_diag2.py [--n 600]    writes docs/phase_validation/phase_diag2.json and prints the report

Flights: the same draw as phase_whatif.py and phase_diag.py. No HOLDOUT flight is opened (R14). The work is saved every 50 flights in
docs/phase_validation/phase_diag2_work.json. If the run stops, run it again: it resumes.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data import ngafid as ng  # noqa: E402
from data import phases as ph  # noqa: E402
from data import stats as st  # noqa: E402
from scripts import make_phase_plots as mp  # noqa: E402
from scripts import phase_diag as dg  # noqa: E402
from scripts import phase_whatif as wi  # noqa: E402

Stop = mp.Stop
PV = ROOT / "docs" / "phase_validation"
OUT_JSON = PV / "phase_diag2.json"
WORK_JSON = PV / "phase_diag2_work.json"
SCHEMA = "phase_diag2/1"
N_DEFAULT = wi.N_DEFAULT
SAVE_EVERY = 50
VSPD_GRID = (300, 400, 500, 600, 800)
CONFIRM_GRID = (10, 15)
LATE_CONFIRM_S = 15
N_CASES = 6
CASE_BANDS = 12
PEAK_BINS = ((0, 400, "peak |VSpd| under 400"), (400, 600, "400-599"), (600, 900, "600-899"), (900, 1e12, "900 or more"))
PRESENT = (ph.CLIMB, ph.CRUISE, ph.DESCENT, ph.APPROACH_LANDING, ph.TAKEOFF)
PRESENT_NAMES = [ph.PHASES[p] for p in PRESENT]


def say(msg=""):
    print(msg, flush=True)


def candidates(th):
    cs = sorted(set(CONFIRM_GRID) | {int(th["CONFIRM_S"])})
    vs = sorted(set(VSPD_GRID) | {int(th["VSPD_LEVEL_FPM"])})
    return [(c, v) for c in cs for v in vs]


def late_anatomy(phase, alt_f, ias_f, h):
    """The TAXI band with the most seconds at IAS >= LATE_IAS_KT: where it is, and what it looks like. None if there is no such second."""
    runs = ph.phase_segments(phase)
    n = len(phase)
    best = None
    for k, (p, s, e) in enumerate(runs):
        if p != ph.TAXI:
            continue
        fast = np.isfinite(ias_f[s:e]) & (ias_f[s:e] >= wi.LATE_IAS_KT)
        nf = int(fast.sum())
        if nf == 0 or (best is not None and nf <= best["fast_s"]):
            continue
        hs = h[s:e][fast]
        seg = alt_f[s:e]
        seg = seg[np.isfinite(seg)]
        best = {
            "first": bool(s == 0), "start_frac": float(s / n), "prev": dg.pname(runs[k - 1][0]) if k > 0 else "start", "len": int(e - s),
            "fast_s": nf, "h_median_fast": float(np.nanmedian(hs)) if np.isfinite(hs).any() else None,
            "alt_range": float(seg.max() - seg.min()) if seg.size else None,
        }
    if best is None:
        return None
    best["n_bands"] = len(runs)
    best["n_taxi_bands"] = sum(1 for p, _, _ in runs if p == ph.TAXI)
    best["n_takeoff_bands"] = sum(1 for p, _, _ in runs if p == ph.TAKEOFF)
    best["where"] = "never left the first TAXI band" if best["first"] else f"TAXI band after {best['prev']}"
    return best


def case_bands(phase, ias_f, h):
    """The first CASE_BANDS bands: [phase name, start s, length s, IAS at the start, height above the field at the start]."""
    out = []
    for p, s, e in ph.phase_segments(phase)[:CASE_BANDS]:
        out.append([ph.PHASES[p], int(s), int(e - s), float(ias_f[s]) if np.isfinite(ias_f[s]) else None, float(h[s]) if np.isfinite(h[s]) else None])
    return out


def sliver_peaks(phase, vs_f, th):
    """For each sliver (band under SLIVER_S s that is not TAXI or TAKEOFF): the largest |VSpd| in the band and in CONFIRM_S s before it."""
    c = int(th["CONFIRM_S"])
    out = []
    for p, s, e in ph.phase_segments(phase):
        if (e - s) < wi.SLIVER_S and p not in (ph.TAXI, ph.TAKEOFF):
            w = np.abs(vs_f[max(0, s - c) : e])
            out.append(float(np.nanmax(w)) if np.isfinite(w).any() else None)
    return out


def diagnose_flight2(alt, ias, vs, th):
    alt, ias, vs = (np.asarray(a, dtype=np.float64) for a in (alt, ias, vs))
    alt_f, ias_f, vs_f = ph._ffill1d(alt), ph._ffill1d(ias), ph._ffill1d(vs)
    fe = dg.field_elevation(alt, int(th["FIELD_WINDOW_S"]))
    h = alt_f - fe
    cands = candidates(th)
    table = []
    phases = {}
    for c, v in cands:
        p = ph.segment_phases(alt, ias, vs, ph.PhaseConfig.from_thresholds({**th, "CONFIRM_S": c, "VSPD_LEVEL_FPM": v}))
        phases[(c, v)] = p
        m = list(wi.candidate_measures(p, alt_f, ias_f))
        table.append(m + [int(np.any(p == k)) for k in PRESENT])
    base = (int(th["CONFIRM_S"]), int(th["VSPD_LEVEL_FPM"]))
    late_base = table[cands.index(base)][3]
    p15 = phases.get((LATE_CONFIRM_S, base[1]))
    late15 = table[cands.index((LATE_CONFIRM_S, base[1]))][3] if p15 is not None else 0
    anat = case = None
    if p15 is not None and late15 and not late_base:
        anat = late_anatomy(p15, alt_f, ias_f, h)
        case = case_bands(p15, ias_f, h)
    return dg._clean({
        "rows": int(alt.size), "stopped": wi.ends_stopped(alt_f, ias_f), "table": table, "late_base": int(late_base), "late_c15": int(late15),
        "anatomy": anat, "case": case, "peaks": sliver_peaks(phases[base], vs_f, th),
    })


# ---------------------------------------------------------------------------------------------- the report
def _q(v):
    return [float(x) for x in np.percentile(v, [25, 50, 75])] if len(v) else []


def summarize2(facts, ids, th):
    F = [facts[i] for i in ids]
    n = len(F)
    cands = candidates(th)
    stopped = np.array([f["stopped"] for f in F], dtype=bool)
    rows = []
    for j, (c, v) in enumerate(cands):
        m = np.array([f["table"][j] for f in F], dtype=np.int64).reshape(n, 5 + len(PRESENT))
        end_bad = int((stopped & (m[:, 2] == 0)).sum())
        rows.append({
            "CONFIRM_S": c, "VSPD_LEVEL_FPM": v, "n_stopped": int(stopped.sum()), "end_bad": end_bad,
            "M_end": end_bad / int(stopped.sum()) if stopped.any() else 0.0, "slivers_mean": float(m[:, 1].mean()) if n else 0.0,
            "flicker_flights": int((m[:, 1] >= wi.FLICKER_N).sum()), "late": int(m[:, 3].sum()), "trap": int(m[:, 4].sum()),
            "has": {name: int(m[:, 5 + i].sum()) for i, name in enumerate(PRESENT_NAMES)},
        })
    an = [f["anatomy"] for f in F if f["anatomy"]]
    peaks = [p for f in F for p in f["peaks"] if p is not None]
    return {
        "n_flights": n, "table": rows,
        "late_added_by_confirm_s_15": {
            "n": sum(1 for f in F if f["late_c15"] and not f["late_base"]), "with_anatomy": len(an),
            "where": dict(Counter(a["where"] for a in an).most_common()),
            "start_frac_quartiles": _q([a["start_frac"] for a in an]), "fast_s_quartiles": _q([a["fast_s"] for a in an]),
            "band_len_quartiles": _q([a["len"] for a in an]), "height_median_fast_quartiles": _q([a["h_median_fast"] for a in an if a["h_median_fast"] is not None]),
            "alt_range_quartiles": _q([a["alt_range"] for a in an if a["alt_range"] is not None]),
            "n_takeoff_bands_quartiles": _q([a["n_takeoff_bands"] for a in an]), "n_taxi_bands_quartiles": _q([a["n_taxi_bands"] for a in an]),
        },
        "sliver_peaks": {"n": len(peaks), **{label: sum(1 for p in peaks if lo <= p < hi) for lo, hi, label in PEAK_BINS}},
    }


def fmt_q(q, unit=""):
    return " / ".join(f"{x:.2f}".rstrip("0").rstrip(".") for x in q) + unit if q else "-"


def report(summ, cases, th, log=say):
    S = summ
    log(f"Diagnosis part 2 at the values now. {S['n_flights']} DEV flights.")
    a = S["late_added_by_confirm_s_15"]
    log("")
    log(f"A. Late TAXI added by CONFIRM_S {LATE_CONFIRM_S}: {a['n']} flights. The TAXI band with the most seconds at IAS {wi.LATE_IAS_KT:g} kt or more:")
    log(dg.fmt_dict(a["where"]))
    log(f"   share of the flight before the band starts (quartiles): {fmt_q(a['start_frac_quartiles'])}")
    log(f"   seconds at IAS {wi.LATE_IAS_KT:g} kt or more in it (quartiles): {fmt_q(a['fast_s_quartiles'])}")
    log(f"   length of the band, s (quartiles): {fmt_q(a['band_len_quartiles'])}")
    log(f"   height above the field in those seconds, ft (quartiles): {fmt_q(a['height_median_fast_quartiles'])}")
    log(f"   altitude range inside the band, ft (quartiles): {fmt_q(a['alt_range_quartiles'])}")
    log(f"   TAKEOFF bands and TAXI bands in the flight (quartiles): {fmt_q(a['n_takeoff_bands_quartiles'])}  and  {fmt_q(a['n_taxi_bands_quartiles'])}")
    log("")
    log(f"   Case files: the first {CASE_BANDS} bands of {len(cases)} of these flights (CONFIRM_S {LATE_CONFIRM_S}). phase, start s, length s, IAS at start, height at start")
    for mi, bands in cases:
        log(f"   flight {mi}:")
        for name, s, ln, i0, h0 in bands:
            log(f"      {name:<17} {s:>6d} {ln:>6d}   IAS {('%.0f' % i0) if i0 is not None else '-':>4}   h {('%.0f' % h0) if h0 is not None else '-':>6}")
    pk = S["sliver_peaks"]
    log("")
    log(f"B. Short bands at the values now: the largest |VSpd| in the band and in the {int(th['CONFIRM_S'])} s before it ({pk['n']} bands):")
    log(dg.fmt_dict({label: pk[label] for _, _, label in PEAK_BINS}))
    log("")
    log("   VSPD_LEVEL_FPM x CONFIRM_S (the other values as now). Flights that keep a band of the phase: CLIMB, DESCENT, APPROACH_LANDING, CRUISE, TAKEOFF")
    log("   CONFIRM_S  VSPD   end-of-flight errors   slivers/flight  flicker flights  late TAXI  TAXI in air    CLIMB DESCENT APPROACH CRUISE TAKEOFF")
    base = (int(th["CONFIRM_S"]), int(th["VSPD_LEVEL_FPM"]))
    for r in S["table"]:
        tag = "*" if (r["CONFIRM_S"], r["VSPD_LEVEL_FPM"]) == base else " "
        h = r["has"]
        log(f" {tag} {r['CONFIRM_S']:>8d} {r['VSPD_LEVEL_FPM']:>5d}   {r['end_bad']:>4d} of {r['n_stopped']:<4d} {r['M_end']:>6.1%}   {r['slivers_mean']:>12.2f}  "
            f"{r['flicker_flights']:>14d}  {r['late']:>9d}  {r['trap']:>11d}    {h['CLIMB']:>5d} {h['DESCENT']:>7d} {h['APPROACH_LANDING']:>8d} {h['CRUISE']:>6d} {h['TAKEOFF']:>7d}")
    log("   * = the values now. This is a table. It chooses nothing.")


# ---------------------------------------------------------------------------------------------- the run
def run(*, n=N_DEFAULT, cache_dir=None, header_path=None, splits_path=None, channels_path=None, config_path=None, constants_path=None,
        out_path=None, work_path=None, log=say):
    n_review, _, _ = mp.load_review_constants(constants_path)
    config_path = Path(config_path or ph.DEFAULT_CONFIG)
    th = yaml.safe_load(config_path.read_text(encoding="utf-8"))["thresholds"]
    store = ng.NgafidStore(cache_dir, header_path, splits_path, channels_path)
    if set(store.dev) & store.holdout:
        raise Stop("a HOLDOUT flight is in the DEV list")
    ids = wi.sample_ids(store.dev, n_review, n)
    if set(ids) & store.holdout:
        raise Stop("a HOLDOUT flight is in the sample")
    cols = [store.channels.index(c) for c in ph.COLUMNS]
    sig = wi._sig({"th": th, "ids": ids, "phases_py": st.sha256_file(Path(ph.__file__)), "self": st.sha256_file(Path(__file__)),
                   "diag": st.sha256_file(Path(dg.__file__)), "n_review": n_review, "cands": candidates(th)})
    work_path = Path(work_path or WORK_JSON)
    facts = wi.load_work(work_path, sig)
    todo = [i for i in ids if i not in facts]
    log(f"Phase diagnosis, part 2. {len(ids)} DEV flights: the {n_review} review flights and {len(ids) - n_review} others. HOLDOUT flights are not opened.")
    if facts:
        log(f"Resuming: {len(facts)} flights are done, {len(todo)} are left.")
    for k, mi in enumerate(todo, 1):
        fl = store.load(mi)
        alt, ias, vs = (np.where(fl.nan_mask[:, c], np.nan, fl.x[:, c]) for c in cols)
        facts[mi] = diagnose_flight2(alt, ias, vs, th)
        if k % SAVE_EVERY == 0 or k == len(todo):
            wi.save_work(work_path, sig, facts)
        if k % 100 == 0 and k != len(todo):
            log(f"  {len(ids) - len(todo) + k} of {len(ids)} flights done")
    if not todo and not work_path.is_file():
        wi.save_work(work_path, sig, facts)
    summ = summarize2(facts, ids, th)
    cases = [(mi, facts[mi]["case"]) for mi in ids if facts[mi]["case"]][:N_CASES]
    out = {"schema": SCHEMA, "thresholds": th, "config_sha256": st.sha256_file(config_path), "phases_py_sha256": st.sha256_file(Path(ph.__file__)),
           "sample": {"n": len(ids), "n_review": n_review, "ids": ids}, "summary": summ, "cases": [{"master_index": mi, "bands": b} for mi, b in cases]}
    st.write_json_atomic(out_path or OUT_JSON, out)
    log("")
    report(summ, cases, th, log)
    log("")
    log(f"Written: {out_path or OUT_JSON}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=N_DEFAULT, help="number of DEV flights (the 20 review flights are always in)")
    a = ap.parse_args()
    try:
        run(n=a.n)
    except (Stop, ValueError, KeyError, FileNotFoundError) as e:
        print(f"STOP: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
