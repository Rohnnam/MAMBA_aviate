"""P2.14 / FB2.1 diagnosis. WHY do the phase bands look the way they do? Read-only. It changes no setting and no rule.

`scripts/phase_whatif.py` (Rule P) said: no change. Two settings, H_TAXI_MAX_FT and CONFIRM_S, trade one problem for another. This script
looks inside the problems on the same DEV flights (the same 600 flights, same draw) and counts the causes, so that the next step is chosen
from what the data shows and not from a guess. It chooses nothing.

    python scripts/phase_diag.py [--n 600]     writes docs/phase_validation/phase_diag.json and prints the report

Flights. The same draw as phase_whatif.py (the 20 review flights, then DEV flights with numpy.random.default_rng(1)). No HOLDOUT flight is
opened (R14). The work is saved every 50 flights in docs/phase_validation/phase_diag_work.json. If the run stops, run it again: it resumes.

What it counts, at the values now (configs/phases.yaml). A "variant" is the same values with one change.
  1. Slivers (bands under 30 s that are not TAXI or TAKEOFF): the length, the phases before and after, and which threshold the signals
     sit nearest to while the band starts and ends (heuristic: the median distance of the signal to each threshold, in units of a
     natural spread: VSpd 150 ft/min, h 150 ft at H_CRUISE_MIN_FT, h 100 ft at H_TAKEOFF_MAX_FT, IAS 5 kt; the nearest one below 1 wins).
  2. Flights that stand still at the end but whose last band is not TAXI: the last phase and the height above the field at the end.
  3. Flights with 20 s or more of TAXI at IAS 60 kt or more ("late TAXI") at the values now, and in the variant CONFIRM_S 15: what the
     start of the flight looks like (record starts while moving, field window unsteady, the TAKEOFF window is cut by an IAS dip, or by the
     climb through H_TAKEOFF_MAX_FT, or no window).
  4. Flights with a TAXI band (not the first) in which AltMSL moves more than 300 ft ("TAXI in air"), in the variants H_TAXI_MAX_FT 300
     and 700: the phase before it, the height and IAS where it starts, and whether the IAS dropped to under 5 kt (a drop-out).
  5. IAS quality: flights with a missing IAS, flights with an IAS drop-out in the air.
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
from scripts import phase_whatif as wi  # noqa: E402

Stop = mp.Stop
PV = ROOT / "docs" / "phase_validation"
OUT_JSON = PV / "phase_diag.json"
WORK_JSON = PV / "phase_diag_work.json"
SCHEMA = "phase_diag/1"
WORK_SCHEMA = "phase_diag_work/1"
N_DEFAULT = wi.N_DEFAULT
SAVE_EVERY = 50
VARIANT_CONFIRM_S = 15
VARIANT_H_TAXI = (300, 700)
SPREAD = {"VSpd": 150.0, "h at H_CRUISE_MIN": 150.0, "h at H_TAKEOFF_MAX": 100.0, "IAS at IAS_TAXI_MAX": 5.0}
DROPOUT_KT = 5.0
DROPOUT_S = 5
AIR_FT = 300.0
LEN_BINS = ((0, 10, "<10 s"), (10, 15, "10-14 s"), (15, 20, "15-19 s"), (20, 25, "20-24 s"), (25, 30, "25-29 s"))
H_BINS = ((-1e9, 100, "<=100 ft"), (100, 300, "100-300 ft"), (300, 700, "300-700 ft"), (700, 1e9, ">700 ft"))
NAME = {i: n for i, n in enumerate(ph.PHASES)}


def say(msg=""):
    print(msg, flush=True)


def _bin(x, bins):
    for lo, hi, label in bins:
        if lo <= x < hi:
            return label
    return bins[-1][2]


def pname(p):
    return NAME.get(int(p), "start" if int(p) < 0 else "end")


# ---------------------------------------------------------------------------------------------- one flight
def field_elevation(alt, window):
    fe = ph._field_elevation(np.asarray(alt, dtype=np.float64), window)
    return float(fe[-1]) if fe.size else float("nan")


def boundary_cause(s, e, h, ias_f, vs_f, th):
    """Which threshold are the signals nearest to around a band [s, e)? Heuristic. Returns a label."""
    c = int(th["CONFIRM_S"])
    lo, hi = max(0, s - c), min(h.size, e + 1)
    if hi <= lo:
        return "other"
    w = slice(lo, hi)
    vs = vs_f[w]
    d = {
        "VSpd": np.minimum(np.abs(vs - th["VSPD_LEVEL_FPM"]), np.abs(vs + th["VSPD_LEVEL_FPM"])) / SPREAD["VSpd"],
        "h at H_CRUISE_MIN": np.abs(h[w] - th["H_CRUISE_MIN_FT"]) / SPREAD["h at H_CRUISE_MIN"],
        "h at H_TAKEOFF_MAX": np.abs(h[w] - th["H_TAKEOFF_MAX_FT"]) / SPREAD["h at H_TAKEOFF_MAX"],
        "IAS at IAS_TAXI_MAX": np.abs(ias_f[w] - th["IAS_TAXI_MAX_KT"]) / SPREAD["IAS at IAS_TAXI_MAX"],
    }
    med = {k: float(np.nanmedian(v)) if np.isfinite(v).any() else np.inf for k, v in d.items()}
    k = min(med, key=med.get)
    return k if med[k] < 1.0 else "other"


def sliver_facts(phase, h, ias_f, vs_f, th):
    runs = ph.phase_segments(phase)
    out = []
    for k, (p, s, e) in enumerate(runs):
        if (e - s) < wi.SLIVER_S and p not in (ph.TAXI, ph.TAKEOFF):
            prev = runs[k - 1][0] if k > 0 else -1
            nxt = runs[k + 1][0] if k + 1 < len(runs) else -2
            hh = h[s:e]
            out.append(
                {
                    "phase": int(p), "prev": int(prev), "next": int(nxt), "len": int(e - s),
                    "h_mean": float(np.nanmean(hh)) if np.isfinite(hh).any() else None,
                    "cause": boundary_cause(s, e, h, ias_f, vs_f, th),
                }
            )
    return out


def takeoff_window(alt_f, ias_f, fe, th, confirm_s=VARIANT_CONFIRM_S):
    """What the start of the flight looks like for the TAKEOFF condition (IAS >= IAS_TAXI_MAX_KT and h < H_TAKEOFF_MAX_FT)."""
    h = alt_f - fe
    with np.errstate(invalid="ignore"):
        fast = np.isfinite(ias_f) & (ias_f >= th["IAS_TAXI_MAX_KT"])
        cond = fast & (h < th["H_TAKEOFF_MAX_FT"])
    idx = np.flatnonzero(fast)
    if idx.size == 0:
        return {"kind": "no IAS above the TAXI limit", "run": 0}
    t0 = int(idx[0])
    if t0 < 5:
        return {"kind": "record starts while moving", "run": 0, "t0": t0}
    first_alt = alt_f[: int(th["FIELD_WINDOW_S"])]
    first_alt = first_alt[np.isfinite(first_alt)]
    if first_alt.size and float(first_alt.max() - first_alt.min()) > 100.0:
        return {"kind": "field window unsteady (AltMSL range > 100 ft)", "run": 0, "t0": t0}
    t1 = np.flatnonzero(cond)
    if t1.size == 0:
        return {"kind": "no TAKEOFF window (h is already above the limit)", "run": 0, "t0": t0}
    t1 = int(t1[0])
    n = cond.size
    end = t1
    while end < n and cond[end]:
        end += 1
    run = end - t1
    if run >= confirm_s:
        kind = f"window of {confirm_s} s or more"
    elif end >= n:
        kind = "window cut by the end of the record"
    elif not fast[end]:
        kind = "window cut by an IAS dip"
    else:
        kind = "window cut by the climb through H_TAKEOFF_MAX_FT"
    return {"kind": kind, "run": int(run), "t0": t0}


def trap_event(phase, alt_f, ias_f, fe):
    """The first TAXI band (not the first band) in which AltMSL moves more than TRAP_FT. None if there is none."""
    for p, s, e in ph.phase_segments(phase):
        if p != ph.TAXI or s == 0:
            continue
        seg = alt_f[s:e]
        seg = seg[np.isfinite(seg)]
        if seg.size and float(seg.max() - seg.min()) > wi.TRAP_FT:
            prev = int(phase[s - 1])
            i30 = ias_f[s : min(e, s + 30)]
            mn = float(np.nanmin(i30)) if np.isfinite(i30).any() else float("nan")
            return {
                "prev": prev, "h_start": float(alt_f[s] - fe), "ias_start": float(ias_f[s]) if np.isfinite(ias_f[s]) else None,
                "ias_min_30s": mn, "dropout": bool(np.isfinite(mn) and mn < DROPOUT_KT), "len": int(e - s), "range": float(seg.max() - seg.min()),
            }
    return None


def air_dropout(alt_f, ias_f, fe):
    """1 if the IAS is under DROPOUT_KT for DROPOUT_S seconds in a row while the aircraft is more than AIR_FT above the field."""
    h = alt_f - fe
    with np.errstate(invalid="ignore"):
        b = np.isfinite(ias_f) & (ias_f < DROPOUT_KT) & (h > AIR_FT)
    return int(ph._run_length(b).max(initial=0) >= DROPOUT_S)


def _clean(x):
    """Plain JSON: a value that is not finite becomes None."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


def diagnose_flight(alt, ias, vs, th):
    """The facts of one flight at the values `th` (the thresholds dict). Everything is plain numbers and strings."""
    alt, ias, vs = (np.asarray(a, dtype=np.float64) for a in (alt, ias, vs))
    alt_f, ias_f, vs_f = ph._ffill1d(alt), ph._ffill1d(ias), ph._ffill1d(vs)
    fe = field_elevation(alt, int(th["FIELD_WINDOW_S"]))
    h = alt_f - fe

    def cfg(**kw):
        return ph.PhaseConfig.from_thresholds({**th, **kw})

    p0 = ph.segment_phases(alt, ias, vs, cfg())
    p15 = ph.segment_phases(alt, ias, vs, cfg(CONFIRM_S=VARIANT_CONFIRM_S))
    pv = {hh: ph.segment_phases(alt, ias, vs, cfg(H_TAXI_MAX_FT=hh)) for hh in VARIANT_H_TAXI}
    m0 = wi.candidate_measures(p0, alt_f, ias_f)
    m15 = wi.candidate_measures(p15, alt_f, ias_f)
    stopped = wi.ends_stopped(alt_f, ias_f)
    tail = alt_f[-wi.STOP_WINDOW_S :]
    tail = tail[np.isfinite(tail)]
    h_end = float(np.median(tail) - fe) if tail.size else None
    return _clean({
        "rows": int(alt.size),
        "fe": fe,
        "ias_missing": int(np.isnan(ias).any()),
        "ias_all_missing": int(np.isnan(ias).all()),
        "air_dropout": air_dropout(alt_f, ias_f, fe),
        "slivers": sliver_facts(p0, h, ias_f, vs_f, th),
        "stopped": int(stopped),
        "last": int(p0[-1]) if p0.size else 0,
        "h_end": h_end,
        "late": int(m0[3]),
        "late_c15": int(m15[3]),
        "window": takeoff_window(alt_f, ias_f, fe, th),
        "trap": trap_event(p0, alt_f, ias_f, fe),
        "trap_h": {str(hh): trap_event(pv[hh], alt_f, ias_f, fe) for hh in VARIANT_H_TAXI},
    })


# ---------------------------------------------------------------------------------------------- the report
def _count(items):
    return dict(Counter(items).most_common())


def summarize(facts, ids):
    """Counts over the flights `ids`. `facts[mi]` comes from diagnose_flight."""
    F = [facts[i] for i in ids]
    n = len(F)
    sl = [s for f in F for s in f["slivers"]]
    out = {
        "n_flights": n,
        "ias": {"flights_with_missing_ias": sum(f["ias_missing"] for f in F), "flights_without_any_ias": sum(f["ias_all_missing"] for f in F),
                "flights_with_air_dropout": sum(f["air_dropout"] for f in F)},
        "slivers": {
            "total": len(sl), "per_flight": len(sl) / n if n else 0.0,
            "by_length": {label: sum(1 for s in sl if lo <= s["len"] < hi) for lo, hi, label in LEN_BINS},
            "by_cause": _count([s["cause"] for s in sl]),
            "by_pattern": _count([f"{pname(s['prev'])} > {pname(s['phase'])} > {pname(s['next'])}" for s in sl]),
            "by_height": _count([_bin(s["h_mean"], ((-1e9, 300, "h < 300 ft"), (300, 1000, "300-1000 ft"), (1000, 1500, "1000-1500 ft"), (1500, 1e9, "h >= 1500 ft"))) for s in sl if s["h_mean"] is not None]),
        },
    }
    end = [f for f in F if f["stopped"] and f["last"] != ph.TAXI]
    out["end_errors"] = {
        "n_stopped": sum(f["stopped"] for f in F), "n_wrong": len(end),
        "by_last_phase_and_height": _count([f"{pname(f['last'])}, {_bin(f['h_end'] if f['h_end'] is not None else 0.0, H_BINS)}" for f in end]),
    }
    late0 = [f for f in F if f["late"]]
    late15 = [f for f in F if f["late_c15"] and not f["late"]]
    out["late_taxi"] = {
        "at_values_now": {"n": len(late0), "start_of_flight": _count([f["window"]["kind"] for f in late0])},
        "added_by_confirm_s_15": {
            "n": len(late15), "start_of_flight": _count([f["window"]["kind"] for f in late15]),
            "window_s_quartiles": [float(x) for x in np.percentile([f["window"]["run"] for f in late15], [25, 50, 75])] if late15 else [],
        },
    }
    for hh in VARIANT_H_TAXI:
        ev = [f["trap_h"][str(hh)] for f in F if f["trap_h"][str(hh)] and not f["trap"]]
        out[f"taxi_in_air_h_{hh}"] = {
            "n_new": len(ev),
            "n_at_values_now": sum(1 for f in F if f["trap"]),
            "phase_before": _count([pname(e["prev"]) for e in ev]),
            "ias_dropout_under_5_kt": sum(1 for e in ev if e["dropout"]),
            "start_height": _count([_bin(e["h_start"], H_BINS) for e in ev]),
        }
    return out


def fmt_dict(d, indent="      ", top=None):
    items = list(d.items())[: top or len(d)]
    return "\n".join(f"{indent}{v:>5d}  {k}" for k, v in items) if items else f"{indent}(none)"


def report(summ, review, log=say):
    S = summ
    n = S["n_flights"]
    log(f"Diagnosis at the values now. {n} DEV flights.")
    q = S["ias"]
    log(f"IAS: {q['flights_with_missing_ias']} flights have a missing IAS value, {q['flights_without_any_ias']} have none at all, "
        f"{q['flights_with_air_dropout']} have a drop-out in the air (under {DROPOUT_KT:g} kt for {DROPOUT_S} s or more, more than {AIR_FT:g} ft above the field).")
    s = S["slivers"]
    log("")
    log(f"1. Slivers: {s['total']} bands under {wi.SLIVER_S} s ({s['per_flight']:.2f} per flight).")
    log("   by length:")
    log(fmt_dict(s["by_length"]))
    log("   by the threshold the signals sit nearest to (heuristic):")
    log(fmt_dict(s["by_cause"]))
    log("   by height above the field:")
    log(fmt_dict(s["by_height"]))
    log("   the most common patterns (before > band > after):")
    log(fmt_dict(s["by_pattern"], top=12))
    e = S["end_errors"]
    log("")
    log(f"2. Flights that stand still at the end: {e['n_stopped']}. Their last band is not TAXI in {e['n_wrong']}:")
    log(fmt_dict(e["by_last_phase_and_height"]))
    lt = S["late_taxi"]
    log("")
    log(f"3. Late TAXI (20 s or more of TAXI at IAS 60 kt or more). At the values now: {lt['at_values_now']['n']} flights. What their start looks like:")
    log(fmt_dict(lt["at_values_now"]["start_of_flight"]))
    a = lt["added_by_confirm_s_15"]
    log(f"   Added by CONFIRM_S {VARIANT_CONFIRM_S}: {a['n']} flights. What their start looks like:")
    log(fmt_dict(a["start_of_flight"]))
    if a["window_s_quartiles"]:
        q1, q2, q3 = a["window_s_quartiles"]
        log(f"   length of their first TAKEOFF window (s): quartiles {q1:.0f} / {q2:.0f} / {q3:.0f}")
    for hh in VARIANT_H_TAXI:
        t = S[f"taxi_in_air_h_{hh}"]
        log("")
        log(f"4. TAXI in air at H_TAXI_MAX_FT {hh}: {t['n_new']} new flights (at the values now: {t['n_at_values_now']}). IAS dropped under {DROPOUT_KT:g} kt in {t['ias_dropout_under_5_kt']}.")
        log("   phase before it:")
        log(fmt_dict(t["phase_before"]))
        log("   height above the field where it starts:")
        log(fmt_dict(t["start_height"]))
    log("")
    log("The 20 review flights: slivers, nearest threshold of the most common cause, last band and height above the field at the end, start of the flight")
    for r in review:
        f = r["facts"]
        top = Counter(x["cause"] for x in f["slivers"]).most_common(1)
        top = top[0][0] if top else "-"
        he = "?" if f["h_end"] is None else f"{f['h_end']:.0f} ft"
        log(f"  {r['k']:02d} {r['master_index']:>6d}  slivers {len(f['slivers']):>2d} ({top})   ends: {pname(f['last'])}, {he}, "
            f"{'stands still' if f['stopped'] else 'moving'}   start: {f['window']['kind']}")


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
    sig = wi._sig({"th": th, "ids": ids, "phases_py": st.sha256_file(Path(ph.__file__)), "self": st.sha256_file(Path(__file__)), "n_review": n_review})
    work_path = Path(work_path or WORK_JSON)
    facts = wi.load_work(work_path, sig)
    todo = [i for i in ids if i not in facts]
    log(f"Phase diagnosis. {len(ids)} DEV flights: the {n_review} review flights and {len(ids) - n_review} others. HOLDOUT flights are not opened.")
    if facts:
        log(f"Resuming: {len(facts)} flights are done, {len(todo)} are left.")
    for k, mi in enumerate(todo, 1):
        fl = store.load(mi)
        alt, ias, vs = (np.where(fl.nan_mask[:, c], np.nan, fl.x[:, c]) for c in cols)
        facts[mi] = diagnose_flight(alt, ias, vs, th)
        if k % SAVE_EVERY == 0 or k == len(todo):
            wi.save_work(work_path, sig, facts)
        if k % 100 == 0 and k != len(todo):
            log(f"  {len(ids) - len(todo) + k} of {len(ids)} flights done")
    if not todo and not work_path.is_file():
        wi.save_work(work_path, sig, facts)
    summ = summarize(facts, ids)
    review = [{"k": k, "master_index": mi, "facts": facts[mi]} for k, mi in enumerate(ids[:n_review], 1)]
    out = {"schema": SCHEMA, "thresholds": th, "config_sha256": st.sha256_file(config_path), "phases_py_sha256": st.sha256_file(Path(ph.__file__)),
           "sample": {"n": len(ids), "n_review": n_review, "ids": ids}, "summary": summ, "review_flights": review}
    st.write_json_atomic(out_path or OUT_JSON, out)
    log("")
    report(summ, review, log)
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
