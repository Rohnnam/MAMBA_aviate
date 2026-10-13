"""Rule P3. Does logic revision 2 of the phase machine fix the defects of the 20 review flights, and does it hold on other flights?

Where this comes from. Review rounds 1 and 2 (20 plots each) gave 8 and 13 PASS. G2.5 needs 18. FB2.1 had no round left. The user then saw the
AltMSL sheets of round 2 and asked for the defects to be fixed, with the 20 flights not used as the target (DEC-21). The defects are of two kinds:
  1. The aircraft stands on the ground and the band says CRUISE, DESCENT or APPROACH_LANDING (flights 02, 03, 09, 10, 14). Table P2-A allows TAXI only
     after TAKEOFF or APPROACH_LANDING, and it measures height from the field of the first 60 s, so a landing at another field is not "on the ground".
  2. A gentle glide (under 300 ft/min in each second) is labelled CRUISE (flights 06, 18).
Logic revision 2 (data/phases.py, header) answers them with physics, not with values chosen for these flights: ground = slow and not sinking or climbing (no height);
TAXI may follow any phase; a flight phase may follow TAXI when IAS is 40 kt or more (no trap); V = exponential average of VSpd.
The level-off inside a CLIMB or DESCENT band (flights 08, 13, 15, 20) is NOT treated. It goes to docs/BACKLOG.md.

Rule P3 is written before it runs on the data. The bar below is fixed here. It is not changed after the result (R8).
It does not use the 20 review flights to choose or to judge. It uses fresh DEV flights that neither Rule P nor Rule P2 used.
The 20 are measured too, only to be shown. A HOLDOUT flight is never opened (R14).

    python scripts/phase_rule3.py [--n 600]    measure, choose, apply the bar, write docs/phase_validation/rev2_rule3.json. Changes no config and no PLAN file.

Flights. DEV flights that are not in the sample of Rule P (600, with the 20 review flights) and not in the sample of Rule P2 (600, seed 2).
numpy.random.default_rng(3).choice over the sorted ids that are left. The work is saved every 50 flights in docs/phase_validation/rev2_rule3_work.json.
If the run stops, run it again: it resumes.

Candidates. "now" = the values of configs/phases.yaml, logic revision 1. Then revision 2 with GROUND_CONFIRM_S 30 (twice CONFIRM_S 15; fixed, not tuned)
and every pair VSPD_LEVEL_FPM in {150, 200, 300} x TREND_S in {1, 30, 60}. The other values stay as they are. The cell (300, 1) is "revision 2, ground rule only".

A flight is BAD if it has at least one defect of these seven. E, M, F, L and T are those of Rule P2 (scripts/phase_rule2.py). R and A are new.
The limits of E, M, F were chosen while looking at the 20 plots of round 1, and R while looking at flights 06 and 18 of round 2. This is a disclosed choice.
  E  end      The aircraft stands still at the end (median IAS of the last 60 s under 5 kt and AltMSL range under 30 ft) and the last band is not TAXI.
  M  level    A CLIMB, DESCENT or APPROACH_LANDING band holds 120 s or more of level flight in one piece (AltMSL range over t-60 s to t+60 s at most 200 ft).
  F  flicker  8 or more bands of under 60 s, not TAXI and not TAKEOFF, whose starts lie within 300 s of each other.
  L  late     A TAXI band holds 15 s or more at IAS 60 kt or more.
  T  trap     A TAXI band after the start in which AltMSL moves by more than 300 ft (a false TAXI in the air).
  R  hidden   A CRUISE band in which AltMSL changes by 400 ft or more within 180 s (a climb or descent labelled level flight).
  A  exit     A TAXI band that is not the last band and is not followed by TAKEOFF (the aircraft left TAXI in the air, or took off from a field that is
              more than 300 ft above the first one). In revision 1 this cannot happen.

Choice among the nine revision 2 cells (NEAR = 1 point, MIN_GAIN = 2 points; D is the share of BAD flights)
  1. Dmin = the smallest D of the nine cells. Take the cells with D at most Dmin + NEAR.
  2. Among them take the cell that is nearest to (300, 1): the fewest changed values, then the fewest grid steps, then the smaller (VSPD_LEVEL_FPM, TREND_S).
  3. If it is not (300, 1), its D must be at least MIN_GAIN below the D of (300, 1). If it is not, take (300, 1).

The bar. Revision 2 with the chosen cell is ACCEPTED only if all five hold, on the fresh flights. Else it is REJECTED and nothing changes.
  B1  E: at most 1.0 % of the flights.
  B2  T or A: at most 1.0 % of the flights.
  B3  D at least 5 points below D now.
  B4  M and F: each at most 2 points above now.
  B5  L: at most 0.5 point above now.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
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
from scripts import phase_rule2 as r2  # noqa: E402
from scripts import phase_whatif as pw  # noqa: E402

Stop = mp.Stop

PV = ROOT / "docs" / "phase_validation"
OUT_JSON = PV / "rev2_rule3.json"
WORK_JSON = PV / "rev2_rule3_work.json"

SCHEMA = "phase_rule3/1"
WORK_SCHEMA = "phase_rule3_work/1"
SAMPLE_SEED = 3
N_DEFAULT = 600
MIN_N = 300  # fewer fresh flights than this: the bar is not evaluated (REJECT)
SAVE_EVERY = 50
GROUND_CONFIRM_S = 30
GRID_V = [150, 200, 300]
GRID_TREND = [1, 30, 60]
REF = (300, 1)
HIDDEN_WINDOW_S = 180
HIDDEN_DELTA_FT = 400.0
NEAR = 0.01
MIN_GAIN = 0.02
EPS = 1e-9
FLAGS = ("E", "M", "F", "L", "T", "R", "A")
BAR = {"E_MAX": 0.01, "TA_MAX": 0.01, "D_GAIN_MIN": 0.05, "M_F_RISE_MAX": 0.02, "L_RISE_MAX": 0.005}


def constants():
    return {
        "SAMPLE_SEED": SAMPLE_SEED, "GROUND_CONFIRM_S": GROUND_CONFIRM_S, "GRID_V": GRID_V, "GRID_TREND": GRID_TREND, "HIDDEN_WINDOW_S": HIDDEN_WINDOW_S,
        "HIDDEN_DELTA_FT": HIDDEN_DELTA_FT, "NEAR": NEAR, "MIN_GAIN": MIN_GAIN, "MIN_N": MIN_N, **{f"BAR_{k}": v for k, v in BAR.items()},
        "RULE2": r2.constants(),
    }


def say(msg=""):
    print(msg, flush=True)


# ---------------------------------------------------------------------------------------------- the measures
def extra_flags(phase, alt_f):
    """[R, A] of one flight (see the header)."""
    runs = ph.phase_segments(phase)
    hidden = 0
    for p, s, t in runs:
        if p == ph.CRUISE and (t - s) > HIDDEN_WINDOW_S:
            d = np.abs(alt_f[s + HIDDEN_WINDOW_S : t] - alt_f[s : t - HIDDEN_WINDOW_S])
            d = d[np.isfinite(d)]
            if d.size and float(d.max()) >= HIDDEN_DELTA_FT:
                hidden = 1
                break
    exit_ = 0
    for k in range(len(runs) - 1):
        if runs[k][0] == ph.TAXI and runs[k + 1][0] != ph.TAKEOFF:
            exit_ = 1
            break
    return hidden, exit_


def destination_offset(alt, alt_f, stopped, window):
    """For a flight that ends standing still: AltMSL at the end minus the field elevation of the first seconds, in ft. Else None.
    A value of H_CRUISE_MIN_FT or more means that height from the first field can never say 'low' at the place of the landing."""
    if not stopped or alt_f.size < 60:
        return None
    fe = float(ph._field_elevation(alt, window)[-1])
    end = alt_f[-60:]
    end = end[np.isfinite(end)]
    if not np.isfinite(fe) or not end.size:
        return None
    return float(np.median(end) - fe)


def measure_flight(alt, ias, vs, cfgs):
    """The record of one flight: its length, whether it ends standing still, the offset of its last stop and the flags for each config."""
    alt, ias, vs = (np.asarray(a, dtype=np.float64) for a in (alt, ias, vs))
    alt_f, ias_f = ph._ffill1d(alt), ph._ffill1d(ias)
    level = r2.level_mask(alt_f)
    stopped = pw.ends_stopped(alt_f, ias_f)
    cand = []
    for cfg in cfgs:
        p = ph.segment_phases(alt, ias, vs, cfg)
        e, m, f, late, trap, nb, sliv = r2.cell_flags(p, alt_f, ias_f, level, stopped)
        hidden, exit_ = extra_flags(p, alt_f)
        cand.append([e, m, f, late, trap, hidden, exit_, nb, sliv])
    return {
        "rows": int(alt.size), "stopped": int(stopped), "dest_ft": destination_offset(alt, alt_f, stopped, cfgs[0].field_window_s), "cand": cand,
    }


def aggregate(work, ids, labels):
    """One row for each candidate. Only the flights in `ids` are counted."""
    ids = list(ids)
    rows = []
    for j, lab in enumerate(labels):
        m = np.array([work[i]["cand"][j] for i in ids], dtype=np.int64).reshape(len(ids), 9)
        bad = int((m[:, :7].sum(axis=1) > 0).sum())
        ta = int(((m[:, 4] > 0) | (m[:, 6] > 0)).sum())
        rows.append(
            {
                **lab, "n_flights": len(ids), "bad": bad, "D": bad / len(ids) if ids else 0.0, "TA": ta,
                **{f: int(m[:, k].sum()) for k, f in enumerate(FLAGS)},
                "bands_mean": float(m[:, 7].mean()) if ids else 0.0, "slivers_mean": float(m[:, 8].mean()) if ids else 0.0,
            }
        )
    return rows


# ---------------------------------------------------------------------------------------------- Rule P3
def _cell(r):
    return (r["VSPD_LEVEL_FPM"], r["TREND_S"])


def choose3(cells):
    """`cells` = the rows of the nine revision 2 candidates (from aggregate()). Returns the chosen cell and the reasons."""
    by = {_cell(r): r for r in cells}
    if REF not in by:
        raise ValueError("the cell (300, 1) is not in the table")
    axes = [sorted({k[a] for k in by}) for a in range(2)]
    ref = by[REF]
    dmin = min(r["D"] for r in cells)
    near = [r for r in cells if r["D"] <= dmin + NEAR + EPS]

    def cost(r):
        k = _cell(r)
        return (sum(1 for a in range(2) if k[a] != REF[a]), sum(abs(axes[a].index(k[a]) - axes[a].index(REF[a])) for a in range(2)), k)

    pick = min(near, key=cost)
    notes = []
    if _cell(pick) == REF:
        notes.append(f"Cell (300, 1) has {ref['D']:.1%} bad flights, within 1 point of the best cell ({dmin:.1%}). The average of VSpd does not earn its place.")
    elif ref["D"] - pick["D"] < MIN_GAIN - EPS:
        notes.append(
            f"The nearest cell within 1 point of the best ({dmin:.1%}) is {_cell(pick)} with {pick['D']:.1%}; cell (300, 1) has {ref['D']:.1%}. "
            "The gain is under 2 points, so the cell (300, 1) stays."
        )
        pick = ref
    else:
        notes.append(
            f"Cell {_cell(pick)}: bad flights {pick['bad']} of {pick['n_flights']} ({pick['D']:.1%}) against {ref['bad']} ({ref['D']:.1%}) for (300, 1); "
            f"the best cell has {dmin:.1%}. Among the cells within 1 point of the best, this one is nearest to (300, 1)."
        )
    k = _cell(pick)
    return {"VSPD_LEVEL_FPM": k[0], "TREND_S": k[1], "notes": notes}


def apply_bar(now, new, n):
    """The five checks of the bar. now/new are rows of aggregate(). Returns the list of checks and the verdict."""
    if n < MIN_N:
        return [{"id": "N", "text": f"at least {MIN_N} fresh flights", "value": n, "limit": MIN_N, "ok": False}], "REJECT"
    pct = lambda x: x / n  # noqa: E731
    checks = [
        ("B1", "E: end of flight standing still, last band not TAXI: at most 1.0% of the flights", pct(new["E"]), BAR["E_MAX"], pct(new["E"]) <= BAR["E_MAX"] + EPS),
        ("B2", "T or A (a TAXI band in the air, or a TAXI exit without TAKEOFF): at most 1.0% of the flights", pct(new["TA"]), BAR["TA_MAX"], pct(new["TA"]) <= BAR["TA_MAX"] + EPS),
        ("B3", "D at least 5 points below D now", now["D"] - new["D"], BAR["D_GAIN_MIN"], (now["D"] - new["D"]) >= BAR["D_GAIN_MIN"] - EPS),
        ("B4a", "M not more than 2 points above now", pct(new["M"]) - pct(now["M"]), BAR["M_F_RISE_MAX"], (pct(new["M"]) - pct(now["M"])) <= BAR["M_F_RISE_MAX"] + EPS),
        ("B4b", "F not more than 2 points above now", pct(new["F"]) - pct(now["F"]), BAR["M_F_RISE_MAX"], (pct(new["F"]) - pct(now["F"])) <= BAR["M_F_RISE_MAX"] + EPS),
        ("B5", "L not more than 0.5 point above now", pct(new["L"]) - pct(now["L"]), BAR["L_RISE_MAX"], (pct(new["L"]) - pct(now["L"])) <= BAR["L_RISE_MAX"] + EPS),
    ]
    out = [{"id": i, "text": t, "value": float(v), "limit": float(lim), "ok": bool(ok)} for i, t, v, lim, ok in checks]
    return out, ("ACCEPT" if all(c["ok"] for c in out) else "REJECT")


def offset_summary(work, ids, h_cruise_min_ft):
    """How many flights end standing still, and how far above or below the first field. Shown, not used."""
    vals = np.array([work[i]["dest_ft"] for i in ids if work[i]["dest_ft"] is not None], dtype=np.float64)
    n_stop = int(vals.size)
    if not n_stop:
        return {"n_stopped_at_end": 0}
    return {
        "n_stopped_at_end": n_stop,
        "n_flights": len(list(ids)),
        "below_minus_300": int((vals < -300).sum()),
        "within_300": int((np.abs(vals) <= 300).sum()),
        "above_300_below_cruise_min": int(((vals > 300) & (vals < h_cruise_min_ft)).sum()),
        "at_or_above_cruise_min": int((vals >= h_cruise_min_ft).sum()),
        "h_cruise_min_ft": float(h_cruise_min_ft),
        "median_ft": float(np.median(vals)),
    }


# ---------------------------------------------------------------------------------------------- the run
def fresh_ids(dev, n_review, n, first_n=pw.N_DEFAULT, second_n=r2.N_DEFAULT, seed=SAMPLE_SEED):
    """n DEV flights that are not in the sample of Rule P (first_n flights, with the review flights) and not in the sample of Rule P2 (second_n flights)."""
    dev = sorted(int(i) for i in dev)
    used = set(pw.sample_ids(dev, n_review, first_n, seed=pw.SAMPLE_SEED)) | set(r2.fresh_ids(dev, n_review, second_n, first_n=first_n))
    rest = [i for i in dev if i not in used]
    k = max(0, min(int(n), len(rest)))
    if not k:
        return []
    return sorted(int(i) for i in np.random.default_rng(seed).choice(np.array(rest), size=k, replace=False))


def _sig(payload) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def load_work(path, sig):
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return {}
    if not isinstance(d, dict) or d.get("schema") != WORK_SCHEMA or d.get("sig") != sig or not isinstance(d.get("flights"), dict):
        return {}
    return {int(k): v for k, v in d["flights"].items()}


def save_work(path, sig, work):
    st.write_json_atomic(path, {"schema": WORK_SCHEMA, "sig": sig, "flights": {str(k): v for k, v in work.items()}})


def make_candidates(thresholds):
    """[(label, PhaseConfig)]. Index 0 is the values now (revision 1). Then the nine cells of revision 2, in the order of GRID_V x GRID_TREND."""
    base = {k: thresholds[k] for k in ph.THRESHOLD_KEYS}
    out = [({"cand": "now", "LOGIC_REV": 1, "VSPD_LEVEL_FPM": base["VSPD_LEVEL_FPM"], "TREND_S": 1}, ph.PhaseConfig.from_thresholds(base))]
    for v in GRID_V:
        for tr in GRID_TREND:
            d = {**base, "LOGIC_REV": 2, "GROUND_CONFIRM_S": GROUND_CONFIRM_S, "TREND_S": tr, "VSPD_LEVEL_FPM": v}
            out.append(({"cand": "rev2", "LOGIC_REV": 2, "VSPD_LEVEL_FPM": v, "TREND_S": tr}, ph.PhaseConfig.from_thresholds(d)))
    return out


def flag_string(rec):
    return "".join(f if v else "." for f, v in zip(FLAGS, rec[:7]))


def fmt_table(rows, pick):
    L = ["   candidate           bad flights        E     M     F     L     T     R     A   bands/flight"]
    for j, r in enumerate(rows):
        if j == 0:
            name, tag = "now (revision 1)", "*"
        else:
            name = f"rev 2  V {r['VSPD_LEVEL_FPM']:>3d}  avg {r['TREND_S']:>2d}"
            tag = ">" if (r["VSPD_LEVEL_FPM"], r["TREND_S"]) == pick else " "
        L.append(f" {tag} {name:<18s} {r['bad']:>5d} {r['D']:>7.1%}   " + "  ".join(f"{r[f]:>4d}" for f in FLAGS) + f"   {r['bands_mean']:>6.1f}")
    L.append("   * = the values now.  > = the cell that Rule P3 chooses.")
    return "\n".join(L)


def run(*, n=N_DEFAULT, first_n=pw.N_DEFAULT, second_n=r2.N_DEFAULT, cache_dir=None, header_path=None, splits_path=None, channels_path=None, config_path=None, constants_path=None, out_path=None, work_path=None, log=say):
    n_review, _, _ = mp.load_review_constants(constants_path)
    config_path = Path(config_path or ph.DEFAULT_CONFIG)
    doc = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    th = doc["thresholds"]
    if int(th.get("LOGIC_REV", 1)) != 1:
        raise Stop("configs/phases.yaml is logic revision 2 already. Rule P3 compares revision 2 with revision 1.")
    cands = make_candidates(th)
    labels, cfgs = [c[0] for c in cands], [c[1] for c in cands]

    store = ng.NgafidStore(cache_dir, header_path, splits_path, channels_path)
    if set(store.dev) & store.holdout:
        raise Stop("a HOLDOUT flight is in the DEV list")
    review = mp.select_flights(sorted(int(i) for i in store.dev), n_review)
    fresh = fresh_ids(store.dev, n_review, n, first_n, second_n)
    if not fresh:
        raise Stop("no fresh DEV flights are left after the samples of Rule P and Rule P2")
    if (set(fresh) | set(review)) & store.holdout:
        raise Stop("a HOLDOUT flight is in the sample")
    if set(fresh) & set(review):
        raise Stop("a review flight is in the fresh sample")
    ids = fresh + review
    cols = [store.channels.index(c) for c in ph.COLUMNS]
    sig = _sig(
        {
            "const": constants(), "thresholds": th, "fresh": fresh, "review": review, "n_review": n_review, "first_n": first_n, "second_n": second_n,
            "phases_py": st.sha256_file(Path(ph.__file__)), "script": st.sha256_file(Path(__file__)), "rule2_py": st.sha256_file(Path(r2.__file__)),
        }
    )
    work_path = Path(work_path or WORK_JSON)
    work = load_work(work_path, sig)
    todo = [i for i in ids if i not in work]
    log(f"Rule P3. {len(fresh)} fresh DEV flights (not in the samples of Rule P and Rule P2) and the {n_review} review flights (shown, not used). HOLDOUT flights are not opened.")
    log(f"Candidates: the values now (revision 1) and revision 2 with GROUND_CONFIRM_S {GROUND_CONFIRM_S}, VSPD_LEVEL_FPM {GRID_V} x TREND_S {GRID_TREND} = {len(cands) - 1} cells.")
    if work:
        log(f"Resuming: {len(work)} flights are done, {len(todo)} are left.")
    for k, mi in enumerate(todo, 1):
        fl = store.load(mi)
        alt, ias, vs = (np.where(fl.nan_mask[:, c], np.nan, fl.x[:, c]) for c in cols)
        work[mi] = measure_flight(alt, ias, vs, cfgs)
        if k % SAVE_EVERY == 0 or k == len(todo):
            save_work(work_path, sig, work)
        if k % 100 == 0 and k != len(todo):
            log(f"  {len(ids) - len(todo) + k} of {len(ids)} flights measured")
    if not todo and not work_path.is_file():
        save_work(work_path, sig, work)

    rows = aggregate(work, fresh, labels)
    chosen = choose3(rows[1:])
    pick = (chosen["VSPD_LEVEL_FPM"], chosen["TREND_S"])
    j_new = 1 + [(v, tr) for v in GRID_V for tr in GRID_TREND].index(pick)
    bar, verdict = apply_bar(rows[0], rows[j_new], len(fresh))
    rev = []
    for k, mi in enumerate(review, 1):
        rec = work[mi]
        rev.append({"k": k, "master_index": mi, "rows": rec["rows"], "stops_at_end": bool(rec["stopped"]), "now": rec["cand"][0], "chosen": rec["cand"][j_new]})
    offsets = offset_summary(work, fresh, float(th["H_CRUISE_MIN_FT"]))
    out = {
        "schema": SCHEMA,
        "config_sha256": st.sha256_file(config_path),
        "phases_py_sha256": st.sha256_file(Path(ph.__file__)),
        "script_sha256": st.sha256_file(Path(__file__)),
        "rule2_py_sha256": st.sha256_file(Path(r2.__file__)),
        "base": {k: th[k] for k in ph.THRESHOLD_KEYS},
        "grid": {"VSPD_LEVEL_FPM": GRID_V, "TREND_S": GRID_TREND, "GROUND_CONFIRM_S": GROUND_CONFIRM_S},
        "constants": constants(),
        "sample": {"n": len(fresh), "n_review": n_review, "seed": SAMPLE_SEED, "rule_p_first_n": first_n, "rule_p2_n": second_n, "ids": fresh, "review_ids": review},
        "table": rows,
        "chosen": chosen,
        "bar": bar,
        "verdict": verdict,
        "review_flights": rev,
        "destination_offsets": offsets,
    }
    st.write_json_atomic(out_path or OUT_JSON, out)

    log("")
    log(fmt_table(rows, pick))
    log("")
    log("bad flights: flights with at least one of the seven defects.")
    log("  E end: stands still at the end, last band is not TAXI.   M level: 120 s or more of level flight inside a CLIMB, DESCENT or APPROACH_LANDING band.")
    log(f"  F flicker: {r2.FLICKER_COUNT} or more bands under {r2.SHORT_BAND_S} s (not TAXI, TAKEOFF) starting within {r2.FLICKER_SPAN_S} s.   L late: a TAXI band with {r2.LATE_BAND_S} s or more at IAS {r2.LATE_IAS_KT:g} kt or more.")
    log(f"  T trap: a TAXI band after the start in which AltMSL moves more than {r2.TRAP_FT:g} ft.   R hidden: a CRUISE band with a change of {HIDDEN_DELTA_FT:g} ft or more within {HIDDEN_WINDOW_S} s.")
    log("  A exit: a TAXI band that is not the last band and is not followed by TAKEOFF.")
    log("")
    log("The 20 review flights (shown, not used). Defects now -> defects with the chosen cell:")
    for r in rev:
        log(f"  {r['k']:02d} {r['master_index']:>6d}   {flag_string(r['now'])} -> {flag_string(r['chosen'])}   bands {r['now'][7]:>3d} -> {r['chosen'][7]:>3d}")
    nb_now = sum(1 for r in rev if any(r["now"][:7]))
    nb_new = sum(1 for r in rev if any(r["chosen"][:7]))
    log(f"  flights with a defect: {nb_now} of {len(rev)} now, {nb_new} of {len(rev)} with the chosen cell")
    log("")
    if offsets.get("n_stopped_at_end"):
        o = offsets
        log(f"Flights that end standing still: {o['n_stopped_at_end']} of {o['n_flights']}. Where they stop, relative to the first field (shown, not used):")
        log(f"  more than 300 ft below: {o['below_minus_300']}   within 300 ft: {o['within_300']}   300 ft to {o['h_cruise_min_ft']:g} ft above: {o['above_300_below_cruise_min']}   {o['h_cruise_min_ft']:g} ft or more above: {o['at_or_above_cruise_min']}   (median {o['median_ft']:+.0f} ft)")
        log("  A stop of H_CRUISE_MIN_FT or more above the first field is a landing where the height from the first field can never say 'low' (BACKLOG).")
        log("")
    log("Rule P3:")
    for s in chosen["notes"]:
        log(f"  {s}")
    log("The bar (all must hold):")
    for c in bar:
        log(f"  {c['id']:<4s} {'ok  ' if c['ok'] else 'FAIL'} {c['text']}   value {c['value']:+.3f}, limit {c['limit']:.3f}")
    log(f"Verdict: {verdict}" + (f" with VSPD_LEVEL_FPM {pick[0]} and TREND_S {pick[1]}." if verdict == "ACCEPT" else ". Nothing changes."))
    log(f"Written: {out_path or OUT_JSON}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=N_DEFAULT, help="number of fresh DEV flights to measure (the 20 review flights are measured too, for the report)")
    a = ap.parse_args()
    try:
        run(n=a.n)
    except (Stop, ValueError, KeyError, FileNotFoundError) as e:
        print(f"STOP: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
