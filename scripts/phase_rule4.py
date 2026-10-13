"""Rule P4. Does logic revision 3 of the phase machine fix what Rule P3 rejected, and does it hold on other flights?

Where this comes from. Rule P3 (DEC-22) rejected logic revision 2 on 600 fresh DEV flights: 8.2 % of the flights had a TAXI band in the air or a TAXI exit without
TAKEOFF (the bar allowed 1.0 %), and flag L rose from 0.3 % to 4.0 % (the bar allowed +0.5 point). The read-only diagnosis (scripts/phase_diag3.py, same 600 flights)
showed three groups among the 69 suspect TAXI bands:
  1. Stops that follow a descent: 46 of the 69 bands follow APPROACH_LANDING and 41 are followed by CLIMB. That is the shape of a stop at another field and a take-off from
     there: at a field about 300 ft or more above the first one, heights measured from the first field do not allow TAKEOFF, so the take-off roll would stay inside TAXI
     (flag L) and the exit would have no TAKEOFF (flag A). The 69 bands were not checked one by one.
  2. Slow IAS in level flight 2200 to 3800 ft above the first field (case files 3989, 4832, 6098, 4607, 7044, 16833), which revision 2 calls TAXI because it has no height check.
  3. Broken records (IAS 0 in more than half of the rows of 24 flights, no altitude at the start of 2). Not treated.
After that result the user answered "go" (2026-10-14, about 00:23 IST) to a plan for a new rule (DEC-23) that treats groups 1 and 2, with the bar written first and a new draw of
DEV flights. This file is that rule. It is written before it runs on the data. The bar below is fixed here. It is not changed after the result (R8).

Logic revision 3 (data/phases.py, header) is revision 2 with two changes: (d) the cap, TAXI needs h < H_CRUISE_MIN_FT; (e) the reference, after a landing (a TAXI that follows
DESCENT or APPROACH_LANDING, held for GROUND_CONFIRM_S seconds) the field elevation is the altitude of that stop. H_CRUISE_MIN_FT is 700 ft in configs/phases.yaml (DEC-19).

    python scripts/phase_rule4.py [--n 600]    measure, choose, apply the bar, write docs/phase_validation/rev3_rule4.json. Changes no config and no PLAN file.

Flights. DEV flights that are not in the sample of Rule P (600, with the 20 review flights), not in the sample of Rule P2 (600, seed 2) and not in the sample of Rule P3
(600, seed 3). numpy.random.default_rng(4).choice over the sorted ids that are left. The work is saved every 50 flights in docs/phase_validation/rev3_rule4_work.json.
If the run stops, run it again: it resumes. The 20 review flights are measured too, only to be shown. A HOLDOUT flight is never opened (R14).

Candidates. "now" = the values of configs/phases.yaml, logic revision 1. "rev 2 (150, 30)" = the cell that Rule P3 chose and the bar rejected: it is in the table for comparison and
is never chosen. Then logic revision 3 with GROUND_CONFIRM_S 30 (twice CONFIRM_S 15; fixed, not tuned) and every pair VSPD_LEVEL_FPM in {150, 200, 300} x TREND_S in {1, 30, 60}.
The other values stay as they are (H_CRUISE_MIN_FT 700 is also the cap of revision 3; it is not tuned).

A flight is BAD if it has at least one defect of these six: E, M, F, L, T and A. The definitions are those of Rule P3 (scripts/phase_rule3.py, DEC-21), word for word:
  E  end      The aircraft stands still at the end (median IAS of the last 60 s under 5 kt and AltMSL range under 30 ft) and the last band is not TAXI.
  M  level    A CLIMB, DESCENT or APPROACH_LANDING band holds 120 s or more of level flight in one piece (AltMSL range over t-60 s to t+60 s at most 200 ft).
  F  flicker  8 or more bands of under 60 s, not TAXI and not TAKEOFF, whose starts lie within 300 s of each other.
  L  late     A TAXI band holds 15 s or more at IAS 60 kt or more.
  T  trap     A TAXI band after the start in which AltMSL moves by more than 300 ft (a false TAXI in the air).
  A  exit     A TAXI band that is not the last band and is not followed by TAKEOFF.
The seventh flag of Rule P3, R (a CRUISE band in which AltMSL changes by 400 ft or more within 180 s), is measured and shown but NOT counted in D: DEC-22 found that 400 ft in
180 s is below what "level" means in Table P2-A (300 ft/min), so R mostly counts the width of the level band. This makes B3 harder, not easier.
The limits of E, M, F, L, T, A were chosen while looking at the 20 plots of round 1 and round 2 and at the 600 flights of Rule P3. This is a disclosed choice.

Choice among the nine revision 3 cells: the same rule as Rule P3 (scripts/phase_rule3.py, choose3). NEAR = 1 point, MIN_GAIN = 2 points; D is the share of BAD flights.
  1. Dmin = the smallest D of the nine cells. Take the cells with D at most Dmin + NEAR.
  2. Among them take the cell that is nearest to (300, 1): the fewest changed values, then the fewest grid steps, then the smaller (VSPD_LEVEL_FPM, TREND_S).
  3. If it is not (300, 1), its D must be at least MIN_GAIN below the D of (300, 1). If it is not, take (300, 1).

The bar. Revision 3 with the chosen cell is ACCEPTED only if all five hold, on the fresh flights. Else it is REJECTED and nothing changes. It is the bar of Rule P3.
  B1  E: at most 1.0 % of the flights.
  B2  T or A: at most 1.0 % of the flights.
  B3  D at least 5 points below D now.
  B4  M and F: each at most 2 points above now.
  B5  L: at most 0.5 point above now.

Shown, not used: R; the flights in which the reference of revision 3 moves and how far; where the flights that end standing still stop relative to the first field, and which of
them are E flights (a stop at H_CRUISE_MIN_FT or more above the reference is not TAXI under the cap: a known limit).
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
from scripts import phase_rule3 as r3  # noqa: E402
from scripts import phase_whatif as pw  # noqa: E402

Stop = mp.Stop

PV = ROOT / "docs" / "phase_validation"
OUT_JSON = PV / "rev3_rule4.json"
WORK_JSON = PV / "rev3_rule4_work.json"

SCHEMA = "phase_rule4/1"
WORK_SCHEMA = "phase_rule4_work/1"
SAMPLE_SEED = 4
N_DEFAULT = 600
MIN_N = 300  # fewer fresh flights than this: the bar is not evaluated (REJECT)
SAVE_EVERY = 50
GROUND_CONFIRM_S = 30
GRID_V = [150, 200, 300]
GRID_TREND = [1, 30, 60]
REF = (300, 1)
REV2_CELL = (150, 30)  # the cell of Rule P3, shown for comparison, never chosen
NEAR = 0.01
MIN_GAIN = 0.02
EPS = 1e-9
FLAGS = ("E", "M", "F", "L", "T", "R", "A")  # the record keeps this order (as in Rule P3)
D_FLAGS = ("E", "M", "F", "L", "T", "A")  # R is not counted in D
SHIFT_SHOWN_FT = 300.0
BAR = dict(r3.BAR)  # the bar of Rule P3, B1 to B5


def constants():
    return {
        "SAMPLE_SEED": SAMPLE_SEED, "GROUND_CONFIRM_S": GROUND_CONFIRM_S, "GRID_V": GRID_V, "GRID_TREND": GRID_TREND, "REF": list(REF), "REV2_CELL": list(REV2_CELL),
        "NEAR": NEAR, "MIN_GAIN": MIN_GAIN, "MIN_N": MIN_N, "D_FLAGS": list(D_FLAGS), "SHIFT_SHOWN_FT": SHIFT_SHOWN_FT, **{f"BAR_{k}": v for k, v in BAR.items()},
        "RULE2": r2.constants(), "RULE3": {"HIDDEN_WINDOW_S": r3.HIDDEN_WINDOW_S, "HIDDEN_DELTA_FT": r3.HIDDEN_DELTA_FT, "SAMPLE_SEED": r3.SAMPLE_SEED},
    }


def say(msg=""):
    print(msg, flush=True)


# ---------------------------------------------------------------------------------------------- the measures
def reference_shift(ref, window):
    """(moved, shift_ft): the largest distance, in ft, between the reference of any second from `window` on and the reference of the second window-1
    (the field of the first FIELD_WINDOW_S seconds). moved = 1 if it is not zero. Missing values are skipped."""
    ref = np.asarray(ref, dtype=np.float64)
    if ref.size <= window or window < 1:
        return 0, 0.0
    d = np.abs(ref[window:] - ref[window - 1])
    d = d[np.isfinite(d)]
    shift = float(d.max()) if d.size else 0.0
    return int(shift > 0.0), round(shift, 1)


def measure_flight(alt, ias, vs, cfgs):
    """The record of one flight: its length, whether it ends standing still, the offset of its last stop and, for each config, the flags
    [E, M, F, L, T, R, A, bands, slivers, moved, shift_ft]."""
    alt, ias, vs = (np.asarray(a, dtype=np.float64) for a in (alt, ias, vs))
    alt_f, ias_f = ph._ffill1d(alt), ph._ffill1d(ias)
    level = r2.level_mask(alt_f)
    stopped = pw.ends_stopped(alt_f, ias_f)
    cand = []
    for cfg in cfgs:
        p, ref = ph.segment_phases_with_reference(alt, ias, vs, cfg)
        e, m, f, late, trap, nb, sliv = r2.cell_flags(p, alt_f, ias_f, level, stopped)
        hidden, exit_ = r3.extra_flags(p, alt_f)
        moved, shift = reference_shift(ref, cfg.field_window_s) if cfg.logic_rev == 3 else (0, 0.0)
        cand.append([e, m, f, late, trap, hidden, exit_, nb, sliv, moved, shift])
    return {
        "rows": int(alt.size), "stopped": int(stopped), "dest_ft": r3.destination_offset(alt, alt_f, stopped, cfgs[0].field_window_s), "cand": cand,
    }


def aggregate(work, ids, labels):
    """One row for each candidate. Only the flights in `ids` are counted. D counts the flights with at least one of E, M, F, L, T, A (not R)."""
    ids = list(ids)
    d_cols = [FLAGS.index(f) for f in D_FLAGS]
    rows = []
    for j, lab in enumerate(labels):
        m = np.array([work[i]["cand"][j] for i in ids], dtype=np.float64).reshape(len(ids), 11)
        bad = int((m[:, d_cols].sum(axis=1) > 0).sum())
        ta = int(((m[:, 4] > 0) | (m[:, 6] > 0)).sum())
        rows.append(
            {
                **lab, "n_flights": len(ids), "bad": bad, "D": bad / len(ids) if ids else 0.0, "TA": ta,
                **{f: int(m[:, k].sum()) for k, f in enumerate(FLAGS)},
                "bands_mean": float(m[:, 7].mean()) if ids else 0.0, "slivers_mean": float(m[:, 8].mean()) if ids else 0.0,
                "moved": int(m[:, 9].sum()), "moved_300": int((m[:, 10] >= SHIFT_SHOWN_FT).sum()), "shift_max_ft": float(m[:, 10].max()) if ids else 0.0,
            }
        )
    return rows


def e_above_cap(work, ids, j, cap_ft):
    """Among the flights that have flag E for candidate j: how many end standing still at cap_ft or more above the first field (a known limit of the cap)."""
    e_ids = [i for i in ids if work[i]["cand"][j][0]]
    high = [i for i in e_ids if work[i]["dest_ft"] is not None and work[i]["dest_ft"] >= cap_ft]
    return len(e_ids), len(high)


# ---------------------------------------------------------------------------------------------- the run
def fresh_ids(dev, n_review, n, first_n=pw.N_DEFAULT, second_n=r2.N_DEFAULT, third_n=r3.N_DEFAULT, seed=SAMPLE_SEED):
    """n DEV flights that are not in the sample of Rule P (first_n flights, with the review flights), not in the sample of Rule P2 (second_n) and not in the sample of Rule P3 (third_n)."""
    dev = sorted(int(i) for i in dev)
    used = set(pw.sample_ids(dev, n_review, first_n, seed=pw.SAMPLE_SEED)) | set(r2.fresh_ids(dev, n_review, second_n, first_n=first_n))
    used |= set(r3.fresh_ids(dev, n_review, third_n, first_n, second_n))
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
    """[(label, PhaseConfig)]. Index 0 is the values now (revision 1). Index 1 is revision 2 at the cell of Rule P3. Then the nine cells of revision 3, in the order of GRID_V x GRID_TREND."""
    base = {k: thresholds[k] for k in ph.THRESHOLD_KEYS}
    out = [({"cand": "now", "LOGIC_REV": 1, "VSPD_LEVEL_FPM": base["VSPD_LEVEL_FPM"], "TREND_S": 1}, ph.PhaseConfig.from_thresholds(base))]
    d2 = {**base, "LOGIC_REV": 2, "GROUND_CONFIRM_S": GROUND_CONFIRM_S, "TREND_S": REV2_CELL[1], "VSPD_LEVEL_FPM": REV2_CELL[0]}
    out.append(({"cand": "rev2", "LOGIC_REV": 2, "VSPD_LEVEL_FPM": REV2_CELL[0], "TREND_S": REV2_CELL[1]}, ph.PhaseConfig.from_thresholds(d2)))
    for v in GRID_V:
        for tr in GRID_TREND:
            d = {**base, "LOGIC_REV": 3, "GROUND_CONFIRM_S": GROUND_CONFIRM_S, "TREND_S": tr, "VSPD_LEVEL_FPM": v}
            out.append(({"cand": "rev3", "LOGIC_REV": 3, "VSPD_LEVEL_FPM": v, "TREND_S": tr}, ph.PhaseConfig.from_thresholds(d)))
    return out


def flag_string(rec):
    return "".join(f if (v and f in D_FLAGS) else ("r" if (v and f == "R") else ".") for f, v in zip(FLAGS, rec[:7]))


def fmt_table(rows, pick):
    L = ["   candidate                bad flights        E     M     F     L     T     A  |    R   bands/flight"]
    for j, r in enumerate(rows):
        if j == 0:
            name, tag = "now (revision 1)", "*"
        elif j == 1:
            name, tag = f"rev 2  V {r['VSPD_LEVEL_FPM']:>3d}  avg {r['TREND_S']:>2d}", "r"
        else:
            name = f"rev 3  V {r['VSPD_LEVEL_FPM']:>3d}  avg {r['TREND_S']:>2d}"
            tag = ">" if (r["VSPD_LEVEL_FPM"], r["TREND_S"]) == pick else " "
        L.append(f" {tag} {name:<22s} {r['bad']:>5d} {r['D']:>7.1%}   " + "  ".join(f"{r[f]:>4d}" for f in ("E", "M", "F", "L", "T", "A")) + f"  | {r['R']:>4d}   {r['bands_mean']:>6.1f}")
    L.append("   * = the values now.  r = revision 2 at the cell of Rule P3 (rejected; shown for comparison, never chosen).  > = the cell that Rule P4 chooses.")
    return "\n".join(L)


def run(*, n=N_DEFAULT, first_n=pw.N_DEFAULT, second_n=r2.N_DEFAULT, third_n=r3.N_DEFAULT, cache_dir=None, header_path=None, splits_path=None, channels_path=None, config_path=None, constants_path=None, out_path=None, work_path=None, log=say):
    n_review, _, _ = mp.load_review_constants(constants_path)
    config_path = Path(config_path or ph.DEFAULT_CONFIG)
    doc = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    th = doc["thresholds"]
    if int(th.get("LOGIC_REV", 1)) != 1:
        raise Stop("configs/phases.yaml is not logic revision 1. Rule P4 compares revision 3 with revision 1.")
    cands = make_candidates(th)
    labels, cfgs = [c[0] for c in cands], [c[1] for c in cands]

    store = ng.NgafidStore(cache_dir, header_path, splits_path, channels_path)
    if set(store.dev) & store.holdout:
        raise Stop("a HOLDOUT flight is in the DEV list")
    review = mp.select_flights(sorted(int(i) for i in store.dev), n_review)
    fresh = fresh_ids(store.dev, n_review, n, first_n, second_n, third_n)
    if not fresh:
        raise Stop("no fresh DEV flights are left after the samples of Rule P, Rule P2 and Rule P3")
    if (set(fresh) | set(review)) & store.holdout:
        raise Stop("a HOLDOUT flight is in the sample")
    if set(fresh) & set(review):
        raise Stop("a review flight is in the fresh sample")
    ids = fresh + review
    cols = [store.channels.index(c) for c in ph.COLUMNS]
    sig = _sig(
        {
            "const": constants(), "thresholds": th, "fresh": fresh, "review": review, "n_review": n_review, "first_n": first_n, "second_n": second_n, "third_n": third_n,
            "phases_py": st.sha256_file(Path(ph.__file__)), "script": st.sha256_file(Path(__file__)), "rule2_py": st.sha256_file(Path(r2.__file__)),
            "rule3_py": st.sha256_file(Path(r3.__file__)),
        }
    )
    work_path = Path(work_path or WORK_JSON)
    work = load_work(work_path, sig)
    todo = [i for i in ids if i not in work]
    log(f"Rule P4. {len(fresh)} fresh DEV flights (not in the samples of Rule P, Rule P2 and Rule P3) and the {n_review} review flights (shown, not used). HOLDOUT flights are not opened.")
    log(f"Candidates: the values now (revision 1), revision 2 at the cell of Rule P3 {REV2_CELL} (comparison only), and revision 3 with GROUND_CONFIRM_S {GROUND_CONFIRM_S}, "
        f"VSPD_LEVEL_FPM {GRID_V} x TREND_S {GRID_TREND} = {len(cands) - 2} cells.")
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
    chosen = r3.choose3(rows[2:])
    pick = (chosen["VSPD_LEVEL_FPM"], chosen["TREND_S"])
    j_new = 2 + [(v, tr) for v in GRID_V for tr in GRID_TREND].index(pick)
    bar, verdict = r3.apply_bar(rows[0], rows[j_new], len(fresh))
    rev = []
    for k, mi in enumerate(review, 1):
        rec = work[mi]
        rev.append({"k": k, "master_index": mi, "rows": rec["rows"], "stops_at_end": bool(rec["stopped"]), "now": rec["cand"][0], "chosen": rec["cand"][j_new]})
    cap = float(th["H_CRUISE_MIN_FT"])
    offsets = r3.offset_summary(work, fresh, cap)
    n_e, n_e_high = e_above_cap(work, fresh, j_new, cap)
    out = {
        "schema": SCHEMA,
        "config_sha256": st.sha256_file(config_path),
        "phases_py_sha256": st.sha256_file(Path(ph.__file__)),
        "script_sha256": st.sha256_file(Path(__file__)),
        "rule2_py_sha256": st.sha256_file(Path(r2.__file__)),
        "rule3_py_sha256": st.sha256_file(Path(r3.__file__)),
        "base": {k: th[k] for k in ph.THRESHOLD_KEYS},
        "grid": {"VSPD_LEVEL_FPM": GRID_V, "TREND_S": GRID_TREND, "GROUND_CONFIRM_S": GROUND_CONFIRM_S},
        "constants": constants(),
        "sample": {
            "n": len(fresh), "n_review": n_review, "seed": SAMPLE_SEED, "rule_p_first_n": first_n, "rule_p2_n": second_n, "rule_p3_n": third_n, "ids": fresh, "review_ids": review,
        },
        "table": rows,
        "chosen": chosen,
        "bar": bar,
        "verdict": verdict,
        "review_flights": rev,
        "destination_offsets": offsets,
        "e_flights_of_chosen": {"n_e": n_e, "n_e_at_or_above_cap_from_first_field": n_e_high, "cap_ft": cap},
    }
    st.write_json_atomic(out_path or OUT_JSON, out)

    log("")
    log(fmt_table(rows, pick))
    log("")
    log("bad flights: flights with at least one of the six defects E, M, F, L, T, A. R is shown and not counted.")
    log("  E end: stands still at the end, last band is not TAXI.   M level: 120 s or more of level flight inside a CLIMB, DESCENT or APPROACH_LANDING band.")
    log(f"  F flicker: {r2.FLICKER_COUNT} or more bands under {r2.SHORT_BAND_S} s (not TAXI, TAKEOFF) starting within {r2.FLICKER_SPAN_S} s.   L late: a TAXI band with {r2.LATE_BAND_S} s or more at IAS {r2.LATE_IAS_KT:g} kt or more.")
    log(f"  T trap: a TAXI band after the start in which AltMSL moves more than {r2.TRAP_FT:g} ft.   A exit: a TAXI band that is not the last band and is not followed by TAKEOFF.")
    log(f"  R hidden (not counted): a CRUISE band with a change of {r3.HIDDEN_DELTA_FT:g} ft or more within {r3.HIDDEN_WINDOW_S} s.")
    log("")
    s = rows[j_new]
    log(f"The reference of revision 3 with the chosen cell, in the {len(fresh)} fresh flights (shown, not used): it moves in {s['moved']} flights, by {SHIFT_SHOWN_FT:g} ft or more in {s['moved_300']}; the largest move is {s['shift_max_ft']:.0f} ft.")
    log(f"  E flights with the chosen cell: {n_e}. Of them {n_e_high} end {cap:g} ft or more above the first field (a stop at the cap or above it is not TAXI: a known limit).")
    log("")
    log("The 20 review flights (shown, not used). Defects now -> defects with the chosen cell (capital = counted, r = R, not counted):")
    for r in rev:
        log(f"  {r['k']:02d} {r['master_index']:>6d}   {flag_string(r['now'])} -> {flag_string(r['chosen'])}   bands {r['now'][7]:>3d} -> {r['chosen'][7]:>3d}")
    nb_now = sum(1 for r in rev if any(r["now"][FLAGS.index(f)] for f in D_FLAGS))
    nb_new = sum(1 for r in rev if any(r["chosen"][FLAGS.index(f)] for f in D_FLAGS))
    log(f"  flights with a counted defect: {nb_now} of {len(rev)} now, {nb_new} of {len(rev)} with the chosen cell")
    log("")
    if offsets.get("n_stopped_at_end"):
        o = offsets
        log(f"Flights that end standing still: {o['n_stopped_at_end']} of {o['n_flights']}. Where they stop, relative to the first field (shown, not used):")
        log(f"  more than 300 ft below: {o['below_minus_300']}   within 300 ft: {o['within_300']}   300 ft to {o['h_cruise_min_ft']:g} ft above: {o['above_300_below_cruise_min']}   {o['h_cruise_min_ft']:g} ft or more above: {o['at_or_above_cruise_min']}   (median {o['median_ft']:+.0f} ft)")
        log("")
    log("Rule P4:")
    for line in chosen["notes"]:
        log(f"  {line}")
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
