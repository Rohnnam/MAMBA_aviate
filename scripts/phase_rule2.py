"""FB2.1, second selection rule (Rule P2). Which phase thresholds give the fewest bad flights? PLAN FB2.1 and 5.5.

Where this comes from. Review round 1 failed G2.5. Rule P (scripts/phase_whatif.py, result in docs/phase_validation/fb2_1_whatif.json) looked at two values
(CONFIRM_S and H_TAXI_MAX_FT) and proposed no change. The diagnosis scripts then showed two blind spots of Rule P:
  - its late-TAXI measure added up the seconds of all TAXI bands of a flight, so a pattern flight with several short stops
    counted as a late takeoff;
  - round 1 showed level flight that stays labelled CLIMB, DESCENT or APPROACH_LANDING, and H_CRUISE_MIN_FT (PLAN 4.4 allows
    a change of it) was not in its grid.
Rule P2 is written before it runs on the data. It is a new rule. Rule P and its result stay recorded as they are.
It does not use the 20 review flights to choose. It uses fresh DEV flights that neither Rule P nor the diagnosis used.
The five defect types below are the ones seen on the 20 plots of round 1. Their limits were chosen while looking at those plots.
This is a disclosed choice (it is also written in the decision record).

    python scripts/phase_rule2.py [--n 600]   measure, propose, write docs/phase_validation/fb2_1_rule2.json. Changes no config.
    python scripts/phase_rule2.py --apply     write configs/phases.yaml (round 2) and a decision record in docs/decisions.md.
                                              It needs a failed round 1 (result.json with G2.5 = FAIL) and the file above.

Only values change: CONFIRM_S, H_TAXI_MAX_FT and H_CRUISE_MIN_FT. Not Table P2-A, not D6, not the other four values.

Flights. FRESH flights: DEV flights that are not in the sample of Rule P (its 600 flights, which include the 20 review flights).
numpy.random.default_rng(2).choice over the sorted ids that are left, n flights. A HOLDOUT flight is never opened (R14).
The 20 review flights are measured too, but only to be shown. They are not in the table and not in the choice.
The work is saved every 50 flights in docs/phase_validation/fb2_1_rule2_work.json. If the run stops, run it again: it resumes.

A flight is BAD if it has at least one defect of these five. For each flight and each candidate (CONFIRM_S, H_TAXI_MAX_FT, H_CRUISE_MIN_FT)
the phases come from data/phases.py (the code that the batches use).
  E  end    The aircraft stands still at the end (median IAS of the last 60 s under 5 kt and AltMSL range under 30 ft) and the last
            band is not TAXI.
  M  level  A CLIMB, DESCENT or APPROACH_LANDING band holds 120 s or more of level flight in one piece. Level flight at second t:
            the AltMSL range over t-60 s to t+60 s is 200 ft or less. (This does not depend on the candidate.)
  F  flicker 8 or more bands of under 60 s, not TAXI and not TAKEOFF, whose starts lie within 300 s of each other.
  L  late   A TAXI band holds 15 s or more at IAS 60 kt or more (the takeoff is labelled too late; the count is per band).
  T  trap   A TAXI band that is not the first band, in which AltMSL moves by more than 300 ft (a false TAXI in the air; only TAKEOFF
            can follow TAXI, so it cannot be left). This is the danger of a large H_TAXI_MAX_FT.

Rule P2 (the share of bad flights of a candidate is its D; NEAR = 1 point, MIN_GAIN = 2 points)
  1. Let Dmin be the smallest D over all candidates.
  2. Take the candidates with D at most Dmin + NEAR. Among them take the one that changes the fewest of the three values from the
     values now. If still tied: the smallest total number of grid steps away from the values now, then the smaller
     (CONFIRM_S, H_TAXI_MAX_FT, H_CRUISE_MIN_FT) in that order.
  3. If the values now are among the candidates of step 2, nothing changes. Otherwise the chosen candidate must have a D that is at
     least MIN_GAIN below the D of the values now. If it has not, nothing changes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import warnings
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
from scripts import phase_whatif as pw  # noqa: E402

Stop = mp.Stop

PV = ROOT / "docs" / "phase_validation"
OUT_JSON = PV / "fb2_1_rule2.json"
WORK_JSON = PV / "fb2_1_rule2_work.json"
DECISIONS = ROOT / "docs" / "decisions.md"

SCHEMA = "phase_rule2/1"
WORK_SCHEMA = "phase_rule2_work/1"
KEYS = ("CONFIRM_S", "H_TAXI_MAX_FT", "H_CRUISE_MIN_FT")
GRID = {"CONFIRM_S": [10, 15, 20, 25], "H_TAXI_MAX_FT": [100, 300, 700], "H_CRUISE_MIN_FT": [500, 700, 1000]}
SAMPLE_SEED = 2
N_DEFAULT = 600
FIRST_N = 600  # the size of the sample of Rule P (it is left out)
SAVE_EVERY = 50
LEVEL_HALF_S = 60
LEVEL_RANGE_FT = 200.0
LEVEL_MIN_S = 120
SHORT_BAND_S = 60
FLICKER_COUNT = 8
FLICKER_SPAN_S = 300
LATE_IAS_KT = 60.0
LATE_BAND_S = 15
TRAP_FT = 300.0
NEAR = 0.01
MIN_GAIN = 0.02
EPS = 1e-9  # so that "exactly 1 point" is decided the same way whatever the rounding of a ratio
SLIVER_S = 30  # only for the report (bands under 30 s that are not TAXI or TAKEOFF)
FLAGS = ("E", "M", "F", "L", "T")


def constants():
    return {
        "SAMPLE_SEED": SAMPLE_SEED, "FIRST_N": FIRST_N, "LEVEL_HALF_S": LEVEL_HALF_S, "LEVEL_RANGE_FT": LEVEL_RANGE_FT,
        "LEVEL_MIN_S": LEVEL_MIN_S, "SHORT_BAND_S": SHORT_BAND_S, "FLICKER_COUNT": FLICKER_COUNT, "FLICKER_SPAN_S": FLICKER_SPAN_S,
        "LATE_IAS_KT": LATE_IAS_KT, "LATE_BAND_S": LATE_BAND_S, "TRAP_FT": TRAP_FT, "NEAR": NEAR, "MIN_GAIN": MIN_GAIN,
        "STOP_IAS_KT": pw.STOP_IAS_KT, "STOP_ALT_RANGE_FT": pw.STOP_ALT_RANGE_FT, "STOP_WINDOW_S": pw.STOP_WINDOW_S,
        "SAMPLE_SEED_RULE_P": pw.SAMPLE_SEED, "FIRST_N_RULE_P": pw.N_DEFAULT,
    }


def say(msg=""):
    print(msg, flush=True)


# ---------------------------------------------------------------------------------------------- the measures
def level_mask(alt_f) -> np.ndarray:
    """True at second t when the AltMSL range over t-60 s to t+60 s is at most 200 ft. alt_f is forward-filled (leading values may be NaN).

    At the two ends the window is cut. A window without a finite value is not level."""
    alt_f = np.asarray(alt_f, dtype=np.float64)
    n = alt_f.size
    if n == 0:
        return np.zeros(0, dtype=bool)
    k = LEVEL_HALF_S
    pad = np.full(n + 2 * k, np.nan)
    pad[k : k + n] = alt_f
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * k + 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        hi, lo = np.nanmax(win, axis=1), np.nanmin(win, axis=1)
    return np.isfinite(hi) & ((hi - lo) <= LEVEL_RANGE_FT)


def longest_run(b) -> int:
    """The length of the longest run of True in a 1-D boolean array."""
    b = np.asarray(b, dtype=bool)
    if b.size == 0 or not b.any():
        return 0
    d = np.diff(np.concatenate(([0], b.astype(np.int8), [0])))
    return int((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).max())


def cell_flags(phase, alt_f, ias_f, level, stopped):
    """[E, M, F, L, T, bands, short bands under 30 s] of one flight for one set of values."""
    phase = np.asarray(phase)
    runs = ph.phase_segments(phase)
    last_taxi = phase.size > 0 and int(phase[-1]) == ph.TAXI
    e = int(bool(stopped) and not last_taxi)
    m = 0
    for p, s, t in runs:
        if p in (ph.CLIMB, ph.DESCENT, ph.APPROACH_LANDING) and longest_run(level[s:t]) >= LEVEL_MIN_S:
            m = 1
            break
    short = [s for p, s, t in runs if (t - s) < SHORT_BAND_S and p not in (ph.TAXI, ph.TAKEOFF)]
    f = int(any(short[i + FLICKER_COUNT - 1] - short[i] <= FLICKER_SPAN_S for i in range(len(short) - FLICKER_COUNT + 1)))
    fast = np.isfinite(ias_f) & (ias_f >= LATE_IAS_KT)
    late = 0
    trap = 0
    for p, s, t in runs:
        if p != ph.TAXI:
            continue
        if int(np.count_nonzero(fast[s:t])) >= LATE_BAND_S:
            late = 1
        if s > 0:
            seg = alt_f[s:t]
            seg = seg[np.isfinite(seg)]
            if seg.size and float(seg.max() - seg.min()) > TRAP_FT:
                trap = 1
    sliv = sum(1 for p, s, t in runs if (t - s) < SLIVER_S and p not in (ph.TAXI, ph.TAKEOFF))
    return [e, m, f, late, trap, len(runs), sliv]


def measure_flight(alt, ias, vs, cfgs):
    """The record of one flight: its length, whether it ends standing still, and the flags for each config."""
    alt, ias, vs = (np.asarray(a, dtype=np.float64) for a in (alt, ias, vs))
    alt_f, ias_f = ph._ffill1d(alt), ph._ffill1d(ias)
    level = level_mask(alt_f)
    stopped = pw.ends_stopped(alt_f, ias_f)
    cand = [cell_flags(ph.segment_phases(alt, ias, vs, cfg), alt_f, ias_f, level, stopped) for cfg in cfgs]
    return {"rows": int(alt.size), "stopped": int(stopped), "cand": cand}


def aggregate(work, ids, cands):
    """One row for each candidate (CONFIRM_S, H_TAXI_MAX_FT, H_CRUISE_MIN_FT). Only the flights in `ids` are counted."""
    ids = list(ids)
    rows = []
    for j, (c, ht, hc) in enumerate(cands):
        m = np.array([work[i]["cand"][j] for i in ids], dtype=np.int64).reshape(len(ids), 7)
        bad = int((m[:, :5].sum(axis=1) > 0).sum())
        rows.append(
            {
                "CONFIRM_S": int(c), "H_TAXI_MAX_FT": int(ht), "H_CRUISE_MIN_FT": int(hc), "n_flights": len(ids),
                "bad": bad, "D": bad / len(ids) if ids else 0.0,
                **{f: int(m[:, k].sum()) for k, f in enumerate(FLAGS)},
                "bands_mean": float(m[:, 5].mean()) if ids else 0.0, "slivers_mean": float(m[:, 6].mean()) if ids else 0.0,
            }
        )
    return rows


# ---------------------------------------------------------------------------------------------- Rule P2
def _key(r):
    return (r["CONFIRM_S"], r["H_TAXI_MAX_FT"], r["H_CRUISE_MIN_FT"])


def choose2(rows, base):
    """Rule P2. `rows` come from aggregate(). `base` = (CONFIRM_S, H_TAXI_MAX_FT, H_CRUISE_MIN_FT) now. Returns the chosen values and the reasons."""
    by = {_key(r): r for r in rows}
    base = tuple(int(v) for v in base)
    if base not in by:
        raise ValueError(f"the current values {base} are not in the table")
    axes = [sorted({k[a] for k in by}) for a in range(3)]
    b = by[base]
    dmin = min(r["D"] for r in rows)
    near = [r for r in rows if r["D"] <= dmin + NEAR + EPS]

    def cost(r):
        k = _key(r)
        return (sum(1 for a in range(3) if k[a] != base[a]), sum(abs(axes[a].index(k[a]) - axes[a].index(base[a])) for a in range(3)), k)

    pick = min(near, key=cost)
    notes = []
    if _key(b) in {_key(r) for r in near}:
        pick = b
        notes.append(f"No change: the values now have {b['D']:.1%} bad flights, within 1 point of the best candidate ({dmin:.1%}).")
    elif b["D"] - pick["D"] < MIN_GAIN - EPS:
        notes.append(
            f"No change: the values now have {b['D']:.1%} bad flights; the nearest candidate within 1 point of the best ({dmin:.1%}) "
            f"has {pick['D']:.1%}, a gain of less than 2 points."
        )
        pick = b
    else:
        moved = ", ".join(f"{n} {base[a]} -> {_key(pick)[a]}" for a, n in enumerate(KEYS) if _key(pick)[a] != base[a])
        notes.append(
            f"{moved}: bad flights {b['bad']} of {b['n_flights']} ({b['D']:.1%}) -> {pick['bad']} of {pick['n_flights']} ({pick['D']:.1%}); "
            f"the best candidate has {dmin:.1%}. Among the candidates within 1 point of the best, this one changes the fewest values."
        )
    k = _key(pick)
    changed = [n for a, n in enumerate(KEYS) if k[a] != base[a]]
    return {"CONFIRM_S": k[0], "H_TAXI_MAX_FT": k[1], "H_CRUISE_MIN_FT": k[2], "changed": changed, "notes": notes}


# ---------------------------------------------------------------------------------------------- the run
def fresh_ids(dev, n_review, n, first_n=FIRST_N, seed=SAMPLE_SEED):
    """n DEV flights that are not in the sample of Rule P (its first_n flights, which include the review flights)."""
    dev = sorted(int(i) for i in dev)
    used = set(pw.sample_ids(dev, n_review, first_n, seed=pw.SAMPLE_SEED))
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


def make_cfgs(thresholds, cands):
    return [ph.PhaseConfig.from_thresholds({**thresholds, "CONFIRM_S": c, "H_TAXI_MAX_FT": ht, "H_CRUISE_MIN_FT": hc}) for c, ht, hc in cands]


def flag_string(rec):
    return "".join(f if v else "." for f, v in zip(FLAGS, rec[:5]))


def fmt_table(rows, base, chosen):
    L = ["   CONFIRM_S  H_TAXI_MAX_FT  H_CRUISE_MIN_FT    bad flights        E     M     F     L     T"]
    pick = (chosen["CONFIRM_S"], chosen["H_TAXI_MAX_FT"], chosen["H_CRUISE_MIN_FT"])
    for r in rows:
        key = _key(r)
        tag = "*" if key == tuple(base) else (">" if key == pick else " ")
        L.append(
            f" {tag} {r['CONFIRM_S']:>9d}  {r['H_TAXI_MAX_FT']:>13d}  {r['H_CRUISE_MIN_FT']:>15d}   {r['bad']:>5d} {r['D']:>7.1%}   "
            + "  ".join(f"{r[f]:>4d}" for f in FLAGS)
        )
    L.append("   * = the values now.  > = the values that Rule P2 chooses.")
    return "\n".join(L)


def run(
    *, n=N_DEFAULT, first_n=FIRST_N, cache_dir=None, header_path=None, splits_path=None, channels_path=None, config_path=None,
    constants_path=None, out_path=None, work_path=None, log=say,
):
    n_review, _, _ = mp.load_review_constants(constants_path)
    config_path = Path(config_path or ph.DEFAULT_CONFIG)
    doc = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if int(doc.get("round", 1)) != 1:
        raise Stop(f"configs/phases.yaml says round {doc.get('round')}. Rule P2 chooses the values for round 2 and needs the round 1 file.")
    th = doc["thresholds"]
    base = tuple(int(th[k]) for k in KEYS)
    axes = [sorted(set(GRID[k]) | {base[a]}) for a, k in enumerate(KEYS)]
    cands = [(c, ht, hc) for c in axes[0] for ht in axes[1] for hc in axes[2]]
    for _, _, hc in cands:
        if hc < int(th["H_TAKEOFF_MAX_FT"]):
            raise Stop(f"H_CRUISE_MIN_FT {hc} is below H_TAKEOFF_MAX_FT {th['H_TAKEOFF_MAX_FT']}. The grid is not valid.")
    cfgs = make_cfgs(th, cands)

    store = ng.NgafidStore(cache_dir, header_path, splits_path, channels_path)
    if set(store.dev) & store.holdout:
        raise Stop("a HOLDOUT flight is in the DEV list")
    review = mp.select_flights(sorted(int(i) for i in store.dev), n_review)
    fresh = fresh_ids(store.dev, n_review, n, first_n)
    if not fresh:
        raise Stop("no fresh DEV flights are left after the sample of Rule P")
    if (set(fresh) | set(review)) & store.holdout:
        raise Stop("a HOLDOUT flight is in the sample")
    if set(fresh) & set(review):
        raise Stop("a review flight is in the fresh sample")
    ids = fresh + review
    cols = [store.channels.index(c) for c in ph.COLUMNS]
    sig = _sig(
        {
            "grid": axes, "const": constants(), "thresholds": th, "fresh": fresh, "review": review, "n_review": n_review,
            "phases_py": st.sha256_file(Path(ph.__file__)), "script": st.sha256_file(Path(__file__)),
        }
    )
    work_path = Path(work_path or WORK_JSON)
    work = load_work(work_path, sig)
    todo = [i for i in ids if i not in work]
    log(f"FB2.1 Rule P2. {len(fresh)} fresh DEV flights (not in the sample of Rule P) and the {n_review} review flights (shown, not used). HOLDOUT flights are not opened.")
    log(f"Candidates: CONFIRM_S {axes[0]} x H_TAXI_MAX_FT {axes[1]} x H_CRUISE_MIN_FT {axes[2]} = {len(cands)}. Values now: " + ", ".join(f"{k} {base[a]}" for a, k in enumerate(KEYS)) + ".")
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

    rows = aggregate(work, fresh, cands)
    chosen = choose2(rows, base)
    j_base, j_new = cands.index(base), cands.index((chosen["CONFIRM_S"], chosen["H_TAXI_MAX_FT"], chosen["H_CRUISE_MIN_FT"]))
    rev = []
    for k, mi in enumerate(review, 1):
        rec = work[mi]
        rev.append({"k": k, "master_index": mi, "rows": rec["rows"], "stops_at_end": bool(rec["stopped"]), "now": rec["cand"][j_base], "chosen": rec["cand"][j_new]})
    out = {
        "schema": SCHEMA,
        "config_sha256": st.sha256_file(config_path),
        "phases_py_sha256": st.sha256_file(Path(ph.__file__)),
        "script_sha256": st.sha256_file(Path(__file__)),
        "base": dict(zip(KEYS, base)),
        "grid": dict(zip(KEYS, axes)),
        "constants": constants(),
        "sample": {"n": len(fresh), "n_review": n_review, "seed": SAMPLE_SEED, "rule_p_first_n": first_n, "ids": fresh, "review_ids": review},
        "table": rows,
        "chosen": chosen,
        "review_flights": rev,
    }
    st.write_json_atomic(out_path or OUT_JSON, out)

    log("")
    log(fmt_table(rows, base, chosen))
    log("")
    log("bad flights: flights with at least one defect.")
    log("  E end: stands still at the end, last band is not TAXI.   M level: 120 s or more of level flight inside a CLIMB, DESCENT or APPROACH_LANDING band.")
    log(f"  F flicker: {FLICKER_COUNT} or more bands under {SHORT_BAND_S} s (not TAXI, TAKEOFF) starting within {FLICKER_SPAN_S} s.   L late: a TAXI band with {LATE_BAND_S} s or more at IAS {LATE_IAS_KT:g} kt or more.")
    log(f"  T trap: a TAXI band after the start in which AltMSL moves more than {TRAP_FT:g} ft.")
    log("")
    log("The 20 review flights (shown, not used for the choice). Defects now -> defects with the chosen values:")
    for r in rev:
        log(f"  {r['k']:02d} {r['master_index']:>6d}   {flag_string(r['now'])} -> {flag_string(r['chosen'])}   bands {r['now'][5]:>3d} -> {r['chosen'][5]:>3d}")
    nb_now = sum(1 for r in rev if any(r["now"][:5]))
    nb_new = sum(1 for r in rev if any(r["chosen"][:5]))
    log(f"  flights with a defect: {nb_now} of {len(rev)} now, {nb_new} of {len(rev)} with the chosen values")
    log("")
    log("Rule P2:")
    for s in chosen["notes"]:
        log(f"  {s}")
    if chosen["changed"]:
        log("Proposal: " + ", ".join(f"{k} {base[a]} -> {chosen[k]}" for a, k in enumerate(KEYS) if k in chosen["changed"]) + ".")
    else:
        log("Proposal: no change.")
    log(f"Written: {out_path or OUT_JSON}")
    return out


# ---------------------------------------------------------------------------------------------- apply (FB2.1)
def dec_text(*, dec_id, n_pass, n_flights, pass_min, rule2, sha12, commit):
    ch, base = rule2["chosen"], rule2["base"]
    smp = rule2["sample"]
    parts = ". ".join(f"{k} {base[k]} -> {ch[k]}" for k in KEYS)
    return (
        f"## {dec_id}\n"
        f"Phase/task: P2.14, fallback FB2.1\n"
        f"Rule: FB2.1. Trigger: G2.5 failed in round 1 ({n_pass} PASS of {n_flights}; {pass_min} needed). Rule P2 in `scripts/phase_rule2.py` selects the values. "
        f"Rule P (`scripts/phase_whatif.py`, result in `docs/phase_validation/fb2_1_whatif.json`) ran first and proposed no change. Rule P2 is a new rule, written before it ran on the data. "
        f"Why a new rule: the diagnosis showed that the late-TAXI measure of Rule P added up TAXI seconds over all bands of a flight (pattern flights with short stops counted as late takeoffs), "
        f"and that H_CRUISE_MIN_FT, which PLAN 4.4 allows to change, was not in its grid. Rule P and its result stay recorded as they are.\n"
        f"Inputs: {smp['n']} fresh DEV flights (not in the {smp['rule_p_first_n']} flights of Rule P, seed {smp['seed']}). The {smp['n_review']} review flights are shown but not used for the choice. "
        f"HOLDOUT flights were not opened. Candidates: CONFIRM_S {rule2['grid']['CONFIRM_S']}, H_TAXI_MAX_FT {rule2['grid']['H_TAXI_MAX_FT']}, "
        f"H_CRUISE_MIN_FT {rule2['grid']['H_CRUISE_MIN_FT']}. A flight is bad if it has an end error (E), 120 s of level flight inside a CLIMB, DESCENT or APPROACH_LANDING band (M), "
        f"flicker (F), a late TAXI band (L) or a false TAXI in the air (T). The limits of E, M and F were chosen while looking at the 20 plots of round 1 (a disclosed choice). "
        f"The table is in `docs/phase_validation/fb2_1_rule2.json` (rule2 sha256 {sha12}).\n"
        f"Result: {parts}. The other 4 values do not change. `configs/phases.yaml` is now round 2 and its source is {dec_id}. "
        f"Reasons: {' '.join(ch['notes'])}\n"
        f"Notes: The rules do not change (Table P2-A, D6). The round 1 review and its notes are in `docs/phase_validation/round1/review.md`. "
        f"Problems that values do not fix stay as they are and are in `docs/BACKLOG.md`. No value changed before the round 1 count.\n"
        f"Script: `scripts/phase_rule2.py` (commit: {commit}).\n"
    )


def script_commit(root=ROOT):
    try:
        r = subprocess.run(["git", "log", "-n1", "--format=%h", "--", "scripts/phase_rule2.py"], cwd=root, capture_output=True, text=True, timeout=30)
        h = r.stdout.strip()
        return h if r.returncode == 0 and h else "not recorded"
    except Exception:  # noqa: BLE001
        return "not recorded"


def apply(*, rule2_path=None, config_path=None, decisions_path=None, round1_dir=None, commit=None, log=say):
    rule2_path = Path(rule2_path or OUT_JSON)
    config_path = Path(config_path or ph.DEFAULT_CONFIG)
    decisions_path = Path(decisions_path or DECISIONS)
    round1_dir = Path(round1_dir or (mp.OUT_BASE / "round1"))
    cfg_doc = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if int(cfg_doc.get("round", 1)) != 1:
        raise Stop(f"configs/phases.yaml says round {cfg_doc.get('round')}. FB2.1 was applied already.")
    if not rule2_path.is_file():
        raise Stop(f"{rule2_path} is missing. Run `python scripts/phase_rule2.py` first.")
    w = json.loads(rule2_path.read_text(encoding="utf-8"))
    if w.get("schema") != SCHEMA:
        raise Stop(f"{rule2_path}: schema {w.get('schema')!r}, expected {SCHEMA!r}")
    if w["config_sha256"] != st.sha256_file(config_path):
        raise Stop("configs/phases.yaml changed after the Rule P2 run. Run `python scripts/phase_rule2.py` again.")
    if w["phases_py_sha256"] != st.sha256_file(Path(ph.__file__)):
        raise Stop("data/phases.py changed after the Rule P2 run. Run `python scripts/phase_rule2.py` again.")
    if w["script_sha256"] != st.sha256_file(Path(__file__)):
        raise Stop("scripts/phase_rule2.py changed after the Rule P2 run. Run `python scripts/phase_rule2.py` again.")
    res_path, review_path = round1_dir / "result.json", round1_dir / "review.md"
    if not res_path.is_file() or not review_path.is_file():
        raise Stop(f"{res_path} is missing. FB2.1 needs the round 1 count: python scripts/make_phase_plots.py --round 1 --count --write")
    res = json.loads(res_path.read_text(encoding="utf-8"))
    if res.get("review_md_sha256") != st.sha256_file(review_path):
        raise Stop("review.md changed after the count. Run the count again with --write.")
    if res.get("g2_5") != "FAIL":
        raise Stop(f"G2.5 is {res.get('g2_5')} in round 1 ({res.get('n_pass')} PASS). FB2.1 applies only when G2.5 fails.")
    ch = w["chosen"]
    if not ch["changed"]:
        raise Stop("Rule P2 chose no change. Nothing to apply.")
    if int(ch["H_CRUISE_MIN_FT"]) < int(cfg_doc["thresholds"]["H_TAKEOFF_MAX_FT"]):
        raise Stop("H_CRUISE_MIN_FT would be below H_TAKEOFF_MAX_FT. Nothing was written.")

    dtext = decisions_path.read_text(encoding="utf-8") if decisions_path.is_file() else ""
    sha12 = st.sha256_file(rule2_path)[:12]
    dec_id = None
    for blk in re.split(r"^(?=## DEC-)", dtext, flags=re.M):
        m = re.match(r"## (DEC-\d+)\b", blk)
        if m and f"rule2 sha256 {sha12}" in blk:
            dec_id = m.group(1)
            break
    block = None
    if dec_id:
        log(f"{dec_id} for this Rule P2 run exists already. It is not written again.")
    else:
        dec_id = f"DEC-{pw.next_dec_number(dtext):02d}"
        block = dec_text(
            dec_id=dec_id, n_pass=res["n_pass"], n_flights=res["n_flights"], pass_min=res["pass_min"], rule2=w, sha12=sha12,
            commit=commit if commit is not None else script_commit(),
        )
    new_vals = {k: ch[k] for k in ch["changed"]}
    patched = pw.patch_phases_yaml(config_path.read_text(encoding="utf-8"), new_vals, dec_id)
    new_doc = yaml.safe_load(patched)
    want = {**cfg_doc["thresholds"], **new_vals}
    if new_doc["thresholds"] != want or new_doc["round"] != 2 or new_doc["source"] != dec_id:
        raise Stop("the patched file does not hold the expected values. Nothing was written.")
    # Both texts are ready and checked. The record is written first, then the config (the switch).
    if block:
        ng.write_bytes_atomic(decisions_path, ((dtext.rstrip("\n") + "\n\n") if dtext.strip() else "").encode("utf-8") + block.encode("utf-8"))
        log(f"{decisions_path}: {dec_id} written")
    ng.write_bytes_atomic(config_path, patched.encode("utf-8"))
    log(f"{config_path}: round 2, source {dec_id}, " + ", ".join(f"{k} {cfg_doc['thresholds'][k]} -> {v}" for k, v in new_vals.items()))
    return {"dec": dec_id, "values": new_vals}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=N_DEFAULT, help="number of fresh DEV flights to measure (the 20 review flights are measured too, for the report)")
    ap.add_argument("--apply", action="store_true", help="write configs/phases.yaml (round 2) and the decision record")
    a = ap.parse_args()
    try:
        if a.apply:
            apply()
        else:
            run(n=a.n)
    except (Stop, ValueError, KeyError, FileNotFoundError) as e:
        print(f"STOP: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
