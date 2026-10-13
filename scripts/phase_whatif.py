"""FB2.1. Which phase thresholds fix the problems that review round 1 showed? PLAN FB2.1 and 5.5.

PLAN FB2.1: when G2.5 fails, change the values in configs/phases.yaml, do one more review round, and lock the values after round
PHASE_REVIEW_ROUNDS_MAX. PLAN 5.5: a rule selects the value, a script applies the rule, a decision record keeps the result.
This script is that script. The rule (Rule P, below) is written here before the script runs on the data.

Only two values can change. Each one answers one cause that a number can fix:
  H_TAXI_MAX_FT   Field elevation is the median AltMSL of the first FIELD_WINDOW_S seconds (D6). When a flight lands at an airport
                  that is higher than the airport of departure, h stays above H_TAXI_MAX_FT after the landing, and the aircraft
                  that stands still is not TAXI. The last minutes of the flight keep the phase APPROACH_LANDING.
  CONFIRM_S       A phase needs CONFIRM_S seconds of its condition. A short CONFIRM_S lets short wiggles of altitude and
                  vertical speed make short bands (flicker).
The rules do not change: not Table P2-A, not D6, not the other five values. Some causes that numbers cannot fix are left as they are
(TAXI can follow only the start, TAKEOFF, and APPROACH_LANDING; there is no phase for level flight below H_CRUISE_MIN_FT).

    python scripts/phase_whatif.py [--n 600]    measure, propose, write docs/phase_validation/fb2_1_whatif.json. Changes no config.
    python scripts/phase_whatif.py --apply      write configs/phases.yaml (round 2) and a decision record in docs/decisions.md.
                                                It needs a failed round 1 (result.json with G2.5 = FAIL) and the file above.

Flights. The 20 review flights (the same draw as make_phase_plots.py) and n - 20 other DEV flights
(numpy.random.default_rng(1).choice over the sorted DEV ids that are not review flights). A HOLDOUT flight is never opened (R14).
The work is saved every 50 flights in docs/phase_validation/fb2_1_whatif_work.json. If the run stops, run it again: it resumes.

Measures. For each flight and each candidate pair of values, the phases come from data/phases.py (the code that the batches use).
  end-of-flight error   The aircraft stands still at the end (median IAS of the last 60 s under 5 kt and AltMSL range under 30 ft)
                        and the last phase is not TAXI. Counted over the flights that end standing still.
  sliver                A band shorter than 30 s that is not TAXI and not TAKEOFF. The mean number per flight, and the number of
                        flights with 6 or more (flicker flights).
  late TAXI             A flight with 20 s or more of TAXI at IAS 60 kt or more. The takeoff is labelled too late (CONFIRM_S too long).
  TAXI in air           A flight with a TAXI band (not the first band) in which AltMSL moves by more than 300 ft. A false TAXI in the
                        air cannot be left (only TAKEOFF follows TAXI), so this is the danger of a large H_TAXI_MAX_FT.

Rule P (the values are the current values unless a step says otherwise; TOL = 0.5 % of the flights)
  A candidate is allowed if its late TAXI count and its TAXI-in-air count are each at most the current ones plus TOL.
  Step 1. H_TAXI_MAX_FT, with CONFIRM_S at its current value. Take the allowed values. Let m be the smallest end-of-flight error
          among them. If m is more than 1 point below the current error, choose the smallest H_TAXI_MAX_FT whose error is within
          1 point of m. Else keep the current value.
  Step 2. CONFIRM_S, with H_TAXI_MAX_FT from step 1, values from the current one upward. Take the allowed values whose
          end-of-flight error is at most 1 point above the error after step 1. Choose the smallest CONFIRM_S with slivers per flight
          at most half of the current ones. If none, choose the value with the fewest slivers if that is at most 90 % of the current
          ones. Else keep the current value.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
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

Stop = mp.Stop

PV = ROOT / "docs" / "phase_validation"
OUT_JSON = PV / "fb2_1_whatif.json"
WORK_JSON = PV / "fb2_1_whatif_work.json"
DECISIONS = ROOT / "docs" / "decisions.md"

SCHEMA = "phase_whatif/1"
WORK_SCHEMA = "phase_whatif_work/1"
GRID = {"CONFIRM_S": [10, 15, 20, 25, 30], "H_TAXI_MAX_FT": [100, 300, 500, 700, 1000, 1500]}
SAMPLE_SEED = 1
N_DEFAULT = 600
SAVE_EVERY = 50
SLIVER_S = 30
FLICKER_N = 6
LATE_IAS_KT = 60.0
LATE_S = 20
TRAP_FT = 300.0
STOP_IAS_KT = 5.0
STOP_ALT_RANGE_FT = 30.0
STOP_WINDOW_S = 60
TOL = 0.005
END_TOL = 0.01
EPS = 1e-9  # so that "exactly 1 point" is decided the same way whatever the rounding of a ratio
SLIVER_TARGET = 0.5
SLIVER_MIN_GAIN = 0.9
CONSTANTS = {
    "SLIVER_S": SLIVER_S, "FLICKER_N": FLICKER_N, "LATE_IAS_KT": LATE_IAS_KT, "LATE_S": LATE_S, "TRAP_FT": TRAP_FT,
    "STOP_IAS_KT": STOP_IAS_KT, "STOP_ALT_RANGE_FT": STOP_ALT_RANGE_FT, "STOP_WINDOW_S": STOP_WINDOW_S, "TOL": TOL,
    "END_TOL": END_TOL, "SLIVER_TARGET": SLIVER_TARGET, "SLIVER_MIN_GAIN": SLIVER_MIN_GAIN, "SAMPLE_SEED": SAMPLE_SEED,
}


def say(msg=""):
    print(msg, flush=True)


# ---------------------------------------------------------------------------------------------- the measures
def ends_stopped(alt_f, ias_f) -> int:
    """1 if the aircraft stands still in the last STOP_WINDOW_S seconds. alt_f and ias_f are forward-filled."""
    if len(ias_f) < STOP_WINDOW_S:
        return 0
    wi, wa = ias_f[-STOP_WINDOW_S:], alt_f[-STOP_WINDOW_S:]
    ok = np.isfinite(wi) & np.isfinite(wa)
    if ok.sum() < STOP_WINDOW_S // 2:
        return 0
    return int(np.median(wi[ok]) < STOP_IAS_KT and (wa[ok].max() - wa[ok].min()) < STOP_ALT_RANGE_FT)


def candidate_measures(phase, alt_f, ias_f):
    """(runs, slivers, last_is_taxi, late_taxi, taxi_in_air) of one flight for one set of values."""
    phase = np.asarray(phase)
    runs = ph.phase_segments(phase)
    slivers = sum(1 for p, s, e in runs if (e - s) < SLIVER_S and p not in (ph.TAXI, ph.TAKEOFF))
    last_taxi = int(phase.size > 0 and phase[-1] == ph.TAXI)
    fast = np.isfinite(ias_f) & (ias_f >= LATE_IAS_KT)
    late = int(np.count_nonzero(fast & (phase == ph.TAXI)) >= LATE_S)
    trap = 0
    for p, s, e in runs:
        if p == ph.TAXI and s > 0:
            seg = alt_f[s:e]
            seg = seg[np.isfinite(seg)]
            if seg.size and float(seg.max() - seg.min()) > TRAP_FT:
                trap = 1
                break
    return len(runs), slivers, last_taxi, late, trap


def measure_flight(alt, ias, vs, cfgs):
    """The record of one flight: its length, whether it ends standing still, and the measures for each config."""
    alt, ias, vs = (np.asarray(a, dtype=np.float64) for a in (alt, ias, vs))
    alt_f, ias_f = ph._ffill1d(alt), ph._ffill1d(ias)
    cand = [list(candidate_measures(ph.segment_phases(alt, ias, vs, cfg), alt_f, ias_f)) for cfg in cfgs]
    return {"rows": int(alt.size), "stopped": ends_stopped(alt_f, ias_f), "cand": cand}


def aggregate(work, ids, cands):
    """One row for each candidate (CONFIRM_S, H_TAXI_MAX_FT)."""
    ids = list(ids)
    stopped = np.array([work[i]["stopped"] for i in ids], dtype=bool)
    rows = []
    for j, (c, h) in enumerate(cands):
        m = np.array([work[i]["cand"][j] for i in ids], dtype=np.int64).reshape(len(ids), 5)
        end_bad = int((stopped & (m[:, 2] == 0)).sum())
        n_stopped = int(stopped.sum())
        rows.append(
            {
                "CONFIRM_S": int(c),
                "H_TAXI_MAX_FT": int(h),
                "n_flights": len(ids),
                "n_stopped": n_stopped,
                "end_bad": end_bad,
                "M_end": end_bad / n_stopped if n_stopped else 0.0,
                "slivers_mean": float(m[:, 1].mean()) if len(ids) else 0.0,
                "flicker_flights": int((m[:, 1] >= FLICKER_N).sum()),
                "late": int(m[:, 3].sum()),
                "trap": int(m[:, 4].sum()),
            }
        )
    return rows


def choose(rows, base):
    """Rule P. `rows` come from aggregate(). `base` = (CONFIRM_S, H_TAXI_MAX_FT) now. Returns the chosen values and the reasons."""
    by = {(r["CONFIRM_S"], r["H_TAXI_MAX_FT"]): r for r in rows}
    base = (int(base[0]), int(base[1]))
    if base not in by:
        raise ValueError(f"the current values {base} are not in the table")
    b = by[base]
    tol = TOL * b["n_flights"]
    cs = sorted({k[0] for k in by})
    hs = sorted({k[1] for k in by})
    c0, h0 = base

    def allowed(r):
        return r["late"] <= b["late"] + tol and r["trap"] <= b["trap"] + tol

    notes = []
    # step 1: H_TAXI_MAX_FT
    feas = [by[(c0, h)] for h in hs if allowed(by[(c0, h)])]
    m = min(r["M_end"] for r in feas)
    h1 = h0
    if m < b["M_end"] - END_TOL - EPS:
        h1 = min(r["H_TAXI_MAX_FT"] for r in feas if r["M_end"] <= m + END_TOL + EPS)
        notes.append(
            f"H_TAXI_MAX_FT {h0} -> {h1}: end-of-flight errors {b['end_bad']} of {b['n_stopped']} ({b['M_end']:.1%}) -> "
            f"{by[(c0, h1)]['end_bad']} of {b['n_stopped']} ({by[(c0, h1)]['M_end']:.1%}); the best allowed value gives {m:.1%}."
        )
    else:
        notes.append(f"H_TAXI_MAX_FT stays {h0}: no allowed value lowers the end-of-flight error by more than 1 point (best {m:.1%}, now {b['M_end']:.1%}).")
    # step 2: CONFIRM_S
    r1 = by[(c0, h1)]
    feas2 = [by[(c, h1)] for c in cs if c >= c0 and allowed(by[(c, h1)]) and by[(c, h1)]["M_end"] <= r1["M_end"] + END_TOL + EPS]
    c1 = c0
    target = SLIVER_TARGET * b["slivers_mean"]
    hit = [r for r in feas2 if r["slivers_mean"] <= target]
    if hit and min(r["CONFIRM_S"] for r in hit) > c0:
        c1 = min(r["CONFIRM_S"] for r in hit)
        notes.append(f"CONFIRM_S {c0} -> {c1}: slivers per flight {b['slivers_mean']:.2f} -> {by[(c1, h1)]['slivers_mean']:.2f} (target {target:.2f} or less).")
    else:
        best = min(feas2, key=lambda r: (r["slivers_mean"], r["CONFIRM_S"]))
        if best["CONFIRM_S"] > c0 and best["slivers_mean"] <= SLIVER_MIN_GAIN * b["slivers_mean"]:
            c1 = best["CONFIRM_S"]
            notes.append(
                f"CONFIRM_S {c0} -> {c1}: no allowed value reaches half of the slivers. This one has the fewest: "
                f"{b['slivers_mean']:.2f} -> {best['slivers_mean']:.2f} per flight."
            )
        else:
            notes.append(f"CONFIRM_S stays {c0}: no allowed value lowers the slivers per flight by 10 % or more without a worse takeoff or end state.")
    changed = [k for k, (old, new) in {"CONFIRM_S": (c0, c1), "H_TAXI_MAX_FT": (h0, h1)}.items() if old != new]
    return {"CONFIRM_S": c1, "H_TAXI_MAX_FT": h1, "changed": changed, "notes": notes}


# ---------------------------------------------------------------------------------------------- the run
def sample_ids(dev, n_review, n, seed=SAMPLE_SEED):
    dev = sorted(int(i) for i in dev)
    review = mp.select_flights(dev, n_review)
    taken = set(review)
    rest = [i for i in dev if i not in taken]
    k = max(0, min(int(n), len(dev)) - n_review)
    extra = []
    if k:
        extra = sorted(int(i) for i in np.random.default_rng(seed).choice(np.array(rest), size=k, replace=False))
    return review + extra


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
    if d.get("schema") != WORK_SCHEMA or d.get("sig") != sig:
        return {}
    return {int(k): v for k, v in d["flights"].items()}


def save_work(path, sig, work):
    st.write_json_atomic(path, {"schema": WORK_SCHEMA, "sig": sig, "flights": {str(k): v for k, v in work.items()}})


def make_cfgs(thresholds, cands):
    return [ph.PhaseConfig.from_thresholds({**thresholds, "CONFIRM_S": c, "H_TAXI_MAX_FT": h}) for c, h in cands]


def fmt_table(rows, base, chosen):
    L = [
        "   CONFIRM_S  H_TAXI_MAX_FT   end-of-flight errors   slivers/flight   flicker flights   late TAXI   TAXI in air",
    ]
    pick = (chosen["CONFIRM_S"], chosen["H_TAXI_MAX_FT"])
    for r in rows:
        key = (r["CONFIRM_S"], r["H_TAXI_MAX_FT"])
        tag = "*" if key == tuple(base) else (">" if key == pick else " ")
        if key == tuple(base) and key == pick:
            tag = "*"
        L.append(
            f" {tag} {r['CONFIRM_S']:>9d}  {r['H_TAXI_MAX_FT']:>13d}   {r['end_bad']:>4d} of {r['n_stopped']:<4d} {r['M_end']:>6.1%}   "
            f"{r['slivers_mean']:>14.2f}   {r['flicker_flights']:>15d}   {r['late']:>9d}   {r['trap']:>11d}"
        )
    L.append("   * = the values now.  > = the values that Rule P chooses.")
    return "\n".join(L)


def run(
    *, n=N_DEFAULT, cache_dir=None, header_path=None, splits_path=None, channels_path=None, config_path=None, constants_path=None,
    out_path=None, work_path=None, log=say,
):
    n_review, _, _ = mp.load_review_constants(constants_path)
    config_path = Path(config_path or ph.DEFAULT_CONFIG)
    doc = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    th = doc["thresholds"]
    base = (int(th["CONFIRM_S"]), int(th["H_TAXI_MAX_FT"]))
    cs = sorted(set(GRID["CONFIRM_S"]) | {base[0]})
    hs = sorted(set(GRID["H_TAXI_MAX_FT"]) | {base[1]})
    cands = [(c, h) for c in cs for h in hs]
    cfgs = make_cfgs(th, cands)

    store = ng.NgafidStore(cache_dir, header_path, splits_path, channels_path)
    if set(store.dev) & store.holdout:
        raise Stop("a HOLDOUT flight is in the DEV list")
    ids = sample_ids(store.dev, n_review, n)
    if set(ids) & store.holdout:
        raise Stop("a HOLDOUT flight is in the sample")
    cols = [store.channels.index(c) for c in ph.COLUMNS]
    sig = _sig(
        {"grid": [cs, hs], "const": CONSTANTS, "thresholds": th, "ids": ids, "phases_py": st.sha256_file(Path(ph.__file__)), "n_review": n_review}
    )
    work_path = Path(work_path or WORK_JSON)
    work = load_work(work_path, sig)
    todo = [i for i in ids if i not in work]
    log(f"FB2.1 what-if. {len(ids)} DEV flights: the {n_review} review flights and {len(ids) - n_review} others. HOLDOUT flights are not opened.")
    log(f"Candidates: CONFIRM_S {cs} x H_TAXI_MAX_FT {hs} = {len(cands)}. Values now: CONFIRM_S {base[0]}, H_TAXI_MAX_FT {base[1]}.")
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

    rows = aggregate(work, ids, cands)
    chosen = choose(rows, base)
    j_base, j_new = cands.index(base), cands.index((chosen["CONFIRM_S"], chosen["H_TAXI_MAX_FT"]))
    review = []
    for k, mi in enumerate(ids[:n_review], 1):
        rec = work[mi]
        pick = lambda j: dict(zip(("runs", "slivers", "last_is_taxi", "late", "taxi_in_air"), rec["cand"][j]))  # noqa: E731
        review.append({"k": k, "master_index": mi, "rows": rec["rows"], "stops_at_end": bool(rec["stopped"]), "now": pick(j_base), "chosen": pick(j_new)})
    out = {
        "schema": SCHEMA,
        "config_sha256": st.sha256_file(config_path),
        "phases_py_sha256": st.sha256_file(Path(ph.__file__)),
        "base": {"CONFIRM_S": base[0], "H_TAXI_MAX_FT": base[1]},
        "grid": {"CONFIRM_S": cs, "H_TAXI_MAX_FT": hs},
        "constants": CONSTANTS,
        "sample": {"n": len(ids), "n_review": n_review, "extra_seed": SAMPLE_SEED, "ids": ids},
        "table": rows,
        "chosen": chosen,
        "review_flights": review,
    }
    st.write_json_atomic(out_path or OUT_JSON, out)

    log("")
    log(fmt_table(rows, base, chosen))
    log("")
    log("Measures. end-of-flight errors: flights that end standing still but whose last band is not TAXI.")
    log(f"  slivers: bands under {SLIVER_S} s that are not TAXI or TAKEOFF. flicker flights: {FLICKER_N} or more slivers.")
    log(f"  late TAXI: {LATE_S} s or more of TAXI at IAS {LATE_IAS_KT:g} kt or more. TAXI in air: a TAXI band where AltMSL moves more than {TRAP_FT:g} ft.")
    log("")
    log("The 20 review flights (values now -> chosen values):  runs, slivers, last band is TAXI, ends standing still")
    for r in review:
        a, c = r["now"], r["chosen"]
        log(
            f"  {r['k']:02d} {r['master_index']:>6d}  runs {a['runs']:>3d} -> {c['runs']:>3d}   slivers {a['slivers']:>2d} -> {c['slivers']:>2d}   "
            f"last TAXI {a['last_is_taxi']} -> {c['last_is_taxi']}   stands still at end: {'yes' if r['stops_at_end'] else 'no'}"
        )
    log("")
    log("Rule P:")
    for s in chosen["notes"]:
        log(f"  {s}")
    if chosen["changed"]:
        log(f"Proposal: CONFIRM_S {base[0]} -> {chosen['CONFIRM_S']}, H_TAXI_MAX_FT {base[1]} -> {chosen['H_TAXI_MAX_FT']}.")
    else:
        log("Proposal: no change.")
    log(f"Written: {out_path or OUT_JSON}")
    return out


# ---------------------------------------------------------------------------------------------- apply (FB2.1)
def next_dec_number(text) -> int:
    return max((int(m.group(1)) for m in re.finditer(r"^## DEC-(\d+)\b", text, re.M)), default=0) + 1


def find_dec_for(text, sha12):
    """The id of the decision record that names this what-if file (by its sha256), or None."""
    for blk in re.split(r"^(?=## DEC-)", text, flags=re.M):
        m = re.match(r"## (DEC-\d+)\b", blk)
        if m and f"what-if sha256 {sha12}" in blk:
            return m.group(1)
    return None


def patch_phases_yaml(text, new_values, dec_id):
    """The text of configs/phases.yaml for round 2. Comments stay. Only `round`, `source`, and the changed values change."""
    out = text
    for pat, rep, what in ((r"^round: 1[ \t]*$", "round: 2", "round: 1"), (r"^source: PLAN 4\.4[ \t]*$", f"source: {dec_id}", "source: PLAN 4.4")):
        if len(re.findall(pat, out, re.M)) != 1:
            raise Stop(f"configs/phases.yaml has no single line `{what}`. It is not the round 1 file. Nothing was written.")
        out = re.sub(pat, rep, out, count=1, flags=re.M)
    for key, val in new_values.items():
        pat = rf"^(  {re.escape(key)}:[ \t]*)(-?[0-9]+(?:\.[0-9]+)?)([ \t]*(?:#.*)?)$"
        if len(re.findall(pat, out, re.M)) != 1:
            raise Stop(f"configs/phases.yaml has no single line for {key}. Nothing was written.")
        out = re.sub(pat, lambda m: f"{m.group(1)}{val}{m.group(3)}", out, count=1, flags=re.M)
    return out


def dec_text(*, dec_id, n_pass, n_flights, pass_min, whatif, sha12, commit):
    ch, base = whatif["chosen"], whatif["base"]
    smp = whatif["sample"]
    parts = [f"CONFIRM_S {base['CONFIRM_S']} -> {ch['CONFIRM_S']}", f"H_TAXI_MAX_FT {base['H_TAXI_MAX_FT']} -> {ch['H_TAXI_MAX_FT']}"]
    return (
        f"## {dec_id}\n"
        f"Phase/task: P2.14, fallback FB2.1\n"
        f"Rule: FB2.1. Trigger: G2.5 failed in round 1 ({n_pass} PASS of {n_flights}; {pass_min} needed). Rule P in `scripts/phase_whatif.py` selects the values.\n"
        f"Inputs: {smp['n']} DEV flights: the {smp['n_review']} review flights and {smp['n'] - smp['n_review']} others (seed {smp['extra_seed']}). "
        f"HOLDOUT flights were not opened. Candidates: CONFIRM_S {whatif['grid']['CONFIRM_S']}, H_TAXI_MAX_FT {whatif['grid']['H_TAXI_MAX_FT']}. "
        f"Values before: CONFIRM_S {base['CONFIRM_S']}, H_TAXI_MAX_FT {base['H_TAXI_MAX_FT']}. "
        f"The table is in `docs/phase_validation/fb2_1_whatif.json` (what-if sha256 {sha12}).\n"
        f"Result: {parts[0]}. {parts[1]}. The other 5 values do not change. `configs/phases.yaml` is now round 2 and its source is {dec_id}. "
        f"Reasons: {' '.join(ch['notes'])}\n"
        f"Notes: The rules do not change (Table P2-A, D6). The round 1 review and its notes are in `docs/phase_validation/round1/review.md`. "
        f"Problems that values do not fix stay as they are and are in `docs/BACKLOG.md`. No value changed before the round 1 count.\n"
        f"Script: `scripts/phase_whatif.py` (commit: {commit}).\n"
    )


def script_commit(root=ROOT):
    try:
        r = subprocess.run(["git", "log", "-n1", "--format=%h", "--", "scripts/phase_whatif.py"], cwd=root, capture_output=True, text=True, timeout=30)
        h = r.stdout.strip()
        return h if r.returncode == 0 and h else "not recorded"
    except Exception:  # noqa: BLE001
        return "not recorded"


def apply(*, whatif_path=None, config_path=None, decisions_path=None, round1_dir=None, constants_path=None, commit=None, log=say):
    whatif_path = Path(whatif_path or OUT_JSON)
    config_path = Path(config_path or ph.DEFAULT_CONFIG)
    decisions_path = Path(decisions_path or DECISIONS)
    round1_dir = Path(round1_dir or (mp.OUT_BASE / "round1"))
    cfg_doc = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if int(cfg_doc.get("round", 1)) != 1:
        raise Stop(f"configs/phases.yaml says round {cfg_doc.get('round')}. FB2.1 was applied already.")
    if not whatif_path.is_file():
        raise Stop(f"{whatif_path} is missing. Run `python scripts/phase_whatif.py` first.")
    w = json.loads(whatif_path.read_text(encoding="utf-8"))
    if w.get("schema") != SCHEMA:
        raise Stop(f"{whatif_path}: schema {w.get('schema')!r}, expected {SCHEMA!r}")
    if w["config_sha256"] != st.sha256_file(config_path):
        raise Stop("configs/phases.yaml changed after the what-if run. Run `python scripts/phase_whatif.py` again.")
    if w["phases_py_sha256"] != st.sha256_file(Path(ph.__file__)):
        raise Stop("data/phases.py changed after the what-if run. Run `python scripts/phase_whatif.py` again.")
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
        raise Stop("Rule P chose no change. Nothing to apply.")

    dtext = decisions_path.read_text(encoding="utf-8") if decisions_path.is_file() else ""
    sha12 = st.sha256_file(whatif_path)[:12]
    dec_id = find_dec_for(dtext, sha12)
    block = None
    if dec_id:
        log(f"{dec_id} for this what-if exists already. It is not written again.")
    else:
        dec_id = f"DEC-{next_dec_number(dtext):02d}"
        block = dec_text(
            dec_id=dec_id, n_pass=res["n_pass"], n_flights=res["n_flights"], pass_min=res["pass_min"], whatif=w, sha12=sha12,
            commit=commit if commit is not None else script_commit(),
        )
    new_vals = {k: ch[k] for k in ch["changed"]}
    patched = patch_phases_yaml(config_path.read_text(encoding="utf-8"), new_vals, dec_id)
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
    ap.add_argument("--n", type=int, default=N_DEFAULT, help="number of DEV flights to measure (the 20 review flights are always in)")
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
