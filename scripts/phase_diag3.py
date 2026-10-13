"""P2.14 / DEC-21 diagnosis. Read-only. It changes no setting and no rule, and it chooses nothing.

Rule P3 said REJECT: with the cell it chose (VSPD_LEVEL_FPM 150, TREND_S 30) logic revision 2 gave 0 end errors (E) but a TAXI band that starts in the air
or leads to something else than TAKEOFF in 8.2 % of the 600 fresh flights (T or A; the bar says 1.0 %) and a TAXI band with 15 s or more at IAS 60 kt or more
in 4.0 % (L; +3.7 points, the bar says +0.5). This script looks at those TAXI bands on the same 600 flights and answers one question:
what are they? A dropout of IAS in level flight, a stop at another field and a take-off from there (a correct TAXI band that the flag A cannot tell
from a mistake), a slow stretch with a real low IAS, or something else.

    python scripts/phase_diag3.py    prints the report, writes docs/phase_validation/rev2_diag3.json

Flights. The 600 fresh DEV flights of Rule P3 (the same list, from scripts/phase_rule3.py). The review flights are not read. No HOLDOUT flight is opened (R14).
Values. Revision 2 with the settings file values and the cell of Rule P3 (GROUND_CONFIRM_S 30, VSPD_LEVEL_FPM 150, TREND_S 30), read from
docs/phase_validation/rev2_rule3.json. Nothing is chosen here. A rule that follows from this will be written and committed first,
and it will run on a new draw of DEV flights that neither Rule P, P2 nor P3 used.

A TAXI band is suspect if it has T, A or L:
  T  AltMSL moves by more than 300 ft inside the band, and the band does not start at second 0.
  A  the band is not the last one and the next band is not TAKEOFF.
  L  15 s or more of the band have IAS 60 kt or more.
The class of a suspect band comes from the AltMSL before and after it (pre = change over the 180 s before the condition began; post = change over the 180 s
after the band) and from IAS: 'dead' = at least 90 % of the slow seconds of the band (IAS below 40 kt) have a raw IAS of 0 or missing.
  start       the band begins at second 0 (the record starts in the air, or the first take-off is not TAKEOFF)
  level       |pre| < 100 ft and |post| < 100 ft: the aircraft flies on at the same altitude (a dropout of IAS, or a hover)
  stop-go     pre <= -100 ft and post >= 100 ft: it came down, stopped or slowed, and climbed away (a stop at another field, or a touch-and-go)
  down-level  pre <= -100 ft and |post| < 100 ft
  other       everything else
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
from scripts import phase_rule2 as r2  # noqa: E402
from scripts import phase_rule3 as r3  # noqa: E402

Stop = mp.Stop
PV = ROOT / "docs" / "phase_validation"
OUT_JSON = PV / "rev2_diag3.json"
RULE3_JSON = PV / "rev2_rule3.json"
SCHEMA = "phase_diag3/1"
PRE_POST_S = 180
STEP_FT = 100.0
DEAD_SHARE = 0.9
N_CASES = 3
CASE_BANDS = 14
CLASSES = ("start", "level", "stop-go", "down-level", "other")


def say(msg=""):
    print(msg, flush=True)


def _num(x):
    return float(x) if np.isfinite(x) else None


def band_facts(phase, alt, ias, alt_f, ias_f, fe, cfg):
    """One dict for each suspect TAXI band of one flight (see the header)."""
    n = len(phase)
    runs = ph.phase_segments(phase)
    out = []
    for k, (p, s, e) in enumerate(runs):
        if p != ph.TAXI:
            continue
        nxt = runs[k + 1][0] if k + 1 < len(runs) else None
        prv = runs[k - 1][0] if k > 0 else None
        seg = alt_f[s:e]
        seg = seg[np.isfinite(seg)]
        rng = float(seg.max() - seg.min()) if seg.size else 0.0
        fast = int(np.count_nonzero(np.isfinite(ias_f[s:e]) & (ias_f[s:e] >= r2.LATE_IAS_KT)))
        t_flag = int(s > 0 and rng > r2.TRAP_FT)
        a_flag = int(nxt is not None and nxt != ph.TAKEOFF)
        l_flag = int(fast >= r2.LATE_BAND_S)
        if not (t_flag or a_flag or l_flag):
            continue
        t0 = max(0, s - cfg.ground_confirm_s + 1)
        pre = alt_f[t0] - alt_f[max(0, t0 - PRE_POST_S)]
        post = alt_f[min(n - 1, e + PRE_POST_S)] - alt_f[e - 1] if e < n else float("nan")
        raw = ias[s:e]
        slow = ias_f[s:e] < cfg.ias_taxi_max_kt  # the seconds that made the TAXI condition (the last seconds of a band can be fast: the exit needs CONFIRM_S of them)
        dead = float(np.mean((raw[slow] == 0) | np.isnan(raw[slow]))) if slow.any() else 0.0
        iv = ias_f[s:e]
        iv = iv[np.isfinite(iv)]
        hv = alt_f[s:e] - fe
        hv = hv[np.isfinite(hv)]
        if s == 0:
            cls = "start"
        elif np.isfinite(pre) and np.isfinite(post) and abs(pre) < STEP_FT and abs(post) < STEP_FT:
            cls = "level"
        elif np.isfinite(pre) and np.isfinite(post) and pre <= -STEP_FT and post >= STEP_FT:
            cls = "stop-go"
        elif np.isfinite(pre) and np.isfinite(post) and pre <= -STEP_FT and abs(post) < STEP_FT:
            cls = "down-level"
        else:
            cls = "other"
        out.append(
            {
                "T": t_flag, "A": a_flag, "L": l_flag, "class": cls, "start_s": int(s), "len_s": int(e - s), "at": float(s / n),
                "prev": ph.PHASES[prv] if prv is not None else None, "next": ph.PHASES[nxt] if nxt is not None else None,
                "dead": dead, "ias_min": _num(iv.min()) if iv.size else None, "ias_med": _num(np.median(iv)) if iv.size else None,
                "ias_max": _num(iv.max()) if iv.size else None, "fast_s": fast, "alt_range": rng, "pre": _num(pre), "post": _num(post),
                "h_med": _num(np.median(hv)) if hv.size else None,
            }
        )
    return out


def case_bands(phase, ias_f, alt_f, fe):
    out = []
    for p, s, e in ph.phase_segments(phase)[:CASE_BANDS]:
        iv = ias_f[s:e]
        iv = iv[np.isfinite(iv)]
        out.append([ph.PHASES[p], int(s), int(e - s), _num(iv.min()) if iv.size else None, _num(np.median(iv)) if iv.size else None, _num(alt_f[s] - fe)])
    return out


def diagnose_flight(alt, ias, vs, cfg):
    alt, ias, vs = (np.asarray(a, dtype=np.float64) for a in (alt, ias, vs))
    alt_f, ias_f = ph._ffill1d(alt), ph._ffill1d(ias)
    fe = float(ph._field_elevation(alt, cfg.field_window_s)[-1]) if alt.size else float("nan")
    phase = ph.segment_phases(alt, ias, vs, cfg)
    bands = band_facts(phase, alt, ias, alt_f, ias_f, fe, cfg)
    raw_ok = ias[np.isfinite(ias)]
    return {
        "rows": int(alt.size), "bands": bands, "ias_never_40": int(raw_ok.size > 0 and float(raw_ok.max()) < 40.0),
        "ias_missing_share": float(np.mean(np.isnan(ias))) if ias.size else 0.0, "ias_zero_share": float(np.mean(ias == 0)) if ias.size else 0.0,
        "case": case_bands(phase, ias_f, alt_f, fe) if bands else None,
    }


def _pct(a, b):
    return f"{100.0 * a / b:.1f}%" if b else "0.0%"


def summarize(facts, ids):
    flights = [facts[i] for i in ids]
    n = len(flights)
    bands = [b for f in flights for b in f["bands"]]
    has = lambda key: sum(1 for f in flights if any(b[key] for b in f["bands"]))  # noqa: E731
    by_class = Counter(b["class"] for b in bands)
    flights_by_class = {c: sum(1 for f in flights if any(b["class"] == c for b in f["bands"])) for c in CLASSES}
    flag_by_class = {c: {k: sum(1 for b in bands if b["class"] == c and b[k]) for k in ("T", "A", "L")} for c in CLASSES}
    dead_by_class = {c: sum(1 for b in bands if b["class"] == c and b["dead"] >= DEAD_SHARE) for c in CLASSES}
    slow_by_class = {c: sum(1 for b in bands if b["class"] == c and b["dead"] < DEAD_SHARE and b["ias_med"] is not None and b["ias_med"] >= 5.0) for c in CLASSES}
    nxt = Counter(b["next"] for b in bands)
    prv = Counter(b["prev"] for b in bands)
    return {
        "n_flights": n, "flights_with_suspect": sum(1 for f in flights if f["bands"]), "flights_T": has("T"), "flights_A": has("A"), "flights_L": has("L"),
        "flights_T_or_A": sum(1 for f in flights if any(b["T"] or b["A"] for b in f["bands"])), "n_bands": len(bands), "bands_by_class": dict(by_class),
        "flights_by_class": flights_by_class, "flags_by_class": flag_by_class, "dead_by_class": dead_by_class, "slow_by_class": slow_by_class,
        "next": dict(nxt), "prev": dict(prv), "ias_never_40": sum(f["ias_never_40"] for f in flights),
        "ias_mostly_missing": sum(1 for f in flights if f["ias_missing_share"] > 0.5), "ias_mostly_zero": sum(1 for f in flights if f["ias_zero_share"] > 0.5),
        "len_q": [float(x) for x in np.percentile([b["len_s"] for b in bands], [25, 50, 75])] if bands else [],
        "at_q": [float(x) for x in np.percentile([b["at"] for b in bands], [25, 50, 75])] if bands else [],
    }


def report(summ, cases, log=say):
    n = summ["n_flights"]
    log(f"Flights: {n}. With at least one suspect TAXI band: {summ['flights_with_suspect']} ({_pct(summ['flights_with_suspect'], n)}).")
    log(f"  T: {summ['flights_T']}   A: {summ['flights_A']}   T or A: {summ['flights_T_or_A']} ({_pct(summ['flights_T_or_A'], n)})   L: {summ['flights_L']} ({_pct(summ['flights_L'], n)})")
    log(f"  suspect bands: {summ['n_bands']}   length of a band, quartiles (s): {summ['len_q']}   position in the flight, quartiles: {[round(x, 2) for x in summ['at_q']]}")
    log("")
    log("   class        bands  flights   with T   with A   with L   IAS dead   IAS slow (median 5 kt or more)")
    for c in CLASSES:
        f = summ["flags_by_class"][c]
        log(f"   {c:<11s} {summ['bands_by_class'].get(c, 0):>6d} {summ['flights_by_class'][c]:>8d} {f['T']:>8d} {f['A']:>8d} {f['L']:>8d} {summ['dead_by_class'][c]:>10d} {summ['slow_by_class'][c]:>10d}")
    log("")
    log(f"   phase before the suspect bands: {summ['prev']}")
    log(f"   phase after them:               {summ['next']}")
    log(f"   flights whose IAS never reaches 40 kt: {summ['ias_never_40']}   with IAS missing in more than half of the rows: {summ['ias_mostly_missing']}   with IAS 0 in more than half: {summ['ias_mostly_zero']}")
    log("")
    log("   class: start = at second 0; level = same altitude before and after (+-100 ft); stop-go = came down 100 ft or more, climbs 100 ft or more after; down-level = came down, level after.")
    log("   dead = 90 % or more of the slow seconds of the band (IAS under 40 kt) have a raw IAS of 0 or missing.")
    for cls, mi, bands in cases:
        log("")
        log(f"Case file, class {cls}, Master Index {mi}: [phase, start s, length s, IAS min, IAS median, height above the first field]")
        for b in bands:
            log("   " + str([x if not isinstance(x, float) else round(x, 1) for x in b]))


def run(*, cache_dir=None, header_path=None, splits_path=None, channels_path=None, config_path=None, constants_path=None, rule3_path=None, out_path=None, n=r3.N_DEFAULT,
        first_n=None, second_n=None, log=say):
    n_review, _, _ = mp.load_review_constants(constants_path)
    first_n = first_n or r3.pw.N_DEFAULT
    second_n = second_n or r2.N_DEFAULT
    config_path = Path(config_path or ph.DEFAULT_CONFIG)
    th = yaml.safe_load(config_path.read_text(encoding="utf-8"))["thresholds"]
    if int(th.get("LOGIC_REV", 1)) != 1:
        raise Stop("configs/phases.yaml is logic revision 2 already; this diagnosis looks at what revision 2 does to a revision 1 file")
    rp = Path(rule3_path or RULE3_JSON)
    if not rp.is_file():
        raise Stop(f"{rp} is missing. Run scripts/phase_rule3.py first.")
    rule3 = __import__("json").loads(rp.read_text(encoding="utf-8"))
    if rule3.get("schema") != r3.SCHEMA:
        raise Stop(f"{rp} is not a Rule P3 result")
    cell = (int(rule3["chosen"]["VSPD_LEVEL_FPM"]), int(rule3["chosen"]["TREND_S"]))
    base = {k: th[k] for k in ph.THRESHOLD_KEYS}
    cfg = ph.PhaseConfig.from_thresholds({**base, "LOGIC_REV": 2, "GROUND_CONFIRM_S": r3.GROUND_CONFIRM_S, "TREND_S": cell[1], "VSPD_LEVEL_FPM": cell[0]})
    store = ng.NgafidStore(cache_dir, header_path, splits_path, channels_path)
    if set(store.dev) & store.holdout:
        raise Stop("a HOLDOUT flight is in the DEV list")
    ids = r3.fresh_ids(store.dev, n_review, n, first_n, second_n)
    if not ids:
        raise Stop("no fresh DEV flights")
    if ids != [int(i) for i in rule3["sample"]["ids"]]:
        raise Stop("the fresh flights are not the list that Rule P3 measured (another data set or another draw). Nothing was read.")
    if set(ids) & store.holdout:
        raise Stop("a HOLDOUT flight is in the sample")
    cols = [store.channels.index(c) for c in ph.COLUMNS]
    log(f"Phase diagnosis, part 3. The {len(ids)} fresh DEV flights of Rule P3, with revision 2 at VSPD_LEVEL_FPM {cell[0]} and TREND_S {cell[1]}. HOLDOUT flights are not opened.")
    facts = {}
    for k, mi in enumerate(ids, 1):
        fl = store.load(mi)
        alt, ias, vs = (np.where(fl.nan_mask[:, c], np.nan, fl.x[:, c]) for c in cols)
        facts[mi] = diagnose_flight(alt, ias, vs, cfg)
        if k % 100 == 0 and k != len(ids):
            log(f"  {k} of {len(ids)} flights done")
    summ = summarize(facts, ids)
    cases = []
    for cls in ("level", "stop-go", "other", "down-level", "start"):
        got = [(cls, mi, facts[mi]["case"]) for mi in ids if facts[mi]["case"] and any(b["class"] == cls for b in facts[mi]["bands"])]
        cases += got[:N_CASES]
    out = {
        "schema": SCHEMA, "cell": {"VSPD_LEVEL_FPM": cell[0], "TREND_S": cell[1]}, "config_sha256": st.sha256_file(config_path),
        "phases_py_sha256": st.sha256_file(Path(ph.__file__)), "rule3_sha256": st.sha256_file(rp), "summary": summ,
        "cases": [{"class": c, "master_index": mi, "bands": b} for c, mi, b in cases],
    }
    st.write_json_atomic(out_path or OUT_JSON, out)
    log("")
    report(summ, cases, log)
    log("")
    log(f"Written: {out_path or OUT_JSON}")
    return out


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    try:
        run()
    except (Stop, ValueError, KeyError, FileNotFoundError) as e:
        print(f"STOP: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
