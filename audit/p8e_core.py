"""P8.16 and P8.17: the clean audit of the F* out-of-fold data (DEC-65). NumPy only; no model, no GPU, no file is read here.

Everything here calls the locked code of P8a. Nothing is a new statistic:
  class_statistics, audit_set, summarize_m   audit.p8_instances   (z, R_eff, loudness ratio, matched-pair drop, n_before, m)
  table_p8a, status                          audit.status          (Table P8-A with the locked thresholds)

One fold = the VAL part of a DEV fold, run through the F* seed-0 model of that fold (runs/P8_oof/F_dev<k>.npz). Its arrays:
  ids (n,) master indices, y (n,) 1 before / 0 after, y_class (n,) 1..19 for before-flights and 0 for after-flights, prob (n,) fp32 probability,
  R (n, d), m (n,) per-flight monitoring share of the integrated gradients (nan if undefined), rel (n,) completeness error of that flight.
  table: the flight table of P8.4, dtw: the DTW file of the fold (dtw, before_ids, after_ids, n_points).
"""
from __future__ import annotations

import math

import numpy as np

from audit import excess_overlap as eo
from audit import matched_pairs as mp
from audit import p8_instances as pi
from audit import p8_metrics as pm
from audit import preconditions as pre
from audit import status as st

SCHEMA = "p8_clean/1"
DEC = "DEC-65"
STATUSES = (st.VALIDATED, st.CONTEXT_DRIVEN, st.INCONCLUSIVE)
FLAG_THRESHOLD = pm.THRESHOLD
GROUPINGS = ("all", "by_fold", "by_label", "by_flag")


# ------------------------------------------------------------------------------------------------ input arrays
def make_fold(fold, ids, y, y_class, prob, R, m, rel, table, dtw_file):
    """The arrays of one fold, checked. Raises ValueError on a shape or label problem."""
    ids = np.asarray(ids).astype(np.int64)
    y = np.asarray(y).astype(np.int64)
    y_class = np.asarray(y_class).astype(np.int64)
    prob = np.asarray(prob, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    rel = np.asarray(rel, dtype=np.float64)
    n = ids.size
    for name, a in (("y", y), ("y_class", y_class), ("prob", prob), ("m", m), ("rel", rel)):
        if a.shape != (n,):
            raise ValueError(f"fold {fold}: {name} has shape {a.shape}, expected ({n},)")
    if R.ndim != 2 or R.shape[0] != n:
        raise ValueError(f"fold {fold}: R has shape {R.shape}, expected ({n}, d)")
    if np.unique(ids).size != n:
        raise ValueError(f"fold {fold}: the flight ids are not unique")
    if not set(np.unique(y).tolist()) <= {0, 1} or not ((y == 1).any() and (y == 0).any()):
        raise ValueError(f"fold {fold}: y must hold both labels 0 and 1")
    if (y_class[y == 0] != 0).any() or (y_class[y == 1] < 1).any():
        raise ValueError(f"fold {fold}: y_class must be 0 for after-flights and 1 or more for before-flights")
    if not np.isfinite(prob).all() or prob.min() < 0 or prob.max() > 1:
        raise ValueError(f"fold {fold}: prob must be finite and in [0, 1]")
    return {"fold": int(fold), "ids": ids, "y": y, "y_class": y_class, "prob": prob, "R": R, "m": m, "rel": rel, "table": table, "dtw": dtw_file}


def dtw_problems(fd):
    """Why the DTW file of a fold cannot serve its flights: every flight with a profile must be a before- or an after-row of the table. [] = fine."""
    pos = {int(m): r for r, m in enumerate(fd["table"]["ids"])}
    ok = np.asarray(fd["table"]["ok_profile"]).astype(bool)
    bset = {int(i) for i in fd["dtw"]["before_ids"]}
    aset = {int(i) for i in fd["dtw"]["after_ids"]}
    out, absent = [], [int(i) for i in fd["ids"] if int(i) not in pos]
    if absent:
        out.append(f"{len(absent)} flights are not in the flight table (first: {absent[:3]})")
    miss_b = [int(i) for i, y in zip(fd["ids"], fd["y"]) if y == 1 and int(i) in pos and ok[pos[int(i)]] and int(i) not in bset]
    miss_a = [int(i) for i, y in zip(fd["ids"], fd["y"]) if y == 0 and int(i) in pos and ok[pos[int(i)]] and int(i) not in aset]
    if miss_b:
        out.append(f"{len(miss_b)} before-flights with a profile are not in the DTW table (first: {miss_b[:3]})")
    if miss_a:
        out.append(f"{len(miss_a)} after-flights with a profile are not in the DTW table (first: {miss_a[:3]})")
    return out


# ------------------------------------------------------------------------------------------------ one audit
def _not_run(label, base, reason):
    """Table P8-A step 1: n_before below MIN_CLASS_FLIGHTS gives INCONCLUSIVE whatever the other numbers are, so the verdict is the table's own."""
    return {**base, "label": label, "audited": False, "reason": reason, "class_audit": st.INCONCLUSIVE, "step": 1, "status": st.INCONCLUSIVE, "stats": None, "m": None}


def audit_subset(fd, sel, c, th, sigma_oat, sigma_dur, label, seed=0):
    """One class audit on the flights `sel` (bool mask over the fold). Returns the entry of the record.

    audited False: fewer than MIN_CLASS_FLIGHTS before-flights (or no after-flight) among the audit rows; the entry is INCONCLUSIVE at step 1.
    audited True: z, R_eff, loudness, matched-pair drop, n_before from audit.p8_instances.class_statistics; m = median of the per-flight m over the
    before-flights of the audit rows; class_audit, step and status from Table P8-A.
    """
    sel = np.asarray(sel, dtype=bool)
    ids_s, y_s = fd["ids"][sel], fd["y"][sel]
    a, _ = pi.audit_set(ids_s, y_s, fd["table"])
    n_b, n_a = int((y_s[a] == 1).sum()), int((y_s[a] == 0).sum())
    base = {"n_set": int(sel.sum()), "n_before_raw": int((y_s == 1).sum()), "n_rows": int(a.size), "n_before": n_b, "n_after": n_a}
    mn = int(c["MIN_CLASS_FLIGHTS"])
    if n_b < mn:
        return _not_run(label, base, f"{n_b} before-flights among the audit rows, fewer than MIN_CLASS_FLIGHTS {mn} (Table P8-A step 1)")
    if n_a < 1:
        return _not_run(label, base, "no after-flight among the audit rows")
    stats, a2 = pi.class_statistics(fd["R"][sel], y_s, fd["prob"][sel], ids_s, fd["table"], fd["dtw"], c, sigma_oat, sigma_dur, seed=seed)
    pos = np.flatnonzero(sel)[a2]
    bef = pos[fd["y"][pos] == 1]
    msum = pi.summarize_m(fd["m"][bef], fd["rel"][bef], float(c["IG_COMPLETENESS_TOL"]))
    v = st.table_p8a(stats["z"], stats["mp_drop"], stats["r_eff"], stats["loudness"], stats["n_before"], msum["median"], th, mn, float(c["ATTR_BAND"]))
    return {**base, "label": label, "audited": True, "reason": None, "stats": stats, "m": msum, "class_audit": v["class_audit"], "step": int(v["step"]), "status": v["status"]}


def matched_positions(ids_a, y_a, op_a, dtw_file, sigma_oat, sigma_dur, keep_quantile):
    """Positions (into the audit rows) of the matched flights of one set: the same pairs as audit.p8_instances.matched_pair_stats, with the rows returned."""
    ids_a = np.asarray(ids_a).astype(np.int64)
    y_a = np.asarray(y_a).astype(int)
    pb, pa_ = np.flatnonzero(y_a == 1), np.flatnonzero(y_a == 0)
    brow = {int(m): r for r, m in enumerate(dtw_file["before_ids"])}
    acol = {int(m): r for r, m in enumerate(dtw_file["after_ids"])}
    try:
        rb = np.array([brow[int(i)] for i in ids_a[pb]], dtype=np.int64)
        ca = np.array([acol[int(i)] for i in ids_a[pa_]], dtype=np.int64)
    except KeyError as e:
        raise ValueError(f"flight {e.args[0]} is not in the DTW table of the fold (as before- or after-flight)") from None
    sub = np.asarray(dtw_file["dtw"])[np.ix_(rb, ca)]
    from audit import p8_flights as pf

    k_oat, k_dur = pf.SUMMARY_NAMES.index("oat_mean"), pf.SUMMARY_NAMES.index("duration")
    dist = mp.combine(sub, op_a[pb, k_oat], op_a[pa_, k_oat], op_a[pb, k_dur], op_a[pa_, k_dur], sigma_oat, sigma_dur, int(dtw_file["n_points"]))
    sel = mp.select_pairs(dist, keep_quantile)
    rows, cols = mp.matched_flights(sel)
    return np.concatenate([pb[rows], pa_[cols]]).astype(np.int64), {"n_pairs": int(rows.size), "threshold": float(sel["threshold"])}


def pooled_audit(folds, c, th, sigma_oat, sigma_dur, seed=0):
    """One audit of the stacked audit rows of all folds ("pooled over four fold models", DEC-65 (g)). Never read by a rule."""
    parts = []
    for fd in folds:
        a, op_a = pi.audit_set(fd["ids"], fd["y"], fd["table"])
        matched, info = matched_positions(fd["ids"][a], fd["y"][a], op_a, fd["dtw"], sigma_oat, sigma_dur, float(c["MATCH_KEEP_QUANTILE"]))
        parts.append((fd, a, op_a, matched, info))
    S = np.concatenate([fd["R"][a] for fd, a, _, _, _ in parts])
    y = np.concatenate([fd["y"][a] for fd, a, _, _, _ in parts])
    prob = np.concatenate([fd["prob"][a] for fd, a, _, _, _ in parts])
    op = np.concatenate([op_a for _, _, op_a, _, _ in parts])
    m_all = np.concatenate([fd["m"][a] for fd, a, _, _, _ in parts])
    rel_all = np.concatenate([fd["rel"][a] for fd, a, _, _, _ in parts])
    offsets = np.cumsum([0] + [a.size for _, a, _, _, _ in parts])[:-1]
    matched = np.concatenate([mm + off for (_, _, _, mm, _), off in zip(parts, offsets)])
    ex = eo.excess_overlap(S, y, int(c["OVERLAP_K"]), int(c["N_PERM_AUDIT"]), seed=seed)
    pr = pre.preconditions(S, op, ex["w"])
    drop = pm.matched_pair_drop(y, prob, matched)
    msum = pi.summarize_m(m_all[y == 1], rel_all[y == 1], float(c["IG_COMPLETENESS_TOL"]))
    n_before = int((y == 1).sum())
    v = st.table_p8a(float(ex["z"]), float(drop), float(pr["r_eff"]), float(pr["loudness"]), n_before, msum["median"], th, int(c["MIN_CLASS_FLIGHTS"]), float(c["ATTR_BAND"]))
    stats = {"n_rows": int(y.size), "n_before": n_before, "n_after": int((y == 0).sum()), "z": float(ex["z"]), "O": float(ex["O"]), "O_null_mean": float(ex["O_null_mean"]),
             "O_null_sd": float(ex["O_null_sd"]), "excess": float(ex["excess"]), "k": int(ex["k"]), "n_perm": int(ex["n_perm"]), "r_eff": float(pr["r_eff"]),
             "loudness": float(pr["loudness"]), "ridge_alpha": float(pr["ridge_alpha"]), "mp_drop": float(drop), "ba_all": pm.balanced_accuracy(y, prob),
             "ba_matched": pm.balanced_accuracy(y[matched], prob[matched]), "n_matched_flights": int(matched.size), "n_pairs": int(sum(i["n_pairs"] for *_, i in parts)),
             "n_pairs_by_fold": {int(fd["fold"]): int(i["n_pairs"]) for fd, _, _, _, i in parts}}
    return {"label": "pooled over four fold models", "audited": True, "reason": None, "n_folds": len(parts), "stats": stats, "m": msum, "class_audit": v["class_audit"],
            "step": int(v["step"]), "status": v["status"], "note": "the four models have different R spaces; a summary, not a test of one representation; no rule reads it (DEC-64 e, DEC-65 g)"}


# ------------------------------------------------------------------------------------------------ flight status
def flight_statuses(m, class_audit, th, attr_band):
    """The status of every flight of a fold: Table P8-A steps 4 to 6 with the flight's own m after the binary-task class audit of its fold (D22)."""
    return np.array([st.status(class_audit, float(x), th, attr_band) for x in np.asarray(m, dtype=np.float64)], dtype=object)


def count_statuses(status, mask=None):
    s = np.asarray(status, dtype=object)
    if mask is not None:
        s = s[np.asarray(mask, dtype=bool)]
    out = {k: int((s == k).sum()) for k in STATUSES}
    out["n"] = int(s.size)
    return out


def status_counts(rows):
    """Counts for the five fixed groupings of DEC-65 (f): overall, by fold, by label, by flag. rows: dict of arrays fold, y, prob, status."""
    fold, y, prob, stt = (np.asarray(rows[k]) for k in ("fold", "y", "prob", "status"))
    flag = prob >= FLAG_THRESHOLD
    return {
        "all": count_statuses(stt),
        "by_fold": {str(int(k)): count_statuses(stt, fold == k) for k in sorted(set(fold.tolist()))},
        "by_label": {"before": count_statuses(stt, y == 1), "after": count_statuses(stt, y == 0)},
        "by_flag": {"flagged": count_statuses(stt, flag), "not_flagged": count_statuses(stt, ~flag)},
    }


# ------------------------------------------------------------------------------------------------ the whole clean audit
def audit_fold(fd, c, th, sigma_oat, sigma_dur, seed=0, log=print):
    """The audits of one fold. Returns (record, status array of its flights)."""
    n = fd["ids"].size
    k = fd["fold"]
    log(f"fold {k}: binary-task class audit ({n} flights)")
    binary = audit_subset(fd, np.ones(n, dtype=bool), c, th, sigma_oat, sigma_dur, "binary task", seed)
    classes = []
    for cl in sorted(set(fd["y_class"][fd["y"] == 1].tolist())):
        sel = (fd["y_class"] == cl) | (fd["y"] == 0)
        e = audit_subset(fd, sel, c, th, sigma_oat, sigma_dur, f"class {cl}", seed)
        e["class"] = int(cl)
        classes.append(e)
        log(f"fold {k}: class {cl}: {e['n_before']} before-flights among the audit rows -> {e['class_audit']} ({e['status']})")
    stt = flight_statuses(fd["m"], binary["class_audit"], th, float(c["ATTR_BAND"]))
    rec = {"fold": int(k), "n": int(n), "n_before": int((fd["y"] == 1).sum()), "n_after": int((fd["y"] == 0).sum()),
           "auroc": pm.auroc(fd["y"], fd["prob"]), "ba": pm.balanced_accuracy(fd["y"], fd["prob"]),
           "n_m_defined": int(np.isfinite(fd["m"]).sum()), "binary_task": binary, "classes": classes, "status_counts": count_statuses(stt)}
    return rec, stt


def verdict_counts(entries):
    """{status: number of entries} over a list of audit entries (folds of one row of Table AU1)."""
    out = {k: 0 for k in STATUSES}
    for e in entries:
        out[e["status"]] += 1
    out["n"] = len(entries)
    return out


def run_clean_audit(folds, c, th, sigma_oat, sigma_dur, seed=0, log=print):
    """The clean audit of DEC-65. folds: list of make_fold dicts (all four DEV folds). Returns (record, flight rows).

    record: per fold the binary-task audit and the class audits, the number of folds per status for the binary task and for each class, the pooled summary,
    the status counts of the five groupings. flight rows: dict of arrays (the content of docs/results/P8_flight_status.csv).
    """
    per_fold, statuses = [], []
    for fd in folds:
        rec, stt = audit_fold(fd, c, th, sigma_oat, sigma_dur, seed, log)
        per_fold.append(rec)
        statuses.append(stt)
    log("pooled over four fold models")
    pooled = pooled_audit(folds, c, th, sigma_oat, sigma_dur, seed)
    rows = {
        "master_index": np.concatenate([fd["ids"] for fd in folds]), "fold": np.concatenate([np.full(fd["ids"].size, fd["fold"]) for fd in folds]),
        "y": np.concatenate([fd["y"] for fd in folds]), "y_class": np.concatenate([fd["y_class"] for fd in folds]),
        "prob": np.concatenate([fd["prob"] for fd in folds]), "m": np.concatenate([fd["m"] for fd in folds]), "status": np.concatenate(statuses),
    }
    by_class = {}
    for cl in sorted({e["class"] for r in per_fold for e in r["classes"]}):
        ent = [(r["fold"], e) for r in per_fold for e in r["classes"] if e["class"] == cl]
        by_class[str(cl)] = {"n_folds_present": len(ent), "n_folds_audited": sum(1 for _, e in ent if e["audited"]), "verdicts": verdict_counts([e for _, e in ent])}
    rec = {
        "schema": SCHEMA, "decision": DEC, "folds": per_fold, "binary_task_folds": verdict_counts([r["binary_task"] for r in per_fold]), "by_class": by_class,
        "pooled": pooled, "status_counts": status_counts(rows),
        "identity_probe": {"available": False, "reason": "the group key of NGAFID here is 'predefined' (the group is the predefined fold); there is no aircraft ID (DEC-59 b, P8.17)"},
    }
    return rec, rows


def finite(v):
    return v is not None and not (isinstance(v, float) and (math.isnan(v) or math.isinf(v)))
