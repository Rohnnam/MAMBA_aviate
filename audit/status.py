"""P8.8. Table P8-A, the status rules of the audit (PLAN P8.8, D21, D22, DEC-59 (g)). Pure Python. No NumPy needed.

Rules, in order (thresholds Z*, REFF*, LOUD*, DELTA*, TAU*; constants MIN_CLASS_FLIGHTS and ATTR_BAND):

  1  R_eff <= REFF*, or loudness ratio <= LOUD*, or before-flights < MIN_CLASS_FLIGHTS    class audit INCONCLUSIVE   status INCONCLUSIVE
  2  z >= Z*, or matched-pair BA drop > DELTA*                                              class audit FAIL           status CONTEXT-DRIVEN
  3  otherwise                                                                               class audit PASS           go to 4
  4  |m - TAU*| < ATTR_BAND                                                                  PASS                       status INCONCLUSIVE
  5  m >= TAU*                                                                               PASS                       status VALIDATED
  6  m < TAU*                                                                                PASS                       status CONTEXT-DRIVEN

A number that is not finite (nan) where a rule needs it makes the step it belongs to INCONCLUSIVE (DEC-59 (g)): R_eff, loudness
and the count belong to step 1; z and the matched-pair drop to step 2 (a missing z or drop is INCONCLUSIVE, not PASS); m to step 4.
"""
from __future__ import annotations

import math

VALIDATED = "VALIDATED"
CONTEXT_DRIVEN = "CONTEXT-DRIVEN"
INCONCLUSIVE = "INCONCLUSIVE"
PASS = "PASS"
FAIL = "FAIL"


def _bad(v):
    return v is None or (isinstance(v, float) and not math.isfinite(v))


def class_audit(z, mp_drop, r_eff, loudness, n_before, th, min_class_flights):
    """Steps 1 to 3. Returns (class_audit, step) with class_audit in PASS / FAIL / INCONCLUSIVE and the step (1, 2 or 3) that decided.

    th: dict with Z_STAR, REFF_STAR, LOUD_STAR, DELTA_STAR (TAU_STAR is not used here).
    """
    # step 1: the preconditions. inf is a legal loudness (the label direction has no variance); nan is not.
    if _bad(r_eff) or loudness is None or (isinstance(loudness, float) and math.isnan(loudness)):
        return INCONCLUSIVE, 1
    if r_eff <= th["REFF_STAR"] or loudness <= th["LOUD_STAR"] or n_before < min_class_flights:
        return INCONCLUSIVE, 1
    # step 2: the confound tests. z = +inf is a legal "very large"; nan is missing.
    if z is None or (isinstance(z, float) and math.isnan(z)) or _bad(mp_drop):
        return INCONCLUSIVE, 2
    if z >= th["Z_STAR"] or mp_drop > th["DELTA_STAR"]:
        return FAIL, 2
    return PASS, 3


def _in_band(m, tau, attr_band):
    """|m - TAU*| < ATTR_BAND. The difference is rounded to 12 decimals first, so that m = 0.45 with TAU* 0.5 and band 0.05 is on the
    edge (not inside) as it is on paper, whatever the last bit of the float difference is."""
    return round(abs(m - tau), 12) < attr_band


def status(audit, m, th, attr_band):
    """Steps 4 to 6 for a class audit result. FAIL gives CONTEXT-DRIVEN, INCONCLUSIVE gives INCONCLUSIVE; PASS reads m."""
    if audit == INCONCLUSIVE:
        return INCONCLUSIVE
    if audit == FAIL:
        return CONTEXT_DRIVEN
    if _bad(m):
        return INCONCLUSIVE
    if _in_band(m, th["TAU_STAR"], attr_band):
        return INCONCLUSIVE
    return VALIDATED if m >= th["TAU_STAR"] else CONTEXT_DRIVEN


def table_p8a(z, mp_drop, r_eff, loudness, n_before, m, th, min_class_flights, attr_band):
    """The whole table. Returns dict: class_audit, step (1 to 3, or 4 to 6 when the class audit passed), status."""
    audit, step = class_audit(z, mp_drop, r_eff, loudness, n_before, th, min_class_flights)
    st = status(audit, m, th, attr_band)
    if audit == PASS:
        if _bad(m) or _in_band(m, th["TAU_STAR"], attr_band):
            step = 4
        else:
            step = 5 if m >= th["TAU_STAR"] else 6
    return {"class_audit": audit, "step": step, "status": st}
