"""P8.8. Table P8-A, one test per row and per edge."""
import math

import pytest

from audit import p8_constants as pc
from audit import status as st

TH = dict(Z_STAR=1.96, REFF_STAR=10, LOUD_STAR=1.3, DELTA_STAR=0.05, TAU_STAR=0.5)
C = pc.constants()
MIN, BAND = C["MIN_CLASS_FLIGHTS"], C["ATTR_BAND"]


def run(z=0.0, mp_drop=0.0, r_eff=20.0, loud=2.0, n=500, m=0.9, th=TH):
    return st.table_p8a(z, mp_drop, r_eff, loud, n, m, th, MIN, BAND)


def test_row1_preconditions_make_everything_inconclusive_even_with_a_huge_z():
    for kw in (dict(r_eff=10.0), dict(r_eff=3.0), dict(loud=1.3), dict(loud=0.2), dict(n=MIN - 1)):
        r = run(z=50.0, mp_drop=0.9, **kw)
        assert (r["class_audit"], r["step"], r["status"]) == ("INCONCLUSIVE", 1, "INCONCLUSIVE"), kw


def test_row1_boundaries_are_at_or_below_and_strictly_above():
    assert run(r_eff=10.0001)["class_audit"] == "PASS"
    assert run(loud=1.3001)["class_audit"] == "PASS"
    assert run(n=MIN)["class_audit"] == "PASS"  # fewer than MIN fails, MIN itself passes


def test_row2_fail_on_z_or_matched_pair_drop():
    r = run(z=1.96)
    assert (r["class_audit"], r["step"], r["status"]) == ("FAIL", 2, "CONTEXT-DRIVEN")
    r = run(mp_drop=0.0501)
    assert (r["class_audit"], r["status"]) == ("FAIL", "CONTEXT-DRIVEN")
    assert run(z=1.9599, mp_drop=0.05)["class_audit"] == "PASS"  # z strictly below Z*, drop not strictly above DELTA*


def test_rows_4_to_6_read_m_after_a_pass():
    assert run(m=0.5)["status"] == "INCONCLUSIVE" and run(m=0.5)["step"] == 4
    assert run(m=0.5499)["status"] == "INCONCLUSIVE" and run(m=0.4501)["status"] == "INCONCLUSIVE"
    r = run(m=0.55)  # |m - TAU| = 0.05 is not < ATTR_BAND, and m >= TAU
    assert (r["class_audit"], r["step"], r["status"]) == ("PASS", 5, "VALIDATED")
    r = run(m=0.45)
    assert (r["class_audit"], r["step"], r["status"]) == ("PASS", 6, "CONTEXT-DRIVEN")


def test_a_failed_class_audit_does_not_read_m():
    assert run(z=3.0, m=0.99)["status"] == "CONTEXT-DRIVEN"
    assert run(z=3.0, m=float("nan"))["status"] == "CONTEXT-DRIVEN"


def test_missing_numbers_are_inconclusive_never_pass():
    assert run(r_eff=float("nan"))["status"] == "INCONCLUSIVE"
    assert run(loud=float("nan"))["status"] == "INCONCLUSIVE"
    assert run(z=float("nan"))["status"] == "INCONCLUSIVE"
    assert run(mp_drop=float("nan"))["status"] == "INCONCLUSIVE"
    assert run(m=float("nan"))["status"] == "INCONCLUSIVE" and run(m=float("nan"))["class_audit"] == "PASS"
    assert run(m=None)["status"] == "INCONCLUSIVE"


def test_infinite_loudness_and_z_are_numbers():
    assert run(loud=math.inf)["class_audit"] == "PASS"
    assert run(z=math.inf)["class_audit"] == "FAIL"


def test_the_three_labels_are_the_plan_words():
    assert (st.VALIDATED, st.CONTEXT_DRIVEN, st.INCONCLUSIVE) == ("VALIDATED", "CONTEXT-DRIVEN", "INCONCLUSIVE")
