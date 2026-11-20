"""P9.5, G9.3: the envelope checker, on made-up limits (the real file holds the user's values after P9.4 and must stay valid)."""
import copy
import math

import numpy as np
import pytest

from grounding import envelopes as ev

CH = ev.channel_info()


def cfg(*limits, enabled=True, doc="made-up document for tests"):
    return {"schema": "envelopes_c172s/1", "enabled": enabled, "source_document": doc, "limits": list(limits)}


def lim(channel="E1 OilT", kind="max", value=100.0, unit="degF", sec="2", page="9", **kw):
    d = {"channel": channel, "kind": kind, "value": value, "unit": unit, "poh_section": sec, "poh_page": page}
    d.update(kw)
    return d


def test_the_real_file_is_valid_and_its_gate_is_decided_by_its_content():
    c = ev.load()
    assert ev.validate(c, CH) == []
    probs = ev.gate_g93(c, CH)
    if c["enabled"] is False:
        assert probs == []
    elif not c["limits"]:
        assert any("no limit is entered" in p for p in probs)
    else:
        assert probs == [] or all("is empty" in p for p in probs)
    r = ev.check_flight(c, {k: np.zeros(5) for k in CH})
    assert r == "not configured" or isinstance(r, list)


def test_disabled_or_empty_is_not_configured():
    assert ev.check_flight(cfg(lim(), enabled=False), {"E1 OilT": [999.0]}) == "not configured"
    assert ev.check_flight(cfg(), {}) == "not configured"


def test_max_and_min_and_worst_value_and_strings():
    c = cfg(lim("E1 OilT", "max", 100.0, "degF", "2", "9"), lim("E1 OilP", "min", 20.0, "psi", "2", "10"))
    f = {"E1 OilT": [90, 101, 105, 99, 120, 80], "E1 OilP": [50, 40, 19, 18.5, 30, 60]}
    r = ev.check_flight(c, f)
    assert [v["channel"] for v in r] == ["E1 OilT", "E1 OilP"]
    assert r[0] == {"channel": "E1 OilT", "value": 120.0, "limit": "max 100 degF", "source": "POH 172S §2 p.9"}
    assert r[1] == {"channel": "E1 OilP", "value": 18.5, "limit": "min 20 psi", "source": "POH 172S §2 p.10"}
    assert all(sorted(v) == sorted(["channel", "value", "limit", "source"]) for v in r)
    assert isinstance(r[0]["value"], float) and isinstance(r[0]["limit"], str)


def test_a_value_on_the_limit_is_not_a_violation():
    assert ev.check_flight(cfg(lim(value=100.0)), {"E1 OilT": [100.0, 100.0]}) == []
    assert ev.check_flight(cfg(lim(kind="min", value=100.0)), {"E1 OilT": [100.0]}) == []


def test_duration_filter_at_1hz_and_at_other_rates():
    c = cfg(lim(value=100.0, min_duration_s=3))
    x = {"E1 OilT": [101, 101, 90, 102, 103, 104, 90]}
    r = ev.check_flight(c, x)                 # the run of three (102 to 104) counts, the run of two does not
    assert [v["value"] for v in r] == [104.0]
    assert ev.check_flight(c, {"E1 OilT": [101, 101, 90, 102, 103, 90]}) == []
    # 2 Hz: three seconds = six samples
    assert ev.check_flight(c, {"E1 OilT": [101] * 5 + [90]}, dt_s=0.5) == []
    assert len(ev.check_flight(c, {"E1 OilT": [101] * 6 + [90]}, dt_s=0.5)) == 1
    # default duration (1 s) at 1 Hz: one sample is enough
    assert len(ev.check_flight(cfg(lim(value=100.0)), {"E1 OilT": [90, 101, 90]})) == 1
    # a duration of 0 is the same as 1 sample
    assert len(ev.check_flight(cfg(lim(value=100.0, min_duration_s=0)), {"E1 OilT": [101]})) == 1


def test_nan_is_never_a_violation_and_breaks_a_run():
    c = cfg(lim(value=100.0, min_duration_s=3))
    nan = float("nan")
    assert ev.check_flight(c, {"E1 OilT": [101, 101, nan, 101, 101]}) == []
    assert ev.check_flight(cfg(lim(value=100.0)), {"E1 OilT": [nan, nan]}) == []
    assert ev.check_flight(cfg(lim(kind="min", value=100.0)), {"E1 OilT": [nan, 50.0]})[0]["value"] == 50.0


def test_worst_value_over_several_qualifying_runs():
    c = cfg(lim(value=100.0, min_duration_s=2))
    x = {"E1 OilT": [101, 103, 90, 110, 111, 90, 150, 90]}     # the single 150 is too short
    assert ev.check_flight(c, x)[0]["value"] == 111.0


def test_missing_channel_and_bad_input_raise():
    with pytest.raises(ValueError, match="no channel"):
        ev.check_flight(cfg(lim()), {"OAT": [1.0]})
    with pytest.raises(ValueError, match="one-dimensional"):
        ev.check_flight(cfg(lim()), {"E1 OilT": [[1.0, 2.0]]})
    with pytest.raises(ValueError, match="dt_s"):
        ev.check_flight(cfg(lim()), {"E1 OilT": [1.0]}, dt_s=0)


def test_numpy_arrays_and_integers_are_accepted():
    r = ev.check_flight(cfg(lim("E1 RPM", "max", 2700, "rpm")), {"E1 RPM": np.array([2600, 2750, 2650])})
    assert r == [{"channel": "E1 RPM", "value": 2750.0, "limit": "max 2700 rpm", "source": "POH 172S §2 p.9"}]


@pytest.mark.parametrize("bad,needle", [
    (lim(channel="nope"), "is not a channel"),
    (lim(channel="OAT", unit="degC"), "monitoring and mixed channels only"),
    (lim(unit="degC"), "differs from the unit"),
    (lim(kind="avg"), "expected 'max' or 'min'"),
    (lim(value="hot"), "finite number"),
    (lim(value=float("inf")), "finite number"),
    (lim(value=True), "finite number"),
    (lim(sec=2), "poh_section must be a string"),
    (lim(page=9), "poh_page must be a string"),
    (lim(min_duration_s=-1), "min_duration_s"),
    (lim(note=5), "note"),
    (lim(extra=1), "unknown field"),
    ({"channel": "E1 OilT"}, "missing field"),
])
def test_validate_finds_each_defect(bad, needle):
    probs = ev.validate(cfg(bad), CH)
    assert probs and any(needle in p for p in probs), probs


def test_validate_file_level_defects():
    assert ev.validate(cfg(lim(), doc=""), CH) and "source_document is empty" in ev.validate(cfg(lim(), doc=""), CH)[0]
    assert ev.validate(cfg(doc=""), CH) == []                        # no limits: no document needed yet
    c = cfg(lim())
    c["schema"] = "x"
    assert any("schema" in p for p in ev.validate(c, CH))
    c = cfg(lim())
    c["extra"] = 1
    assert any("keys of the file" in p for p in ev.validate(c, CH))
    assert ev.validate(cfg(lim(), lim()), CH)[0].endswith("appear twice")
    assert ev.validate([], CH) == ["the file is not a mapping"]
    c = cfg(lim())
    c["enabled"] = "yes"
    assert any("enabled" in p for p in ev.validate(c, CH))


def test_two_limits_on_one_channel_with_different_values_are_allowed():
    c = cfg(lim(value=100.0), lim(value=110.0))
    assert ev.validate(c, CH) == []
    assert len(ev.check_flight(c, {"E1 OilT": [105.0]})) == 1       # only the first is crossed
    assert len(ev.check_flight(c, {"E1 OilT": [115.0]})) == 2


def test_gate_g93():
    assert ev.gate_g93(cfg(lim()), CH) == []
    assert ev.gate_g93(cfg(enabled=False), CH) == []                              # FB9.1
    assert ev.gate_g93(cfg(lim(), enabled=False), CH) == []                       # disabled with limits entered: FB9.1 applies
    assert "no limit is entered" in ev.gate_g93(cfg(), CH)[0]
    p = ev.gate_g93(cfg(lim(sec=" ", page="")), CH)
    assert len(p) == 2 and "poh_section is empty" in p[0] and "poh_page is empty" in p[1]
    assert ev.gate_g93(cfg(lim(unit="degC")), CH)                                 # an invalid file is not a PASS


def test_channel_info_is_the_channels_file():
    assert len(CH) == 23 and CH["E1 OilT"] == {"group": "monitoring", "unit": "degF"} and CH["E1 RPM"]["group"] == "mixed"
    assert math.isfinite(1.0)
