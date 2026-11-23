"""P10.H, job B (DEC-83): the view models of the web UI (serve/webui/viewmodel.py) and the sentences (serve/webui/copy.py).

No HTTP and no browser here: pure functions on reports. Reports are made with the real FlightReport model (tests/webui_gallery.py has the factory), so a report that the
model would refuse cannot be used by mistake. Skipped nowhere; needs numpy, pydantic, PyYAML (all in requirements.lock).
"""
import copy as pycopy
import math
import re
from pathlib import Path

import numpy as np
import pytest

import webui_gallery as G  # noqa: E402  (tests/webui_gallery.py: the report factory and the made-up recordings)
from grounding.report import FlightReport  # noqa: E402
from serve import dashdata as dd  # noqa: E402
from serve.webui import copy as C  # noqa: E402
from serve.webui import viewmodel as V  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DENY = [r"R_eff", r"z-score", r"conformal", r"logit", r"\bfolds?\b", r"matched-pair", r"loudness", r"embedding", r"\bAPS\b", r"\bLAC\b"]  # DEC-83 (e): not on a main surface
BAD_VALUES = re.compile(r"\bNone\b|\bnan\b|\bNaN\b|\binf\b|\bundefined\b|\{\w+\}")


def strings(obj, skip=()):
    """Every string of a view model (keys and values), except under the keys in `skip`."""
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k in skip:
                continue
            yield str(k)
            yield from strings(v, skip)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from strings(v, skip)


def row(aid, rep=None, live=None, maint=None, n=None):
    """A row of GET /v1/fleet for a report (or without one)."""
    if rep is None:
        return {"aircraft_id": aid, "n_flights": 0, "last_flight_id": None, "last_report_at": None, "maintenance_score": None, "validity_status": None, "flag_raised": None,
                "model_version": None, "live_flight_id": live, "last_maintenance_time": maint}
    return {"aircraft_id": aid, "n_flights": n or 1, "last_flight_id": rep["flight_id"], "last_report_at": "2026-11-20T10:00:00+00:00", "maintenance_score": rep["maintenance_score"],
            "validity_status": rep["validity_status"], "flag_raised": rep["binary_flag"]["value"], "model_version": rep["model_version"], "live_flight_id": live, "last_maintenance_time": maint}


def good(**kw):
    return G.report("N1", "f-1", kw.pop("score", 0.93), **kw)


# ---------------------------------------------------------------------------------------------- the four states
@pytest.mark.parametrize("flag,status,want", [
    (True, "VALIDATED", "attention"), (True, "CONTEXT-DRIVEN", "caution"), (True, "INCONCLUSIVE", "caution"),
    (False, "VALIDATED", "no_flag"), (False, "CONTEXT-DRIVEN", "no_flag"), (False, "INCONCLUSIVE", "no_flag"),
])
def test_the_four_state_rule(flag, status, want):
    assert V.state_code(flag, status) == want
    rep = G.report("N1", "f-1", 0.5, flag=flag, status=status)
    assert V.report_state(rep) == want  # the same rule from a whole report


def test_no_report_is_awaiting_and_an_unknown_status_with_a_flag_is_caution():
    assert V.state_code(None, None, has_report=False) == "awaiting"
    assert V.state_code(True, "SOMETHING-ELSE") == "caution" and V.state_view("caution", "SOMETHING-ELSE")["sub"] == C.COPY["state_caution_inconclusive"]


def test_each_state_has_its_own_shape_and_words():
    views = {c: V.state_view(c, "CONTEXT-DRIVEN" if c == "caution" else None) for c in ("attention", "caution", "no_flag", "awaiting")}
    assert len({v["shape"] for v in views.values()}) == 4  # never colour alone
    assert len({v["label"] for v in views.values()}) == 4
    assert [views[c]["label"] for c in views] == ["Needs attention", "Review with caution", "No flag raised", "Awaiting first report"]
    assert V.state_view("caution", "CONTEXT-DRIVEN")["sub"] != V.state_view("caution", "INCONCLUSIVE")["sub"]
    assert "not a clearance" in views["no_flag"]["sub"].lower()


def test_the_rule_rests_on_the_report_model_a_flag_that_is_not_raised_has_no_issue_set():
    from pydantic import ValidationError

    bad = G.report("N1", "f-1", 0.5)
    bad["binary_flag"]["value"] = False  # a flag that is not raised, with an issue set: DEC-76 (c) refuses it
    with pytest.raises(ValidationError):
        FlightReport.model_validate(bad)


# ---------------------------------------------------------------------------------------------- the fleet screen
def test_a_fleet_of_zero_has_the_empty_screen():
    v = V.fleet_view([])
    assert v["cards"] == [] and v["hero"] is None and v["empty"] == {"title": "No flights analysed yet.", "text": "Upload a flight to the service to see results here."}


def test_a_fleet_of_one():
    v = V.fleet_view([row("N1", good(), n=3)], {"N1": [G.report("N1", "a", 0.1, flag=False), G.report("N1", "b", 0.5, status="CONTEXT-DRIVEN"), good()]})
    assert v["hero"] == "1 of 1 aircraft need attention." and v["detail"] is None and v["empty"] is None
    c = v["cards"][0]
    assert c["id"] == "N1" and c["href"] == "#/aircraft/N1" and c["state"]["code"] == "attention" and c["meta"] == "Last flight f-1 · 3 flights analysed"
    assert c["score_text"] == "Latest score 0.93" and [p["state"] for p in c["history"]] == ["no_flag", "caution", "attention"] and c["maintenance"] == "No maintenance logged"
    assert c["history_label"] == "Scores of the last 3 flights, oldest first: 0.10, 0.50, 0.93. Latest 0.93."


def test_a_fleet_of_five_is_ordered_attention_caution_no_flag_awaiting_and_by_score():
    rows = [row("A-awaiting", maint="2026-11-02T08:30:00+00:00"), row("B-noflag", G.report("B", "f", 0.2, flag=False)), row("C-caution", G.report("C", "f", 0.7, status="INCONCLUSIVE")),
            row("D-attn-low", G.report("D", "f", 0.8)), row("E-attn-high", G.report("E", "f", 0.99), live="f-9")]
    v = V.fleet_view(rows)
    assert [c["id"] for c in v["cards"]] == ["E-attn-high", "D-attn-low", "C-caution", "B-noflag", "A-awaiting"]
    assert v["hero"] == "2 of 5 aircraft need attention." and v["detail"] == "1 more to review with caution. 1 awaiting a first report."
    assert v["counts"] == {"attention": 2, "caution": 1, "no_flag": 1, "awaiting": 1, "broken": 0, "total": 5}
    top = v["cards"][0]
    assert top["live"] is True and top["live_text"] == "Live"
    aw = v["cards"][-1]
    assert aw["state"]["code"] == "awaiting" and aw["score"] is None and aw["score_text"] is None and aw["meta"] == "No flight analysed" and aw["maintenance"] == "Maintenance logged 2 Nov 2026"


@pytest.mark.parametrize("rows,hero,detail", [
    ([row("A", G.report("A", "f", 0.1, flag=False)), row("B", G.report("B", "f", 0.1, flag=False))], "No flag raised on 2 aircraft.", "No flag is not a clearance."),
    ([row("A", G.report("A", "f", 0.7, status="CONTEXT-DRIVEN"))], "1 of 1 aircraft have a flag to review with caution.", None),
    ([row("A"), row("B")], "No flight has been analysed on 2 aircraft yet.", None),
    ([row("A", G.report("A", "f", 0.1, flag=False)), row("B")], "No flag raised on 1 aircraft.", "No flag is not a clearance. 1 awaiting a first report."),
])
def test_the_hero_sentence_never_says_all_clear(rows, hero, detail):
    v = V.fleet_view(rows)
    assert v["hero"] == hero and v["detail"] == detail
    assert not any(re.search(r"all clear|safe|fit to fly|healthy", s, re.I) for s in strings(v))


def test_one_row_that_cannot_be_read_is_one_card_and_the_rest_is_shown():
    rows = [row("A", good()), {"aircraft_id": "BAD", "n_flights": "many", "last_flight_id": "x", "validity_status": "VALIDATED", "flag_raised": True}]
    v = V.fleet_view(rows)
    ids = {c["id"]: c for c in v["cards"]}
    assert ids["BAD"]["state"]["code"] == "broken" and ids["BAD"]["meta"] == "This report could not be read." and ids["A"]["state"]["code"] == "attention"
    assert v["detail"] == "1 could not be read." and v["counts"]["broken"] == 1


def test_a_history_with_one_flight_and_one_that_cannot_be_read():
    v = V.fleet_view([row("A", good())], {"A": [{"flight_id": "x"}]})
    assert v["cards"][0]["history"] is None  # a report that cannot be read gives no dot
    v = V.fleet_view([row("A", good())], {"A": [good()]})
    assert v["cards"][0]["history_label"] == "Score of the only flight: 0.93."


# ---------------------------------------------------------------------------------------------- the aircraft screen
def view(reports, flight=None, sensors=None, state=None, info=None):
    return V.aircraft_view("N1", state or {"live": None}, reports, flight, sensors, info or {})


@pytest.mark.parametrize("status,flag,code,head", [
    ("VALIDATED", True, "attention", "Flight f-1 resembles flights that came before maintenance. Most of the signal comes from engine, fuel and electrical sensors."),
    ("CONTEXT-DRIVEN", True, "caution", "Flight f-1 resembles flights that came before maintenance, but the audit says this may reflect how the flight was flown."),
    ("INCONCLUSIVE", True, "caution", "Flight f-1 resembles flights that came before maintenance, but the audit could not confirm what drove it."),
    ("VALIDATED", False, "no_flag", "No flag raised for flight f-1. That is not a clearance."),
    ("CONTEXT-DRIVEN", False, "no_flag", "No flag raised for flight f-1. That is not a clearance."),
    ("INCONCLUSIVE", False, "no_flag", "No flag raised for flight f-1. That is not a clearance."),
])
def test_every_validity_status_with_and_without_a_flag(status, flag, code, head):
    v = view([G.report("N1", "f-1", 0.93 if flag else 0.04, flag=flag, status=status)])
    assert v["state"]["code"] == code and v["headline"] == head and v["selected"] == "f-1" and v["broken"] is None
    s = v["sections"]
    assert (s["where"] is None) == (not flag) and (s["context"] is None) == (not flag)
    t = s["trust"]
    if not flag:
        assert t["text"] == C.COPY["trust_no_flag"] and t["bar"] is None and t["icon"] == "dash"
    else:
        assert t["text"] == C.COPY[{"VALIDATED": "trust_validated", "CONTEXT-DRIVEN": "trust_context", "INCONCLUSIVE": "trust_inconclusive"}[status]]
        assert t["icon"] == ("check" if status == "VALIDATED" else "alert") and t["bar"] is not None


def test_the_signal_sentence_says_most_or_largest_and_names_the_group():
    most = view([good(shares=(0.2, 0.7, 0.1))])["headline"]
    assert most.endswith("Most of the signal comes from power-setting sensors (RPM, fuel flow).")
    largest = view([good(shares=(0.2, 0.3, 0.5), status="VALIDATED")])["headline"]
    assert largest.endswith("Most of the signal comes from how the flight was flown.")
    spread = view([good(shares=(0.4, 0.35, 0.25))])["headline"]
    assert spread.endswith("The largest part of the signal comes from engine, fuel and electrical sensors.")
    none = view([good(shares=None)])["headline"]
    assert none == "Flight f-1 resembles flights that came before maintenance."


def test_where_to_look_with_nine_issue_types_and_a_draft_mapping():
    w = view([good()])["sections"]["where"]
    assert w["system"] == {"label": "System area", "name": "Engine Fuel and Control", "detail": "ATA chapter 73"}
    assert w["issue"]["name"] == "Engine run rough" and w["issue"]["of"] == "1 of 9 possible issue types" and w["issue"]["all_label"] == "All 9 possible issue types"
    assert len(w["issue"]["all"]) == 9 and w["issue"]["all"][0] == "Engine run rough"
    assert [s["raw"] for s in w["sensors"]] == ["E1 CHT2", "E1 OilP", "E1 RPM"] and w["sensors"][0]["name"] == "Engine 1 cylinder 2 head temperature"
    assert w["match"] == C.COPY["where_match_yes"] and "have not been validated" in w["draft"] and "weak sign" in w["weak"]


def test_one_issue_type_no_issue_type_and_no_grounding():
    one = view([good(issues=["oil cooler need maintenance"])])["sections"]["where"]
    assert one["issue"]["of"] == "The only possible issue type" and one["issue"]["all"] == [] and one["issue"]["all_label"] is None
    none = view([good(issues=[], status="INCONCLUSIVE")])["sections"]
    assert none["where"]["issue"] is None and none["where"]["issue_none"] == C.COPY["where_issue_none"] and none["where"]["no_system"] == C.COPY["where_no_system"]
    assert none["where"]["match"] is None and none["context"] is None  # grounding is null: no system, no match, no NTSB count
    ungrounded = view([good(grounded=False)])["sections"]
    assert ungrounded["where"]["system"] is None and ungrounded["where"]["issue"]["name"] == "Engine run rough"


def test_the_match_sentence_has_three_forms_and_the_ata_text_may_have_no_number():
    assert view([good(match=False)])["sections"]["where"]["match"] == C.COPY["where_match_no"]
    assert view([good(match=None, expected=[])])["sections"]["where"]["match"] == C.COPY["where_match_null"]
    assert V.split_ata("73 Engine Fuel and Control") == ("73", "Engine Fuel and Control") and V.split_ata("Engine only") == (None, "Engine only")
    w = view([good(ata="Engine only")])["sections"]["where"]
    assert w["system"] == {"label": "System area", "name": "Engine only", "detail": None}


def test_missing_attribution_values_give_a_sentence_and_no_bar():
    t = view([good(shares=None)])["sections"]["trust"]
    assert t["bar"] is None and t["no_shares"] == C.COPY["trust_no_shares"]


def test_the_stacked_bar_has_the_three_groups_with_percent_and_a_text_alternative():
    t = view([good(shares=(0.62, 0.2, 0.18))])["sections"]["trust"]
    assert [(s["key"], s["percent"]) for s in t["bar"]["segments"]] == [("monitoring", "62%"), ("mixed", "20%"), ("operational", "18%")]
    assert t["bar"]["aria"] == ("Where the signal came from: Engine, fuel and electrical sensors 62%; Power-setting sensors (RPM, fuel flow) 20%; How the flight was flown 18%.")


def test_how_sure_says_what_the_score_is_and_is_not_and_the_holdout_sentence_follows_the_constant(monkeypatch):
    u = view([good()])["sections"]["sure"]
    assert u["score_text"] == "0.93" and u["label"] == "Resemblance to pre-maintenance flights" and "not the chance that something will fail" in u["what"]
    assert u["coverage"] == ("The flag is built so that the right answer, before or after maintenance, is inside the model's set about 90% of the time. "
                             "On development flights the measured rate was 90%. That was measured on development data, not on the final model.")
    assert u["holdout"] == "It has not been tested on held-out flights yet."
    monkeypatch.setattr(C, "HOLDOUT_EVALUATED", True)
    assert view([good()])["sections"]["sure"]["holdout"] == "It has also been tested on held-out flights."


def test_the_limits_list_follows_the_holdout_constant(monkeypatch):
    assert C.HOLDOUT_EVALUATED is False  # the owner flips it at P11.1
    off = C.limits()
    assert len(off) == len(C.LIMITS) == 10 and "It has not been tested on held-out flights yet." in off and not any("also been tested" in s for s in off)
    monkeypatch.setattr(C, "HOLDOUT_EVALUATED", True)
    on = C.limits()
    assert "It has also been tested on held-out flights." in on and "It has not been tested on held-out flights yet." not in on
    assert [a for a, b in zip(off, on) if a != b] == ["It has not been tested on held-out flights yet."]  # one line changes, no other
    assert off[0].startswith("FleetState is decision support from a research model. It is not an airworthiness determination")
    assert any("No flag is not a clearance" in s for s in off)


def test_operating_limits_none_some_and_not_configured():
    off = view([good(env="not configured")])["sections"]["limits"]
    assert off["state"] == "off" and off["text"] == "Limit checks are not set up for this aircraft." and "no limit exceeded" not in off["text"].lower()
    none = view([good(env=[])])["sections"]["limits"]
    assert none["state"] == "none" and none["text"] == "No limit exceeded." and none["rows"] == []
    env = [{"channel": "E1 OilP", "value": 18.5, "limit": "minimum 20 psi", "source": "POH 172S section 2"}, {"channel": "E1 CHT1", "value": 512.0, "limit": "maximum 500 degF", "source": "POH"}]
    some = view([good(env=env)], info={"E1 OilP": {"unit": "psi"}, "E1 CHT1": {"unit": "degF"}})["sections"]["limits"]
    assert some["state"] == "some" and some["text"] == "2 limits exceeded." and "engine start" in some["caution"]
    assert some["rows"][0]["text"] == "Engine 1 oil pressure: 18.5 psi, limit minimum 20 psi (POH 172S section 2)"
    assert some["rows"][1]["text"].startswith("Engine 1 cylinder 1 head temperature: 512 °F, limit maximum 500 degF")
    assert view([good(env=env[:1])])["sections"]["limits"]["text"] == "1 limit exceeded."


def test_the_ntsb_sentence_has_the_caveat_and_is_left_out_without_a_count():
    c = view([good(ntsb=3)])["sections"]["context"]
    assert c["text"] == "3 NTSB-recorded events involving this system. Context only: it counts events of the system, not of this fault."
    assert view([good(ntsb=1)])["sections"]["context"]["text"].startswith("1 NTSB-recorded event involving this system.")
    assert view([good(ntsb=0)])["sections"]["context"]["text"].startswith("0 NTSB-recorded events")
    assert view([good(ntsb=None)])["sections"]["context"] is None
    assert view([good(ntsb=12345)])["sections"]["context"]["text"].startswith("12,345 NTSB-recorded events")  # thousands separator


def test_the_history_has_a_dot_with_a_shape_for_each_flight_and_selects_one():
    reps = [G.report("N1", f"f-{i}", s, flag=fl, status=st) for i, (s, fl, st) in enumerate([(0.1, False, "VALIDATED"), (0.8, True, "CONTEXT-DRIVEN"), (0.9, True, "VALIDATED")])]
    v = view(reps, flight="f-1")
    h = v["sections"]["history"]
    assert [(p["flight_id"], p["shape"], p["selected"]) for p in h["points"]] == [("f-0", "circle", False), ("f-1", "diamond", True), ("f-2", "triangle", False)]
    assert h["points"][1]["href"] == "#/aircraft/N1/f-1" and h["order"].endswith("A report carries no flight date.")
    assert h["aria"] == "Score of each flight, oldest first: f-0 0.10 (No flag raised); f-1 0.80 (Review with caution); f-2 0.90 (Needs attention)."
    assert [f["flight_id"] for f in v["flights"]] == ["f-2", "f-1", "f-0"] and [f["selected"] for f in v["flights"]] == [False, True, False]  # the newest first
    assert v["selected"] == "f-1" and v["state"]["code"] == "caution"
    assert view(reps)["selected"] == "f-2"


def test_an_unknown_flight_is_not_found_and_an_aircraft_without_reports_is_awaiting():
    with pytest.raises(V.NotFound):
        view([good()], flight="nope")
    v = view([], state={"live": None, "last_maintenance_time": "2026-11-02T08:30:00+00:00"})
    assert v["state"]["code"] == "awaiting" and v["headline"] == "No flight of N1 has been analysed yet." and v["sections"] is None and v["flights"] == []
    assert v["maintenance"] == "Maintenance logged 2 Nov 2026"
    assert view([good()], state={"live": {"flight_id": "x"}})["live"] is True


def test_a_report_that_cannot_be_read_leaves_the_chooser_and_says_so():
    v = view([good(), {"flight_id": "f-2", "maintenance_score": 0.4}], flight="f-2")
    assert v["broken"] == "This report could not be read." and v["state"]["code"] == "broken" and v["sections"] is None
    assert [f["flight_id"] for f in v["flights"]] == ["f-2", "f-1"] and v["flights"][0]["state"] == "broken"  # the other flight can still be chosen
    assert view([good(), {"flight_id": "f-2", "maintenance_score": 0.4}], flight="f-1")["broken"] is None


def test_the_technical_part_holds_the_summary_verbatim_and_the_audit_numbers():
    rep = good(summary="Maintenance score 0.930 (probability of the before-maintenance class from the binary head).")
    k = view([rep])["sections"]["technical"]
    assert k["summary"] == rep["summary"] and k["model"] == rep["model_version"][:12]
    assert {r["label"] for r in k["audit"]} == {"Excess-overlap z", "R_eff", "Loudness ratio", "Preconditions met", "Matched-pair drop"}
    assert dict((r["label"], r["value"]) for r in k["audit"])["Preconditions met"] == "yes"
    assert [p["phase"] for p in k["phases"]][:3] == ["Taxi", "Takeoff", "Climb"] and k["phases"][-2]["phase"] == "Approach and landing"
    none = view([good()])["sections"]["technical"]
    assert view([G.report("N1", "f-1", 0.9, phases=[])])["sections"]["technical"]["phases"] == [] and none["phases"]


def test_a_report_with_missing_audit_numbers_says_not_computed():
    rep = good()
    rep["validity_evidence"]["class_audit"] = {"excess_overlap_z": None, "preconditions": {"r_eff": None, "loudness_ratio": None, "met": None}, "matched_pair_delta": None}
    k = view([rep])["sections"]["technical"]
    assert all(r["value"] == "not computed" for r in k["audit"])


# ---------------------------------------------------------------------------------------------- the words
def test_no_jargon_on_a_main_surface_and_no_none_or_nan_anywhere():
    cases = [good(), good(status="CONTEXT-DRIVEN"), good(status="INCONCLUSIVE", issues=[], shares=None), good(env="not configured"), G.report("N1", "f-1", 0.04, flag=False),
             good(env=[{"channel": "E1 OilP", "value": 18.5, "limit": "minimum 20 psi", "source": "POH 172S section 2"}], match=None, expected=[], ntsb=None)]
    views = [V.aircraft_view("N1", {"live": None}, [c], None, None, {}) for c in cases]
    views += [V.fleet_view([row("N1", c) for c in cases[:3]]), V.fleet_view([]), V.error_view("unreachable", url="http://x:1"), V.error_view("not_found", aircraft="Z"), V.error_view("bad", url="u")]
    views.append(V.assurance_view(dd.load_audit(ROOT)))
    views.append(V.assurance_view(error="why"))
    for vw in views:
        for s in strings(vw, skip=("technical",)):
            for pat in DENY:
                assert not re.search(pat, s, re.I if pat not in (r"\bAPS\b", r"\bLAC\b") else 0), (pat, s)
        for s in strings(vw):  # the technical part too
            assert not BAD_VALUES.search(s), s


def test_every_sentence_of_the_table_is_free_of_jargon_except_the_technical_labels():
    for k, s in C.COPY.items():
        if k.startswith("tech_"):
            continue
        for pat in DENY:
            assert not re.search(pat, s, re.I if pat not in (r"\bAPS\b", r"\bLAC\b") else 0), (k, s)


def test_every_template_fills_from_its_own_placeholders_and_none_is_left_open():
    for k, tpl in C.COPY.items():
        names = set(re.findall(r"\{(\w+)\}", tpl))
        out = C.text(k, **{n: "X" for n in names})
        assert "{" not in out and "}" not in out, k
    with pytest.raises(KeyError):
        C.text("not_a_key")
    with pytest.raises(KeyError):
        C.text("fleet_hero_attention", a=1)  # a missing value is an error, not a gap on the page


def test_the_sentences_make_no_claim_about_failure_clearance_or_time():
    for k, s in C.COPY.items():
        assert not re.search(r"\bwill (fail|break)\b(?! )", s) or k in ("limit_flag", "sure_score_what"), (k, s)  # only to say that it is not one
        assert not re.search(r"\b(safe|airworthy|fit to fly|all clear|guarantee)\b", s, re.I) or k in ("limit_research",), (k, s)
    for s in C.limits():
        assert not re.search(r"\blikely|probably|appears? to\b", s, re.I) or "issue" in s


def test_numbers_are_formatted_scores_with_two_decimals_counts_with_separators_units_always():
    assert V.fmt_score(0.9) == "0.90" and V.fmt_score(1) == "1.00" and V.fmt_score(0.123456) == "0.12"
    assert V.fmt_score(None) == "not available" and V.fmt_score(float("nan")) == "not available"
    assert V.fmt_int(9156) == "9,156" and V.fmt_int(None) == "not available" and V.fmt_pct(0.8993) == "90%" and V.fmt_pct(None) == "not available"
    assert V.fmt_num(2541.3) == "2,541" and V.fmt_num(62.64) == "62.6" and V.fmt_num(5.456) == "5.46" and V.fmt_num(float("nan")) == "not available"
    assert V.with_unit(62.64, "psi") == "62.6 psi" and V.with_unit(361.4, "degF") == "361 °F" and V.with_unit(5.0, None) == "5.00" and V.with_unit(float("inf"), "psi") == "not available"
    assert V.fmt_time(0) == "0:00" and V.fmt_time(412) == "6:52" and V.fmt_time(3725) == "1:02:05"
    assert V.fmt_date("2026-11-02T08:30:00+00:00") == "2 Nov 2026" and V.fmt_date("not a date") == "not a date" and V.fmt_date(None) == "not available"
    v = view([good()])
    assert re.fullmatch(r"\d\.\d\d", v["sections"]["sure"]["score_text"]) and all(re.fullmatch(r"\d\.\d\d", f["score_text"]) for f in v["flights"])


def test_unknown_sensor_names_are_shown_raw_and_known_ones_in_words():
    assert C.display_name("E1 OilP") == "Engine 1 oil pressure" and C.display_name("GPS Alt") is None and C.display_name("volt1") == "Voltage 1"
    w = view([good(top=("E1 OilP", "GPS Alt", "<odd>"))])["sections"]["where"]
    assert [(s["raw"], s["name"]) for s in w["sensors"]] == [("E1 OilP", "Engine 1 oil pressure"), ("GPS Alt", None), ("<odd>", None)]
    names = set(C.CHANNEL_NAMES)
    channels = set(G.CHANNELS)
    assert names == channels  # every one of the 23 channels has a name, and no name is for a channel that does not exist


def test_text_from_a_report_stays_data_in_the_view_model():
    x = '<script>alert(1)</script> "q" & <b>b</b>'
    rep = good(issues=[x, "<img src=x onerror=alert(1)>"], ata="73 " + x, expected=[x], top=("<img src=x onerror=alert(2)>", "E1 RPM", "E1 OilP"),
               env=[{"channel": x, "value": 1.5, "limit": x, "source": x}], summary=x)
    v = view([rep])
    s = v["sections"]
    assert s["where"]["system"]["name"] == x and s["where"]["issue"]["name"] == x and s["where"]["sensors"][0]["raw"] == "<img src=x onerror=alert(2)>"
    assert s["technical"]["summary"] == x and x in s["limits"]["rows"][0]["text"]
    assert s["where"]["sensors"][0]["chart_message"] is None or "<script" not in s["where"]["sensors"][0]["chart_message"]


# ---------------------------------------------------------------------------------------------- the sensor charts
def test_a_sensor_chart_has_points_phase_bands_extremes_a_table_and_a_text_alternative():
    x = G.flight_x(1, drop="E1 OilT")
    rep = good(top=("E1 OilT", "E1 RPM", "not-in-log"))
    info = V.load_channel_info((ROOT / "configs" / "channels_ngafid.yaml").read_text(encoding="utf-8"))
    sv = V.sensor_view(x, G.CHANNELS, {"hz": 1}, rep, info)
    assert set(sv["charts"]) == {"E1 OilT", "E1 RPM"}  # a sensor that is not in the recording has no chart
    c = sv["charts"]["E1 OilT"]
    assert c["name"] == "Engine 1 oil temperature" and c["unit"] == "°F" and not c["empty"] and c["t_max"] == 1500.0  # the last phase ends at 1500 s, one row after the last row
    assert c["points"][0][0] == 0.0 and all(len(p) == 3 for p in c["points"]) and max(p[2] for p in c["points"]) >= 1  # the gap of the missing stretch breaks the line
    assert c["missing"] == "40 of 1,500 readings are missing and are not drawn."
    assert c["y_min"] <= min(p[1] for p in c["points"]) + 1e-3 and c["y_max"] >= max(p[1] for p in c["points"]) - 1e-3  # the drawn values are rounded to 4 decimals
    assert c["aria"].startswith("Engine 1 oil temperature over the flight. From ") and "lowest" in c["aria"] and "Phases: Taxi, Takeoff, Climb" in c["aria"]
    assert [r["phase"] for r in c["table"]][:3] == ["Taxi", "Takeoff", "Climb"] and all(re.search(r"°F$", r["highest"]) for r in c["table"])
    assert sv["units"].startswith("Units are those of the Garmin G1000 log format.")
    assert V.sensor_view(x, G.CHANNELS, {"hz": 1}, rep, info)["charts"]["E1 RPM"]["missing"] is None


def test_a_long_flight_is_drawn_with_its_extremes_so_a_spike_stays():
    n = 20000
    x = np.zeros((n, 2))
    x[12345, 0] = 500.0
    sv = V.sensor_view(x, ["a", "b"], {"hz": 1}, G.report("N1", "f", 0.9, top=("a",), phases=[]), {})
    c = sv["charts"]["a"]
    assert len(c["points"]) <= 2 * dd.PLOT_BUCKETS + 2 and max(p[1] for p in c["points"]) == 500.0 and c["table"][0]["phase"] == "Whole flight"


def test_a_sensor_that_is_all_missing_has_a_chart_that_says_so():
    x = np.full((100, 2), np.nan)
    c = V.sensor_view(x, ["a", "b"], {"hz": 1}, G.report("N1", "f", 0.9, top=("a",), phases=[]), {})["charts"]["a"]
    assert c["empty"] is True and c["points"] == [] and c["missing"] == "100 of 100 readings are missing and are not drawn."


def test_the_where_card_says_why_there_is_no_chart_when_there_is_no_recording():
    w = view([good()], sensors=V.no_sensors("no_log"))["sections"]["where"]
    assert w["log_message"] == "There is no sensor recording for this flight, so no chart can be drawn." and all(s["chart"] is None for s in w["sensors"])
    w = view([good()], sensors=V.no_sensors("unreadable"))["sections"]["where"]
    assert "could not be read" in w["log_message"]
    w = view([good(top=("E1 RPM", "zzz"))], sensors=V.sensor_view(G.flight_x(2), G.CHANNELS, {"hz": 1}, good(top=("E1 RPM", "zzz")), {}))["sections"]["where"]
    assert w["sensors"][0]["chart"] is not None and w["sensors"][1]["chart_message"] == "This sensor is not in the recording of this flight."


# ---------------------------------------------------------------------------------------------- the Assurance screen
def test_the_assurance_screen_has_the_counts_of_the_record_and_the_limits():
    audit = dd.load_audit(ROOT)
    v = V.assurance_view(audit)
    row_all = next(r for r in dd.flight_status_rows(audit["clean"]) if r["Group"] == "all")
    assert v["hero"] == (f"Across {row_all['Flights']:,} development flights, {row_all['VALIDATED']:,} had a validated explanation, "
                         f"{row_all['CONTEXT-DRIVEN']:,} were context-driven and {row_all['INCONCLUSIVE']:,} inconclusive.")
    assert [c["title"] for c in v["cards"]] == ["The audit of the flag", "What the audit asks", "How the audit rule was set", "What validated means"]
    cv = audit["r81"]["widened"]
    rule = v["cards"][2]["text"]
    assert f"{cv['shortcut']['hit']} of {cv['shortcut']['n']} planted shortcuts" in rule and f"{cv['genuine']['false_alarm']} false alarms in {cv['genuine']['n']} genuine cases" in rule
    assert "a fit and not a test" in rule and v["cards"][3]["text"] == "Validated means that no large shortcut is visible. It does not prove that there is none."
    n_pass = sum(1 for f in audit["clean"]["folds"] if f["binary_task"]["class_audit"] == "PASS")
    assert f"{n_pass} of {len(audit['clean']['folds'])} passed." in v["cards"][0]["text"]
    assert v["limits"] == C.limits() and v["missing"] is None


def test_the_assurance_screen_still_has_the_limits_when_the_records_are_missing():
    v = V.assurance_view(error="The results file is not in /x.")
    assert v["hero"] is None and v["cards"] == [] and v["missing"] == "The audit records could not be read. The results file is not in /x." and len(v["limits"]) == 10


# ---------------------------------------------------------------------------------------------- errors
def test_the_error_screens():
    u = V.error_view("unreachable", url="http://127.0.0.1:8000")["error"]
    assert u["text"] == "Cannot reach the FleetState service at http://127.0.0.1:8000. Retrying." and u["retry"] is True and u["retry_label"] == "Retry" and "Traceback" not in str(u)
    n = V.error_view("not_found", aircraft="N9")["error"]
    assert n["text"] == "There is no aircraft N9 in the fleet." and n["back"] is True and n["retry"] is False
    assert V.error_view("bad", url="u")["error"]["title"] == "The service answered with something unreadable" and V.error_view("page")["error"]["retry"] is True
    assert pycopy.deepcopy(V.error_view("unreachable"))["error"]["text"].endswith("Retrying.")


# ---------------------------------------------------------------------------------------------- DEC-84: what the new look reads from the view models
def test_the_fleet_legend_has_a_line_for_each_state_with_its_count_its_label_and_its_shape():
    rows = [row("A-awaiting"), row("B-noflag", G.report("B", "f", 0.2, flag=False)), row("C-caution", G.report("C", "f", 0.7, status="INCONCLUSIVE")),
            row("D-attn-low", G.report("D", "f", 0.8)), row("E-attn-high", G.report("E", "f", 0.99))]
    lg = V.fleet_view(rows)["legend"]
    assert [(i["code"], i["count"]) for i in lg] == [("attention", 2), ("caution", 1), ("no_flag", 1), ("awaiting", 1)]
    assert [i["label"] for i in lg] == [C.COPY["state_attention"], C.COPY["state_caution"], C.COPY["state_no_flag"], C.COPY["state_awaiting"]]
    assert [i["shape"] for i in lg] == ["triangle", "diamond", "circle", "dash"] and all("sub" not in i for i in lg)  # a shape for every state; the sub-label is the card's, not the legend's


def test_a_state_with_no_aircraft_still_has_its_line_and_the_unreadable_line_is_there_only_when_one_is_unreadable():
    lg = V.fleet_view([row("B", G.report("B", "f", 0.2, flag=False))])["legend"]
    assert [(i["code"], i["count"]) for i in lg] == [("attention", 0), ("caution", 0), ("no_flag", 1), ("awaiting", 0)]  # a zero is shown as a zero, not left out
    bad = {"aircraft_id": "BAD", "n_flights": "many", "last_flight_id": "x", "validity_status": "VALIDATED", "flag_raised": True}
    lg = V.fleet_view([row("A", good()), bad])["legend"]
    assert [(i["code"], i["count"]) for i in lg][-1] == ("broken", 1) and len(lg) == 5
    assert [i["count"] for i in V.fleet_view([])["legend"]] == [0, 0, 0, 0]


def test_the_assurance_numbers_are_the_ones_of_the_sentence_and_the_cards_have_keys():
    audit = dd.load_audit(ROOT)
    v = V.assurance_view(audit)
    row_all = next(r for r in dd.flight_status_rows(audit["clean"]) if r["Group"] == "all")
    assert [s["key"] for s in v["stats"]] == ["flights", "validated", "context", "inconclusive"]
    assert [s["value"] for s in v["stats"]] == [f"{row_all[c]:,}" for c in ("Flights", "VALIDATED", "CONTEXT-DRIVEN", "INCONCLUSIVE")]
    assert [s["label"] for s in v["stats"]] == ["Development flights", "Validated", "Context-driven", "Inconclusive"]
    assert all(s["value"] in v["hero"] for s in v["stats"])  # the readouts and the sentence cannot disagree: both come from the same row
    assert [c["key"] for c in v["cards"]] == ["binary", "what", "rule", "valid"]
    assert V.assurance_view(error="why")["stats"] == []


def test_a_phase_of_a_chart_has_its_key_so_that_the_band_has_one_colour_for_one_phase():
    rep = good(top=("E1 RPM",))
    c = V.sensor_view(G.flight_x(1), G.CHANNELS, {"hz": 1}, rep, {})["charts"]["E1 RPM"]
    assert c["phases"]
    assert all(p["key"] in C.PHASE_NAMES and C.PHASE_NAMES[p["key"]] == p["phase"] for p in c["phases"])  # the key and the written name are one phase
