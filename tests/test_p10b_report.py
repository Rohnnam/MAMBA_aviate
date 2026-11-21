"""P10.8 and G10.1. grounding/report.py: the FlightReport model, the assembly and the fixed templates (DEC-76). Made-up inputs; the locked thresholds are written out here.
test_every_real_issue_map_entry_assembles reads the real grounding/issue_map.yaml; test_the_real_manifest_gives_the_model_version reads weights/MANIFEST.json when it exists."""
import copy
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from audit import status as audit_status
from grounding import issue_map as im
from grounding import report as rp

ROOT = Path(__file__).resolve().parents[1]
TH = {"Z_STAR": 2560, "REFF_STAR": 5, "LOUD_STAR": 0.001953125, "DELTA_STAR": 0.02, "TAU_STAR": 0.7}
CONSTS = {"MIN_CLASS_FLIGHTS": 50, "ATTR_BAND": 0.05}
VERSION = "ab" * 32
# a copy of the block of CONTEXT 11.4, made from the project document 'context' on 2026-11-21
CONTEXT11_4 = r"""
{
  "flight_id": "...", "aircraft_id": "...", "model_version": "<hash>", "maintenance_score": 0.0,
  "binary_flag": {"value": true, "coverage_target": 0.9, "empirical_coverage": 0.0},
  "issue_class_set": ["..."],
  "validity_status": "VALIDATED | CONTEXT-DRIVEN | INCONCLUSIVE",
  "validity_evidence": {
    "class_audit": {"excess_overlap_z": 0.0, "preconditions": {"r_eff": 0.0, "loudness_ratio": 0.0, "met": true}, "matched_pair_delta": 0.0},
    "attribution": {"monitoring": 0.0, "mixed": 0.0, "operational": 0.0, "top_channels": ["..."]}
  },
  "envelope_violations": [{"channel": "...", "value": 0.0, "limit": "...", "source": "POH 172S §2 p.?"}],
  "grounding": {"ata_chapter": "...", "poh_section": "...", "expected_channels": ["..."], "attribution_matches_expected": true, "ntsb_precedent_count": 0},
  "phases": [{"phase": "climb", "start_s": 0, "end_s": 0}]
}
"""


def entries():
    out = []
    for k in range(1, 20):
        out.append({"class": f"Issue {k}", "ata_chapter": f"{70 + k}", "poh_section": f"7.{k}", "poh_page": f"7-{k}", "expected_channels": ["E1 OilT", "E1 CHT1"],
                    "ntsb_codes": [f"F:01.05.{k:02d}"], "verified": True})
    out[4]["verified"] = False                      # class 5: not verified
    out[5]["expected_channels"] = []                # class 6: no expected channels
    out[6]["ntsb_codes"] = []                       # class 7: no NTSB code
    out[7]["ata_chapter"] = None                    # class 8: no ATA chapter
    out[8]["poh_section"] = ""                      # class 9: no POH section
    return out


ENT = entries()
NTSB = {k: 10 * k for k in range(1, 20) if k != 7}  # class 7 has no codes, so no entry; class 10 has 100


def audit_numbers(**kw):
    d = {"z": 100.0, "matched_pair_delta": 0.0, "r_eff": 12.0, "loudness_ratio": 0.5, "n_before": 300}
    d.update(kw)
    return d


def attribution(m=0.8, top=("E1 OilT", "volt1", "IAS")):
    mon = round(m * 0.9, 6) if m is not None else None
    return {"monitoring": mon, "mixed": None if m is None else round(m - mon, 6), "operational": None if m is None else round(1 - m, 6), "top_channels": list(top)}


def make(**kw):
    a = dict(flight_id="F1", aircraft_id="N172SP", model_version=VERSION, p_before=0.93, lac_set=(False, True), coverage_target=0.9, empirical_coverage=0.8993,
             issue_set=[2, 5, 9], class_audit=audit_numbers(), attribution=attribution(), envelope_violations=[], phases=[{"phase": "taxi", "start_s": 0, "end_s": 120}],
             issue_entries=ENT, ntsb_counts=NTSB, thresholds=TH, constants=CONSTS)
    a.update(kw)
    return rp.assemble(**a)


# ---------------------------------------------------------------------------------------------- G10.1: the schema is CONTEXT 11.4
def shape(x):
    if isinstance(x, dict):
        return {k: shape(v) for k, v in x.items()}
    if isinstance(x, list):
        return [shape(x[0])] if x else []
    return None


def test_the_fields_are_those_of_context_11_4_in_order():
    ctx = json.loads(CONTEXT11_4)
    rep = make(envelope_violations=[{"channel": "E1 OilP", "value": 10.0, "limit": "min 20 psi", "source": "POH 172S §2 p.2-9"}]).to_dict()
    assert list(rep)[:-1] == list(ctx) and list(rep)[-1] == "summary"
    assert shape({k: v for k, v in rep.items() if k != "summary"}) == shape(ctx)


def test_summary_is_the_only_field_that_context_11_4_does_not_have():
    assert [f for f in rp.FlightReport.model_fields if f not in json.loads(CONTEXT11_4)] == ["summary"]


def test_no_object_of_the_schema_allows_extra_properties():
    schema = rp.FlightReport.model_json_schema(mode="serialization")
    objs = [schema] + list(schema["$defs"].values())
    assert objs and all(o.get("additionalProperties") is False for o in objs if o.get("type") == "object")


def test_a_report_round_trips_through_json():
    rep = make(envelope_violations=[{"channel": "E1 OilP", "value": np.float64(10.0), "limit": "min 20 psi", "source": "POH 172S §2 p.2-9"}])
    again = rp.FlightReport.model_validate_json(rep.to_json())
    assert again == rep and json.loads(rep.to_json()) == rep.to_dict()


BAD = [
    ("extra key", lambda d: d.update(extra=1)),
    ("extra key in a block", lambda d: d["binary_flag"].update(x=1)),
    ("nan score", lambda d: d.update(maintenance_score=float("nan"))),
    ("score above 1", lambda d: d.update(maintenance_score=1.2)),
    ("score is a bool", lambda d: d.update(maintenance_score=True)),
    ("score is a string", lambda d: d.update(maintenance_score="0.5")),
    ("coverage target 1", lambda d: d["binary_flag"].update(coverage_target=1.0)),
    ("empirical coverage below 0", lambda d: d["binary_flag"].update(empirical_coverage=-0.1)),
    ("flight id with a space", lambda d: d.update(flight_id="a b")),
    ("empty aircraft id", lambda d: d.update(aircraft_id="")),
    ("version too short", lambda d: d.update(model_version="abc")),
    ("version in capitals", lambda d: d.update(model_version="AB" * 32)),
    ("unknown status", lambda d: d.update(validity_status="OK")),
    ("shares do not sum to 1", lambda d: d["validity_evidence"]["attribution"].update(operational=0.5)),
    ("one share null", lambda d: d["validity_evidence"]["attribution"].update(mixed=None)),
    ("share above 1", lambda d: d["validity_evidence"]["attribution"].update(monitoring=1.5)),
    ("channel twice", lambda d: d["validity_evidence"]["attribution"].update(top_channels=["a", "a"])),
    ("phase ends before it starts", lambda d: d["phases"][0].update(start_s=10, end_s=5)),
    ("phase without a name", lambda d: d["phases"][0].update(phase="")),
    ("empty summary", lambda d: d.update(summary="")),
    ("negative NTSB count", lambda d: d["grounding"].update(ntsb_precedent_count=-1)),
    ("NTSB count is a float", lambda d: d["grounding"].update(ntsb_precedent_count=1.5)),
    ("envelope violation without a source", lambda d: d.update(envelope_violations=[{"channel": "x", "value": 1.0, "limit": "max 1", "source": ""}])),
    ("envelope text that is not the sentinel", lambda d: d.update(envelope_violations="off")),
    ("class set twice", lambda d: d.update(issue_class_set=["a", "a"])),
    ("nan in the envelope value", lambda d: d.update(envelope_violations=[{"channel": "x", "value": float("nan"), "limit": "max 1", "source": "POH"}])),
    ("inf in the envelope value", lambda d: d.update(envelope_violations=[{"channel": "x", "value": float("inf"), "limit": "max 1", "source": "POH"}])),
    ("nan in the audit z", lambda d: d["validity_evidence"]["class_audit"].update(excess_overlap_z=float("nan"))),
    ("inf in the matched-pair drop", lambda d: d["validity_evidence"]["class_audit"].update(matched_pair_delta=float("inf"))),
    ("nan in R_eff", lambda d: d["validity_evidence"]["class_audit"]["preconditions"].update(r_eff=float("nan"))),
    ("raised flag off but a class set", lambda d: d["binary_flag"].update(value=False)),
    ("grounding without a class", lambda d: d.update(issue_class_set=[])),
]


@pytest.mark.parametrize("what,edit", BAD, ids=[b[0] for b in BAD])
def test_the_model_refuses(what, edit):
    d = make().to_dict()
    assert d["grounding"] is not None and d["binary_flag"]["value"] is True
    edit(d)
    with pytest.raises(ValidationError):
        rp.FlightReport.model_validate(d)


def test_the_model_accepts_the_edge_values():
    d = make().to_dict()
    d["maintenance_score"] = 0
    d["binary_flag"]["empirical_coverage"] = 1
    d["envelope_violations"] = rp.NOT_CONFIGURED
    d["phases"] = []
    rp.FlightReport.model_validate(d)


# ---------------------------------------------------------------------------------------------- the conformal flag and the issue classes
@pytest.mark.parametrize("lac,state,value", [((False, True), "raised", True), ((True, False), "not_raised", False), ((True, True), "undecided", False), ((False, False), "empty", False)])
def test_flag_state_and_value(lac, state, value):
    assert rp.flag_state(lac) == state
    rep = make(lac_set=lac)
    assert rep.binary_flag.value is value
    assert rp.FLAG_TEXT[state].format(cov=0.9) in rep.summary
    if not value:
        assert rep.issue_class_set == [] and rep.grounding is None


def test_numpy_booleans_are_accepted_for_the_set():
    assert make(lac_set=np.array([False, True])).binary_flag.value is True


def test_the_issue_set_keeps_the_order_and_grounds_the_first_class():
    rep = make(issue_set=[9, 2, 5])
    assert rep.issue_class_set == ["Issue 10", "Issue 3", "Issue 6"]
    assert rep.grounding.poh_section == "7.10" and rep.grounding.ntsb_precedent_count == 100 and rep.grounding.ata_chapter == "80"
    assert "the grounding below is for the most probable one, Issue 10" in rep.summary and "3 of 19 classes" in rep.summary


def test_an_empty_aps_set_has_no_grounding():
    rep = make(issue_set=[])
    assert rep.issue_class_set == [] and rep.grounding is None and rp.ISSUE_EMPTY_TEXT in rep.summary


def test_an_unverified_top_class_gets_no_grounding():
    rep = make(issue_set=[4, 2])  # class 5 is not verified
    assert rep.issue_class_set == ["Issue 5", "Issue 3"] and rep.grounding is None
    assert "Grounding for" not in rep.summary


def test_a_class_without_expected_channels_has_a_null_match():
    rep = make(issue_set=[5])
    assert rep.grounding.attribution_matches_expected is None
    assert rp.MATCH_TEXT[None] in rep.summary and "attribution_matches_expected" in rep.to_dict()["grounding"]


@pytest.mark.parametrize("top,want", [(("E1 OilT", "IAS"), True), (("volt1", "IAS"), False)])
def test_the_match_is_computed_from_the_top_channels(top, want):
    rep = make(attribution=attribution(top=top))
    assert rep.grounding.attribution_matches_expected is want and rp.MATCH_TEXT[want] in rep.summary


def test_ntsb_count_rules():
    assert make(issue_set=[9]).grounding.ntsb_precedent_count == 100
    zero = make(issue_set=[9], ntsb_counts={10: 0})
    assert zero.grounding.ntsb_precedent_count == 0 and zero.to_dict()["grounding"]["ntsb_precedent_count"] == 0 and "NTSB system-node count 0" in zero.summary
    for counts in (None, {}, NTSB):          # no file; a class that has no count; class 7 has no codes and so no entry
        rep = make(issue_set=[6] if counts is NTSB else [9], ntsb_counts=counts)
        assert rep.grounding.ntsb_precedent_count is None and "ntsb_precedent_count" not in rep.to_dict()["grounding"] and "NTSB" not in rep.summary


def test_none_ata_and_empty_poh_section_have_their_words():
    assert f"ATA chapter {rp.NOT_ASSIGNED}" in make(issue_set=[7]).summary
    assert f"POH section {rp.NONE_ENTERED}" in make(issue_set=[8]).summary


def test_an_index_outside_the_map_stops():
    with pytest.raises(ValueError):
        make(issue_set=[19])
    with pytest.raises(ValueError):
        make(issue_set=[-1])


# ---------------------------------------------------------------------------------------------- the status (Table P8-A) and the fixed templates
ROWS = [
    ("step 1, R_eff", dict(r_eff=5.0), 0.8, "INCONCLUSIVE", 1),
    ("step 1, R_eff missing", dict(r_eff=None), 0.8, "INCONCLUSIVE", 1),
    ("step 1, loudness", dict(loudness_ratio=0.001), 0.8, "INCONCLUSIVE", 1),
    ("step 1, too few before-flights", dict(n_before=10), 0.8, "INCONCLUSIVE", 1),
    ("step 2, z", dict(z=2560.0), 0.8, "CONTEXT-DRIVEN", 2),
    ("step 2, matched-pair drop", dict(matched_pair_delta=0.03), 0.8, "CONTEXT-DRIVEN", 2),
    ("step 2, z missing", dict(z=None), 0.8, "INCONCLUSIVE", 2),
    ("step 2, drop missing", dict(matched_pair_delta=float("nan")), 0.8, "INCONCLUSIVE", 2),
    ("step 4, in the band", {}, 0.72, "INCONCLUSIVE", 4),
    ("step 4, share missing", {}, None, "INCONCLUSIVE", 4),
    ("step 5", {}, 0.80, "VALIDATED", 5),
    ("step 5, on the edge of the band", {}, 0.75, "VALIDATED", 5),
    ("step 6", {}, 0.60, "CONTEXT-DRIVEN", 6),
]


@pytest.mark.parametrize("what,audit,m,status,step", ROWS, ids=[r[0] for r in ROWS])
def test_every_row_of_table_p8a(what, audit, m, status, step):
    rep = make(class_audit=audit_numbers(**audit), attribution=attribution(m=m))
    assert rep.validity_status == status
    want_met = step != 1
    assert rep.validity_evidence.class_audit.preconditions.met is want_met
    assert rp.check_status(rep, TH, CONSTS) == []
    key = (status, "4-missing" if (step == 4 and m is None) else step)
    ca = rep.validity_evidence.class_audit
    text = rp.STATUS_TEXT[key].format(z="not available" if ca.excess_overlap_z is None else f"{ca.excess_overlap_z:.2f}", z_star="2560",
                                      drop="not available" if ca.matched_pair_delta is None else f"{ca.matched_pair_delta:.3f}", delta_star="0.02",
                                      m=0.0 if m is None else m, band="0.05", tau="0.7")
    assert text in rep.summary


def test_the_status_text_names_the_limits_and_the_values():
    rep = make(class_audit=audit_numbers(z=3000.0, matched_pair_delta=0.031))
    assert "excess-overlap z 3000.00, limit 2560" in rep.summary and "matched-pair accuracy drop 0.031, limit 0.02" in rep.summary
    assert "(0.800)" in make().summary and "cut-off 0.7" in make().summary


def test_one_template_for_every_row_and_nothing_else():
    used = {(r[3], r[4]) for r in ROWS}
    assert {k for k in rp.STATUS_TEXT if k[1] != "4-missing"} == used and ("INCONCLUSIVE", "4-missing") in rp.STATUS_TEXT


def test_the_status_is_computed_not_given():
    import inspect
    assert "status" not in inspect.signature(rp.assemble).parameters and "validity_status" not in inspect.signature(rp.assemble).parameters


def test_check_status_finds_a_wrong_status():
    d = make().to_dict()
    d["validity_status"] = "CONTEXT-DRIVEN"
    bad = rp.FlightReport.model_validate(d)
    assert rp.check_status(bad, TH, CONSTS) and "VALIDATED" in rp.check_status(bad, TH, CONSTS)[0]
    d = make().to_dict()
    d["validity_evidence"]["class_audit"]["preconditions"]["met"] = False
    assert rp.check_status(rp.FlightReport.model_validate(d), TH, CONSTS)  # met false means INCONCLUSIVE, the status says VALIDATED


def test_check_status_with_met_not_given_is_inconclusive():
    d = make().to_dict()
    d["validity_evidence"]["class_audit"]["preconditions"]["met"] = None
    assert rp.check_status(rp.FlightReport.model_validate(d), TH, CONSTS)  # the status says VALIDATED; with met not known it must be INCONCLUSIVE
    d["validity_status"] = "INCONCLUSIVE"
    assert rp.check_status(rp.FlightReport.model_validate(d), TH, CONSTS) == []


def test_infinity_in_the_audit_numbers_stops_and_nan_is_not_available():
    with pytest.raises(ValueError, match="cannot be written"):
        make(class_audit=audit_numbers(z=float("inf")))
    rep = make(class_audit=audit_numbers(z=float("nan")))
    assert rep.validity_evidence.class_audit.excess_overlap_z is None and rep.validity_status == "INCONCLUSIVE"


def test_shares_that_are_not_given_make_a_null_block_and_inconclusive():
    rep = make(attribution=attribution(m=None))
    a = rep.validity_evidence.attribution
    assert (a.monitoring, a.mixed, a.operational) == (None, None, None) and rep.validity_status == "INCONCLUSIVE"


def test_the_default_thresholds_are_the_locked_files():
    th = rp.p8_constants.load_thresholds()
    assert {k: th[k] for k in TH} == TH
    assert rp.p8_constants.constants()["MIN_CLASS_FLIGHTS"] == 50 and rp.p8_constants.constants()["ATTR_BAND"] == 0.05
    assert make(thresholds=None, constants=None).validity_status == "VALIDATED"


# ---------------------------------------------------------------------------------------------- the envelope sentence and the phases
def test_envelope_sentences():
    none = make(envelope_violations=[])
    assert rp.ENVELOPE_TEXT["none"] in none.summary and none.envelope_violations == []
    off = make(envelope_violations=rp.NOT_CONFIGURED)
    assert off.envelope_violations == "not configured" and rp.ENVELOPE_TEXT["off"] in off.summary
    ev = [{"channel": "E1 OilP", "value": 10.0, "limit": "min 20 psi", "source": "POH 172S §2 p.2-9"}, {"channel": "E1 CHT1", "value": 520.0, "limit": "max 500 F", "source": "POH 172S §2 p.2-9"},
          {"channel": "E1 OilP", "value": 9.0, "limit": "min 20 psi", "source": "POH 172S §2 p.2-9"}]
    some = make(envelope_violations=ev)
    assert "3 envelope violation(s) found: E1 CHT1, E1 OilP." in some.summary and len(some.envelope_violations) == 3


def test_numpy_numbers_in_the_envelope_list_are_accepted():
    rep = make(envelope_violations=[{"channel": "E1 OilP", "value": np.float32(10.5), "limit": "min 20 psi", "source": "POH"}])
    assert rep.envelope_violations[0].value == 10.5


# ---------------------------------------------------------------------------------------------- the text is a template and nothing else
def test_the_whole_summary_of_a_raised_validated_flight():
    rep = make(issue_set=[9, 2], envelope_violations=[])
    assert rep.summary == (
        "Maintenance score 0.930 (probability of the before-maintenance class from the binary head). "
        "The maintenance flag is raised: the conformal set holds only the before-maintenance class (target coverage 0.90). "
        "The conformal issue-class set has 2 of 19 classes; the grounding below is for the most probable one, Issue 10. "
        "Grounding for Issue 10: ATA chapter 80, POH section 7.10, NTSB system-node count 100; the top attributed channels include an expected channel of the class. "
        "Validity status VALIDATED: the audit passed and the share of the attribution on monitoring and mixed channels for this flight (0.800) is at or above the cut-off 0.7. "
        "No envelope violation was found.")


def test_the_whole_summary_of_a_flag_that_is_not_raised():
    rep = make(lac_set=(True, True), p_before=0.5, class_audit=audit_numbers(z=5000.0))
    assert rep.summary == (
        "Maintenance score 0.500 (probability of the before-maintenance class from the binary head). "
        "The maintenance flag is not raised: the conformal set holds both classes, so the model cannot decide at the target coverage 0.90. "
        "Validity status CONTEXT-DRIVEN: the audit of the binary task failed (excess-overlap z 5000.00, limit 2560; matched-pair accuracy drop 0.000, limit 0.02); "
        "the flag may reflect flight context and not system health. No envelope violation was found.")


def test_a_matrix_of_reports_is_always_valid_and_consistent():
    """G10.1 over a cross-product of made-up flights (4 flag states x 7 attribution shares x 7 audit cases x 4 issue sets = 784): every report validates, round-trips, has a status
    that Table P8-A gives again from the evidence in the report, and a summary with no unfilled field. All 9 (status, flag, grounding) combinations must occur."""
    import itertools
    audits = [{}, dict(r_eff=None), dict(loudness_ratio=0.001), dict(n_before=10), dict(z=3000.0), dict(z=None), dict(matched_pair_delta=0.05)]
    shares = [None, 0.2, 0.62, 0.68, 0.72, 0.78, 0.95]
    sets = [[], [4, 2], [9, 2, 5], [0]]
    lacs = [(False, True), (True, False), (True, True), (False, False)]
    seen, n = set(), 0
    for i, (lac, m, audit, issue_set) in enumerate(itertools.product(lacs, shares, audits, sets)):
        rep = make(flight_id=f"F{i}", p_before=(i % 101) / 100.0, lac_set=lac, class_audit=audit_numbers(**audit), attribution=attribution(m=m, top=("E1 OilT",) if i % 3 else ("IAS",)),
                   issue_set=issue_set, envelope_violations=rp.NOT_CONFIGURED if i % 5 == 0 else [])
        assert rp.FlightReport.model_validate_json(rep.to_json()) == rep
        assert rp.check_status(rep, TH, CONSTS) == []
        assert not re.search(r"[{}]", rep.summary) and rep.summary.isascii()
        seen.add((rep.validity_status, rep.binary_flag.value, rep.grounding is not None))
        n += 1
    assert n == 4 * 7 * 7 * 4
    assert seen == {(s, f, g) for s in rp.STATUSES for f, g in ((False, False), (True, True), (True, False))}


# ---------------------------------------------------------------------------------------------- inputs from files
def test_every_real_issue_map_entry_assembles():
    real = im.load()
    assert len(real) == 19
    for i, e in enumerate(real):
        rep = make(issue_entries=real, issue_set=[i], ntsb_counts=None)
        assert rep.issue_class_set == [e["class"]]
        assert (rep.grounding is not None) == (e["verified"] is True)
        if rep.grounding is not None:
            assert rep.grounding.poh_section == e["poh_section"] and rep.grounding.expected_channels == list(e["expected_channels"])


def counts_file(tmp_path, classes, schema="ntsb_counts/1"):
    (tmp_path / "grounding").mkdir(parents=True, exist_ok=True)
    (tmp_path / rp.NTSB_COUNTS).write_text(json.dumps({"schema": schema, "classes": classes}))
    return tmp_path


def test_load_ntsb_counts(tmp_path):
    assert rp.load_ntsb_counts(tmp_path) is None  # no file: FB9.2
    root = counts_file(tmp_path, [{"target_class": 1, "class": "a", "ntsb_codes": ["F:01"], "n_events": 5, "event_ids": []},
                                  {"target_class": 2, "class": "b", "ntsb_codes": [], "n_events": 0, "event_ids": []},
                                  {"target_class": 3, "class": "c", "ntsb_codes": ["O:340"], "n_events": 0, "event_ids": []}])
    assert rp.load_ntsb_counts(root) == {1: 5, 3: 0}  # class 2 has no code: left out; class 3 has a code and no event: 0
    with pytest.raises(ValueError):
        rp.load_ntsb_counts(counts_file(tmp_path / "x", [], schema="other/1"))


def test_load_model_version(tmp_path):
    with pytest.raises(ValueError, match="missing"):
        rp.load_model_version(tmp_path)
    (tmp_path / "weights").mkdir()
    man = {"schema": rp.MANIFEST_SCHEMA, "models": {"Fstar": {"sha256": VERSION}, "A0": {"sha256": "cd" * 32}}}
    (tmp_path / rp.MANIFEST).write_text(json.dumps(man))
    assert rp.load_model_version(tmp_path) == VERSION
    man["models"]["Fstar"]["sha256"] = "xyz"
    (tmp_path / rp.MANIFEST).write_text(json.dumps(man))
    with pytest.raises(ValidationError):
        rp.load_model_version(tmp_path)
    man["schema"] = "other"
    (tmp_path / rp.MANIFEST).write_text(json.dumps(man))
    with pytest.raises(ValueError, match="not a"):
        rp.load_model_version(tmp_path)


def test_the_real_manifest_gives_the_model_version():
    if not (ROOT / rp.MANIFEST).exists():
        pytest.skip("weights/MANIFEST.json is not here (P10.A2 not installed)")
    v = rp.load_model_version()
    assert re.match(rp.VERSION_PATTERN, v) and v == json.loads((ROOT / rp.MANIFEST).read_text())["models"]["Fstar"]["sha256"]
