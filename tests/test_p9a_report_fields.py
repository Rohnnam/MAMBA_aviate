"""G9.4: the grounding fields agree with the FlightReport schema of CONTEXT 11.4.

The pydantic FlightReport is written in P10.8. Until then the schema is the JSON block of CONTEXT 11.4. CONTEXT11_4 below is a copy of that
block, made by Claude from the project document 'context' on 2026-11-20. If the repository holds a CONTEXT.md, the block in that file is compared too.
"""
import copy
import json
import re

import numpy as np
import pytest

from grounding import envelopes as ev
from grounding import issue_map as im
from grounding import report_fields as rf

CONTEXT11_4 = r"""
{
  "flight_id": "...",
  "aircraft_id": "...",
  "model_version": "<hash>",
  "maintenance_score": 0.0,
  "binary_flag": {"value": true, "coverage_target": 0.9, "empirical_coverage": 0.0},
  "issue_class_set": ["..."],
  "validity_status": "VALIDATED | CONTEXT-DRIVEN | INCONCLUSIVE",
  "validity_evidence": {
    "class_audit": {"excess_overlap_z": 0.0,
                    "preconditions": {"r_eff": 0.0, "loudness_ratio": 0.0, "met": true},
                    "matched_pair_delta": 0.0},
    "attribution": {"monitoring": 0.0, "mixed": 0.0, "operational": 0.0,
                    "top_channels": ["..."]}
  },
  "envelope_violations": [{"channel": "...", "value": 0.0, "limit": "...", "source": "POH 172S §2 p.?"}],
  "grounding": {"ata_chapter": "...", "poh_section": "...", "expected_channels": ["..."],
                "attribution_matches_expected": true, "ntsb_precedent_count": 0},
  "phases": [{"phase": "climb", "start_s": 0, "end_s": 0}]
}
"""

ENTRIES = im.load()


def _keys_of(schema):
    return {
        "binary_flag": tuple(schema["binary_flag"]),
        "envelope_violations": tuple(schema["envelope_violations"][0]),
        "grounding": tuple(schema["grounding"]),
    }


def test_the_field_names_are_those_of_context_11_4():
    s = json.loads(CONTEXT11_4)
    k = _keys_of(s)
    assert k["binary_flag"] == rf.BINARY_FLAG_KEYS
    assert k["envelope_violations"] == rf.ENVELOPE_VIOLATION_KEYS
    assert k["grounding"] == rf.GROUNDING_KEYS
    assert isinstance(s["issue_class_set"], list)
    assert set(rf.TOP_LEVEL) <= set(s)


def test_the_block_in_a_context_md_file_if_the_repository_has_one():
    for p in (im.ROOT / "CONTEXT.md", im.ROOT / "docs" / "CONTEXT.md"):
        if not p.is_file():
            continue
        t = p.read_text(encoding="utf-8")
        h = re.search(r"^#+ .*FlightReport schema.*$", t, flags=re.M)
        b = re.search(r"```json\n(.*?)\n```", t[h.end():], flags=re.S) if h else None
        if not b:
            pytest.skip(f"{p.name} has no heading 'FlightReport schema' followed by a json block; the copy in this test is the reference")
        s = json.loads(b.group(1))
        k = _keys_of(s)
        assert k["binary_flag"] == rf.BINARY_FLAG_KEYS and k["envelope_violations"] == rf.ENVELOPE_VIOLATION_KEYS and k["grounding"] == rf.GROUNDING_KEYS
        return
    pytest.skip("the repository has no CONTEXT.md; the copy in this test is the reference")


def verified(e):
    e = copy.deepcopy(e)
    e["verified"] = True
    return e


@pytest.mark.parametrize("entry", ENTRIES, ids=[str(i) for i in range(1, 20)])
def test_the_grounding_block_of_every_real_entry_has_exactly_the_schema_keys(entry):
    g = rf.grounding_block(verified(entry), top_channels=["E1 OilT"], ntsb_precedent_count=12)
    assert tuple(g) == rf.GROUNDING_KEYS
    assert g["ntsb_precedent_count"] == 12 and isinstance(g["ntsb_precedent_count"], int)
    assert g["ata_chapter"] is None or isinstance(g["ata_chapter"], str)
    assert isinstance(g["poh_section"], str) and isinstance(g["expected_channels"], list)
    assert g["attribution_matches_expected"] in (True, False, None)


def test_without_an_ntsb_count_the_key_is_left_out_fb9_2():
    g = rf.grounding_block(verified(ENTRIES[0]), ["E1 CHT1"])
    assert tuple(g) == tuple(k for k in rf.GROUNDING_KEYS if k != "ntsb_precedent_count")


def test_no_grounding_for_an_unverified_entry():
    e = copy.deepcopy(ENTRIES[0])
    e["verified"] = False
    with pytest.raises(ValueError, match="not verified"):
        rf.grounding_block(e, [])


def test_attribution_matches_expected():
    assert rf.attribution_matches_expected(["E1 OilT", "OAT"], ["E1 OilT", "E1 OilP"]) is True
    assert rf.attribution_matches_expected(["OAT", "IAS"], ["E1 OilT", "E1 OilP"]) is False
    assert rf.attribution_matches_expected(["OAT"], []) is None            # nothing expected: not a yes or no
    assert rf.attribution_matches_expected([], ["E1 OilT"]) is False


def test_the_expected_channels_are_copied_not_shared():
    e = verified(ENTRIES[1])
    g = rf.grounding_block(e, [])
    g["expected_channels"].append("x")
    assert "x" not in e["expected_channels"]


def test_binary_flag_block_and_envelope_violation_have_the_schema_keys():
    b = rf.binary_flag_block(1, 0.9, 0.0)
    assert tuple(b) == rf.BINARY_FLAG_KEYS and b["value"] is True and isinstance(b["coverage_target"], float)
    cfg = {"schema": "envelopes_c172s/1", "enabled": True, "source_document": "made-up",
           "limits": [{"channel": "E1 OilT", "kind": "max", "value": 100.0, "unit": "degF", "poh_section": "2", "poh_page": "9"}]}
    v = ev.check_flight(cfg, {"E1 OilT": np.array([120.0])})
    assert len(v) == 1 and tuple(v[0]) == rf.ENVELOPE_VIOLATION_KEYS
    assert re.fullmatch(r"POH 172S §\S+ p\.\S+", v[0]["source"])
