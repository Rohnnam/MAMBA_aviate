"""G9.4: the grounding fields of the FlightReport (CONTEXT 11.4), and builders that make exactly these fields.  (DEC-68 (c).)

The pydantic FlightReport is written in P10.8 (grounding/report.py). This module holds the field names of the grounding part, as CONTEXT 11.4
writes them, and builds the dicts that P10.8 will put into the report. Gate G9.4 compares what the builders produce with those names.

Rule of CONTEXT 11.4: no field may be emitted without a computed source. So `grounding` is built from a verified issue-map entry only, and
`ntsb_precedent_count` is left out when there is no NTSB count (FB9.2).
"""
from __future__ import annotations

BINARY_FLAG_KEYS = ("value", "coverage_target", "empirical_coverage")
ENVELOPE_VIOLATION_KEYS = ("channel", "value", "limit", "source")
GROUNDING_KEYS = ("ata_chapter", "poh_section", "expected_channels", "attribution_matches_expected", "ntsb_precedent_count")
# top-level names of CONTEXT 11.4 that this module is about
TOP_LEVEL = {"binary_flag": BINARY_FLAG_KEYS, "issue_class_set": None, "envelope_violations": ENVELOPE_VIOLATION_KEYS, "grounding": GROUNDING_KEYS}


def attribution_matches_expected(top_channels, expected_channels):
    """True if at least one of the top attributed channels is an expected channel of the issue class.
    None if the class has no expected channels (nothing to compare; the field is then not a yes or no)."""
    if not expected_channels:
        return None
    return bool(set(top_channels) & set(expected_channels))


def grounding_block(entry, top_channels, ntsb_precedent_count=None):
    """The `grounding` dict of a report for one issue-map entry (a dict of grounding/issue_map.yaml).

    entry must have verified: true (no unverified grounding is emitted). top_channels: the top channels of the attribution (P10 supplies them).
    ntsb_precedent_count: int from the NTSB counts file, or None (FB9.2: the key is then omitted).
    """
    if entry.get("verified") is not True:
        raise ValueError(f"issue-map entry {entry.get('class')!r} is not verified; no grounding is emitted for it")
    g = {
        "ata_chapter": entry["ata_chapter"],
        "poh_section": entry["poh_section"],
        "expected_channels": list(entry["expected_channels"]),
        "attribution_matches_expected": attribution_matches_expected(top_channels, entry["expected_channels"]),
    }
    if ntsb_precedent_count is not None:
        g["ntsb_precedent_count"] = int(ntsb_precedent_count)
    return g


def binary_flag_block(value, coverage_target, empirical_coverage):
    return {"value": bool(value), "coverage_target": float(coverage_target), "empirical_coverage": float(empirical_coverage)}
