"""P10.H, job A (DEC-82): the three places where the Streamlit dashboard cut text off.

  1. Aircraft page, grounding table: the row "Expected channels" ended with "E1 CH..."  -> a text line under the table.
  2. Audit page, "Pooled over the four fold models": the Note cell stopped mid-sentence   -> a caption under the table.
  3. Audit page, the wide per-class table: verdict cells were cut ("VALIDATED (step 5, cla") -> short cells in a table whose cells wrap; the numbers of the
     audits that were run are two narrow tables; the reasons of the audits that were not run are in a wrapping table.
What the pages show did not change: the same data, from the same functions. Skipped where streamlit is not installed (it is pinned in requirements.lock).
"""
import copy
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402
from test_p10d_dashboard import app, go, world  # noqa: E402,F401  (the fixtures and helpers of the page tests)

from grounding.report import FlightReport  # noqa: E402
from serve import dashboard as dash  # noqa: E402
from serve import dashdata as dd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = str(ROOT / "serve" / "dashboard.py")
EXPECTED = ["E1 RPM", "E1 FFlow", "E1 EGT1", "E1 EGT2", "E1 EGT3", "E1 EGT4", "E1 CHT1", "E1 CHT2", "E1 CHT3", "E1 CHT4"]  # the 10 channels of "engine run rough"
SHORT = set(dd.STATUSES) | {"not audited", "absent"}


# ---------------------------------------------------------------------------------------------- data layer
def test_split_long_takes_the_long_rows_out_and_keeps_the_order():
    pairs = [("A", 1), ("Expected channels", "x, y"), ("B", None)]
    short, long = dd.split_long(pairs)
    assert short == [("A", 1), ("B", None)] and long == [("Expected channels", "x, y")]
    assert dd.split_long([("A", 1)], long=()) == ([("A", 1)], [])


def test_the_class_table_has_a_short_form_and_the_long_form_is_unchanged():
    audit = dd.load_audit(ROOT)
    long, short = dd.class_cells(audit["clean"], audit["names"]), dd.class_cells(audit["clean"], audit["names"], short=True)
    assert len(long) == len(short) == 19 and [r["Class"] for r in long] == [r["Class"] for r in short]
    fold_cols = [c for c in short[0] if c.startswith("Fold ") and c != "Folds audited"]
    assert len(fold_cols) == 4
    for lr, sr in zip(long, short):
        assert lr["Folds audited"] == sr["Folds audited"] and lr["Name"] == sr["Name"]
        for c in fold_cols:
            assert sr[c] in SHORT, (sr["Class"], c, sr[c])
            assert lr[c].startswith(sr[c])  # the long cell is the short one and its step and class audit: nothing else changed
    assert any("step" in lr[c] for lr in long for c in fold_cols)  # the default is still the long form (the P10D tests read it)


# ---------------------------------------------------------------------------------------------- the Audit page
def table_frames(at):
    return {t.value.columns[0] + "|" + t.value.columns[1]: t.value for t in at.table}


def test_the_per_class_table_wraps_and_holds_every_class_with_the_verdict_only(app, world):
    at = go(app.run(), "Audit")
    audit = dd.load_audit(ROOT)
    f = next(t.value for t in at.table if t.value.columns[0] == "Class" and "Fold 0" in t.value.columns)
    assert len(f) == 19 and list(f["Class"]) == list(range(1, 20))
    for c in ("Fold 0", "Fold 1", "Fold 2", "Fold 3"):
        assert set(f[c]) <= SHORT, set(f[c]) - SHORT
    assert list(f["Name"]) == list(audit["names"])  # the names are whole
    assert not any(d.value.columns[0] == "Class" for d in at.dataframe)  # a dataframe cell cuts; this table is not one
    assert dd.TEXT["audit_class_note"] in " ".join(c.value for c in at.caption)


def test_the_numbers_of_the_class_audits_that_were_run_are_two_narrow_tables(app, world):
    at = go(app.run(), "Audit")
    runs = dd.class_stat_rows(dd.load_audit(ROOT)["clean"], dd.load_audit(ROOT)["names"])
    wide = [d.value for d in at.dataframe if "Before flights" in d.value.columns and "Name" in d.value.columns]
    nums = [d.value for d in at.dataframe if "Median m" in d.value.columns and "Fold" in d.value.columns and "Name" not in d.value.columns and "Class" in d.value.columns]
    assert len(wide) == 1 and len(nums) == 1 and len(wide[0]) == len(nums[0]) == len(runs) == 17
    assert len(wide[0].columns) == 7 and len(nums[0].columns) == 7  # one table of twelve columns was wider than the page
    assert list(wide[0]["Class"]) == list(nums[0]["Class"]) == [r["Class"] for r in runs]
    assert list(wide[0]["Validity status"]) == [r["Validity status"] for r in runs]
    assert [float(x) for x in nums[0]["z"]] == [r["z"] for r in runs]


def test_the_reasons_of_the_audits_that_were_not_run_are_whole_in_a_wrapping_table(app, world):
    at = go(app.run(), "Audit")
    rows = dd.not_run_rows(dd.load_audit(ROOT)["clean"], dd.load_audit(ROOT)["names"])
    f = next(t.value for t in at.table if "Reason" in t.value.columns)
    assert len(f) == len(rows) == 59 and list(f["Reason"]) == [r["Reason"] for r in rows]  # every sentence, to its last word
    assert not any("Reason" in d.value.columns for d in at.dataframe)


def test_the_note_of_the_pooled_row_is_a_caption_under_its_table(app, world):
    at = go(app.run(), "Audit")
    pooled = dd.pooled_row(dd.load_audit(ROOT)["clean"])
    t = next(d.value for d in at.dataframe if d.value.columns[0] == "Validity status" and "Fold" not in d.value.columns)
    assert "Note" not in t.columns and len(t) == 1  # the pooled table is the numbers
    assert dash.md_text(pooled["Note"]) in [c.value for c in at.caption]  # the whole sentence, as a line


def test_the_audit_page_still_has_its_sections_and_every_text(app, world):
    at = go(app.run(), "Audit")
    assert [h.value for h in at.subheader] == ["Induced-failure suite: confusion matrix", "Clean audit of the DEV folds: binary task",
                                              "Clean audit of the DEV folds: per issue class", "Status of the DEV flights"]
    caps = " ".join(c.value for c in at.caption)
    for k in ("audit_in_sample", "audit_reading", "audit_fold_note"):
        assert dd.TEXT[k] in caps
    assert [e.label for e in at.expander] == ["The same suite with the grids of the PLAN as written", "Numbers of the class audits that were run",
                                              "Class audits that were not run, and why", "Connection"]  # the last one is the sidebar's


# ---------------------------------------------------------------------------------------------- the Aircraft page, grounding
def flagged_report(expected=EXPECTED, **over):
    d = {
        "flight_id": "f1", "aircraft_id": "N9", "model_version": "0" * 64, "maintenance_score": 0.93,
        "binary_flag": {"value": True, "coverage_target": 0.9, "empirical_coverage": 0.8993}, "issue_class_set": ["engine run rough", "engine idle/rpm issue"],
        "validity_status": "VALIDATED",
        "validity_evidence": {"class_audit": {"excess_overlap_z": 70.2, "preconditions": {"r_eff": 15.5, "loudness_ratio": 0.13, "met": True}, "matched_pair_delta": -0.002},
                              "attribution": {"monitoring": 0.5, "mixed": 0.3, "operational": 0.2, "top_channels": ["E1 CHT2", "E1 OilP", "volt1"]}},
        "envelope_violations": "not configured",
        "grounding": {"ata_chapter": "74 Ignition", "poh_section": "7", "expected_channels": list(expected), "attribution_matches_expected": True, "ntsb_precedent_count": 3},
        "phases": [{"phase": "climb", "start_s": 0.0, "end_s": 10.0}], "summary": "Summary of the report.",
    }
    d.update(over)
    return FlightReport.model_validate(d).to_dict()


class Stub:
    """What the Aircraft page asks of a client: health, fleet, state, reports (base_url too)."""
    base_url = "http://stub"

    def __init__(self, reports):
        self._r = reports

    def health(self):
        return {"http_status": 200, "status": "ok", "model_version": "0" * 64, "n_aircraft": 1}

    def fleet(self):
        return [{"aircraft_id": "N9"}]

    def state(self, aircraft_id):
        return {"n_flights": len(self._r), "last_flight_id": self._r[-1]["flight_id"], "live": None, "n_embeddings": 1, "embed_fifo": 50, "n_maintenance": 0}

    def reports(self, aircraft_id):
        return copy.deepcopy(self._r)


def aircraft_page(monkeypatch, tmp_path, reports):
    monkeypatch.setattr(dd, "default_client", lambda: Stub(reports))
    monkeypatch.setenv(dd.LOGS_ENV, str(tmp_path / "logs"))
    monkeypatch.setenv(dd.ROOT_ENV, str(ROOT))
    at = AppTest.from_file(SCRIPT, default_timeout=60).run()
    return go(at, "Aircraft")


def grounding_table(at):
    return next(d.value for d in at.dataframe if list(d.value.columns) == ["Field", "Value"] and "ATA chapter" in set(d.value["Field"]))


def test_the_expected_channels_are_a_text_line_under_the_grounding_table(monkeypatch, tmp_path):
    at = aircraft_page(monkeypatch, tmp_path, [flagged_report()])
    g = grounding_table(at)
    assert "Expected channels" not in set(g["Field"])  # not in a cell
    assert dict(zip(g["Field"], g["Value"]))["ATA chapter"] == "74 Ignition"
    line = "**Expected channels**  \n" + dash.md_text(", ".join(EXPECTED))
    assert line in [m.value for m in at.markdown]  # all ten names, to the last
    assert "E1 CHT4" in line and "..." not in line
    assert dd.TEXT["ntsb_note"] in [c.value for c in at.caption]  # the caption that followed the table still follows it


def test_the_line_is_written_in_the_place_after_the_table_and_before_the_ntsb_caption(monkeypatch, tmp_path):
    at = aircraft_page(monkeypatch, tmp_path, [flagged_report()])
    kinds = [(e.type, getattr(e, "value", None)) for e in at.main if e.type in ("markdown", "caption")]
    texts = [v for _, v in kinds if isinstance(v, str)]
    i = texts.index("**Expected channels**  \n" + dash.md_text(", ".join(EXPECTED)))
    assert texts[i - 1] == "**Grounding**" and texts[i + 1] == dd.TEXT["ntsb_note"]


def test_a_class_with_no_expected_channel_says_not_computed_and_no_report_is_hurt(monkeypatch, tmp_path):
    at = aircraft_page(monkeypatch, tmp_path, [flagged_report(expected=[])])
    assert "**Expected channels**  \n" + dd.TEXT["not_computed"] in [m.value for m in at.markdown]
    at2 = aircraft_page(monkeypatch, tmp_path, [flagged_report(binary_flag={"value": False, "coverage_target": 0.9, "empirical_coverage": 0.8993}, issue_class_set=[], grounding=None)])
    assert dd.TEXT["no_grounding"] in [m.value for m in at2.markdown]  # a report without grounding is still said to have none


def test_a_value_with_markdown_marks_is_shown_as_it_is(monkeypatch, tmp_path):
    odd = ["E1 *x*", "a_b", "[c](d)"]
    at = aircraft_page(monkeypatch, tmp_path, [flagged_report(expected=odd)])
    assert "**Expected channels**  \n" + dash.md_text(", ".join(odd)) in [m.value for m in at.markdown]
    assert dash.md_text("a_b") == "a\\_b"
