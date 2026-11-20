"""P9C-1: grounding/ntsb_explore.py on a made-up export in the layout of grounding.ntsb (the real NTSB file is not used here)."""
import csv
import json
from pathlib import Path

import pytest

from grounding import ntsb
from grounding import ntsb_explore as ex

AIRCRAFT = [
    ["ev_id", "Aircraft_Key", "acft_make", "acft_model", "acft_series", "owner_street", "regis_no"],
    ["E1", "1", "CESSNA", "172S", "", "SECRETSTREET 1", "N12345"],
    ["E2", "1", "Cessna", "172N", "", "SECRETSTREET 2", "N22222"],
    ["E3", "1", "Cessna ", " 172", "", "SECRETSTREET 3", "N33333"],
    ["E4", "1", "REIMS", "F172N", "", "SECRETSTREET 4", "N44444"],
    ["E5", "1", "CESSNA", "172RG", "", "SECRETSTREET 5", "N55555"],
    ["E6", "1", "CESSNA", "182", "", "SECRETSTREET 6", "N66666"],
    ["E7", "1", "PIPER", "PA28", "172", "SECRETSTREET 7", "N77777"],
    ["E1", "2", "CESSNA", "152", "", "SECRETSTREET 8", "N88888"],
    ["E8", "1", "CESSNA", "SKYHAWK", "172p", "SECRETSTREET 9", "N99999"],
]
EVENTS = [["ev_id", "ev_year", "narr"], ["E1", "2010", "x"], ["E2", "2010", "x"], ["E3", "2012", "x"], ["E4", "2013", "x"], ["E5", "2014", "x"], ["E6", "2015", "x"], ["E7", "2016", "x"]]
FCOLS = ["ev_id", "Aircraft_Key", "finding_no", "finding_code", "finding_description", "category_no", "subcategory_no", "section_no", "subsection_no", "modifier_no", "Cause_Factor"]
ENG = "Aircraft-Aircraft power plant-Engine (reciprocating)-Recip eng cyl section-Failure"
FINDINGS = [
    FCOLS,
    ["E1", "1", "1", "1", ENG + " - C", "01", "02", "03", "04", "05", "C"],
    ["E1", "1", "2", "1", ENG + " - C", "01", "02", "03", "04", "05", "C"],                       # a repeated row counts once
    ["E1", "1", "3", "2", "Personnel issues-Task performance-Inspection-Preflight inspection-Pilot - F", "03", "01", "02", "01", "01", "F"],
    ["E2", "1", "1", "1", ENG + " - C", "01", "02", "03", "04", "05", "C"],
    ["E2", "1", "2", "3", "Aircraft-Aircraft power plant-Engine (reciprocating)-(general)-Unknown/Not determined", "01", "02", "03", "00", "09", ""],
    ["E3", "1", "1", "4", "Aircraft-Aircraft oper/perf/capability-Performance/control parameters-Airspeed-Not attained/maintained - C", "01", "01", "01", "02", "03", "C"],
    ["E4", "1", "1", "1", ENG + " - C", "01", "02", "03", "04", "05", "C"],                       # REIMS: not selected
    ["E5", "1", "1", "5", "Not determined-Not determined", "99", "99", "", "", "", ""],           # fewer than 5 levels
    ["E6", "1", "1", "1", ENG + " - C", "01", "02", "03", "04", "05", "C"],                       # 182: not selected
    ["E1", "2", "1", "1", ENG + " - C", "01", "02", "03", "04", "05", "C"],                       # a 152 in the same event: not selected
    ["E1", "1", "4", "6", "Aircraft-Landing gear-Non-retractable-Main gear-Collapsed - C", "01", "05", "06", "07", "08", "C"],   # a hyphen inside a level: 6 pieces
]
SEQ = [
    ["ev_id", "Aircraft_Key", "Occurrence_No", "Occurrence_Code", "Occurrence_Description", "phase_no"],
    ["E1", "1", "1", "350", "Loss of engine power (partial)", "540"],
    ["E2", "1", "1", "350", "Loss of engine power (partial)", "540"],
    ["E3", "1", "1", "180", "Hard landing", "600"],
    ["E6", "1", "1", "190", "Fuel exhaustion", "540"],
]


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)


def make_export(tmp_path, drop_col=None):
    out = tmp_path / "ntsb"
    (out / "tables").mkdir(parents=True)
    tables = []
    for name, rows in (("aircraft", AIRCRAFT), ("events", EVENTS), ("Findings", FINDINGS), ("Events_Sequence", SEQ)):
        if drop_col and drop_col[0] == name:
            rows = [[c for c in r if True] for r in rows]
            i = rows[0].index(drop_col[1])
            rows = [r[:i] + r[i + 1:] for r in rows]
        write_csv(out / "tables" / f"{name}.csv", rows)
        tables.append({"name": name, "file": f"tables/{name}.csv", "rows": len(rows) - 1, "columns": rows[0], "csv_sha256": "x"})
    man = {"schema": ntsb.SCHEMA, "downloaded": "2026-11-20", "source": {"file": "avall.zip", "bytes": 1, "sha256": "ab" * 32, "zip_member": "avall.mdb", "zip_member_date_time": [2026, 11, 1, 6, 49, 52]},
           "mdb": "avall.mdb", "tables": tables}
    (out / ntsb.MANIFEST).write_text(json.dumps(man), encoding="utf-8")
    return out


def test_parse_description():
    assert ex.parse_description(ENG + " - C") == (("Aircraft", "Aircraft power plant", "Engine (reciprocating)", "Recip eng cyl section", "Failure"), "C")
    assert ex.parse_description("a-b-c-d-e - F")[1] == "F"
    assert ex.parse_description("a-b-c-d-e") == (("a", "b", "c", "d", "e"), "")
    assert ex.parse_description("Not determined-Not determined")[0] == ("Not determined", "Not determined")


def test_exploration_rule_is_case_and_space_insensitive_and_needs_make_and_model():
    assert ex.is_selected("Cessna ", " 172") and ex.is_selected("CESSNA", "172RG") and ex.is_selected("cessna aircraft co", "172S")
    assert not ex.is_selected("REIMS", "F172N") and not ex.is_selected("CESSNA", "182") and not ex.is_selected("PIPER", "172")


def test_rows_returns_only_the_wanted_columns(tmp_path):
    out = make_export(tmp_path)
    r = list(ex.rows(out / "tables" / "aircraft.csv", ["ev_id", "acft_model"]))
    assert r[0] == {"ev_id": "E1", "acft_model": "172S"} and all(set(x) == {"ev_id", "acft_model"} for x in r)
    with pytest.raises(ntsb.Stop):
        list(ex.rows(out / "tables" / "aircraft.csv", ["nope"]))


def test_collect_counts_by_hand(tmp_path):
    out = make_export(tmp_path)
    man = ntsb.load_manifest(out)
    r = ex.collect(man, out, min_events=1)
    assert r["n_aircraft_records"] == 9 and r["has_series"]
    assert sum(r["models"].values()) == 5 and r["models"][("CESSNA", "172S")] == 1 and r["models"][("REIMS", "F172N")] == 1 and r["models"][("CESSNA", "172")] == 1
    assert r["makes_of_172"]["CESSNA"] == 4 and r["makes_of_172"]["REIMS"] == 1
    assert dict(r["series_only"]) == {("CESSNA", "SKYHAWK", "172P"): 1}      # a PIPER with 172 in the series is not Cessna; the SKYHAWK is listed but not selected
    assert r["n_selected_aircraft"] == 4 and r["n_selected_events"] == 4          # E1, E2, E3, E5
    assert dict(r["years"]) == {"2010": 2, "2012": 1, "2014": 1}
    assert r["n_findings_rows"] == 8 and r["n_irregular"] == 2 and r["n_selected_with_finding"] == 4
    assert dict(r["marker_rows"]) == {"C": 5, "F": 1, "(none)": 2}
    assert sum(r["irregular"].values()) == 2 and any("Non-retractable" in d for d in r["irregular"])
    pc = r["prefix_counts"]
    eng = ("Aircraft", "Aircraft power plant", "Engine (reciprocating)", "Recip eng cyl section", "Failure")
    assert pc[("Aircraft",)] == 3 and pc[eng] == 2 and pc[eng[:4]] == 2 and pc[eng[:3]] == 2 and pc[eng[:2]] == 2         # E1 and E2; E1 counted once although it has two rows
    assert pc[("Aircraft", "Aircraft power plant", "Engine (reciprocating)", "(general)")] == 1
    assert pc[("Personnel issues",)] == 1 and pc[("Not determined",)] == 1 and pc[("Not determined", "Not determined")] == 1
    assert r["prefix_codes"][eng] == "01.02.03.04.05" and r["prefix_codes"][eng[:2]] == "01.02"
    assert dict(r["occurrences"]) == {("350", "Loss of engine power (partial)"): 2, ("180", "Hard landing"): 1}


def test_render_text_and_privacy(tmp_path):
    out = make_export(tmp_path)
    lines = ex.explore(out, min_events=1, file=open(tmp_path / "sink.txt", "w"))
    text = "\n".join(lines)
    assert "NOT the final rule" in text and "4 aircraft records in 4 events" in text and "downloaded 2026-11-20" in text and "[2026, 11, 1, 6, 49, 52]" in text
    assert "L5   Aircraft | Aircraft power plant | Engine (reciprocating) | Recip eng cyl section | Failure   events=2   codes=01.02.03.04.05" in text
    assert "in the exploration selection" in text
    # the performance subtree is shown to level 2 only
    assert "L2   Aircraft | Aircraft oper/perf/capability" in text and not any(l.lstrip().startswith("L3") and "oper/perf/capability" in l for l in lines)
    # nothing of the owner, registration or narrative columns, in the printout or in the saved file
    saved = (out / ex.OUT_NAME).read_text(encoding="utf-8")
    for bad in ("SECRETSTREET", "N12345", "N88888"):
        assert bad not in text and bad not in saved
    assert saved == text + "\n"


def test_min_events_filters_lines_but_not_level_1(tmp_path):
    out = make_export(tmp_path)
    lines = ex.explore(out, min_events=2, write=False, file=open(tmp_path / "sink.txt", "w"))
    text = "\n".join(lines)
    assert "(general)" not in text            # one record only
    assert "L1 Aircraft" in text and "L1 Personnel issues" in text and "L1 Not determined" in text


def test_rarest_pairs_are_counted_when_not_shown(tmp_path):
    out = make_export(tmp_path)
    text = "\n".join(ex.explore(out, top_models=2, min_events=1, write=False, file=open(tmp_path / "sink.txt", "w")))
    # 5 distinct pairs with 172 (CESSNA 172S, CESSNA 172N, CESSNA 172, REIMS F172N, CESSNA 172RG), 5 records; the two shown have 1 record each
    assert "not shown: the 3 rarest pairs, 3 records" in text


def test_without_a_series_column_it_still_runs_and_says_so(tmp_path):
    out = make_export(tmp_path, drop_col=("aircraft", "acft_series"))
    lines = ex.explore(out, min_events=1, write=False, file=open(tmp_path / "sink.txt", "w"))
    text = "\n".join(lines)
    assert "no acft_series column" in text and "4 aircraft records in 4 events" in text


def test_series_and_irregular_lines_are_printed(tmp_path):
    out = make_export(tmp_path)
    text = "\n".join(ex.explore(out, min_events=1, write=False, file=open(tmp_path / "sink.txt", "w")))
    assert "whose acft_series has: 1 records" in text and "model 'SKYHAWK'  series '172P'" in text
    assert "irregular text (1 rows)" in text and "Non-retractable" in text


def test_missing_column_or_manifest_stops(tmp_path, capsys):
    out = make_export(tmp_path, drop_col=("Findings", "finding_description"))
    with pytest.raises(ntsb.Stop, match="lacks the columns"):
        ex.explore(out, write=False)
    assert ex.main(["--out", str(out)]) == 1
    assert "STOP:" in capsys.readouterr().err
    assert ex.main(["--out", str(tmp_path / "nowhere")]) == 1


def test_it_changes_no_table_file(tmp_path):
    out = make_export(tmp_path)
    before = {p.name: p.read_bytes() for p in (out / "tables").glob("*.csv")}
    ex.explore(out, write=False, file=open(tmp_path / "sink.txt", "w"))
    assert before == {p.name: p.read_bytes() for p in (out / "tables").glob("*.csv")}
