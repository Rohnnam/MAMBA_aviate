"""P9C-2: grounding/ntsb_counts.py on a made-up export in the layout of grounding.ntsb (the real NTSB file is not used here; DEC-71 (f))."""
import csv
import hashlib
import json
import re
from pathlib import Path

import pytest

from grounding import issue_map as im
from grounding import ntsb
from grounding import ntsb_counts as nc

ROOT = Path(__file__).resolve().parents[1]

AIRCRAFT = [
    ["ev_id", "Aircraft_Key", "acft_make", "acft_model", "owner_street"],
    ["E1", "1", "CESSNA", "172S", "SECRET 1"],
    ["E1", "2", "CESSNA", "152", "SECRET 2"],
    ["E2", "1", "Cessna", "172N", "SECRET 3"],
    ["E3", "1", "CESSNA AIRCRAFT COMPANY", "172 - S", "SECRET 4"],
    ["E4", "1", "TEXTRON AVIATION INC", "172S", "SECRET 5"],
    ["E5", "1", "CESSNA", "172RG", "SECRET 6"],
    ["E6", "1", "REIMS", "F172N", "SECRET 7"],
    ["E7", "1", "REIMS AVIATION CESSNA", "F172N", "SECRET 8"],
    ["E8", "1", "CESSNA", "182", "SECRET 9"],
    ["E9", "1", "CESSNA", "R172K", "SECRET 10"],
    ["E10", "1", "PIPER", "172", "SECRET 11"],
    ["E11", "1", "CESSNA", "CE-172M", "SECRET 12"],
    ["E12", "1", "CESSNA", "172 SP", "SECRET 13"],
    ["E13", "1", "CESSNA", "172S1", "SECRET 14"],
    ["E15", "1", "CESSNA", "FR172J", "SECRET 15"],
    ["E16", "1", "CESSNA", "P172D", "SECRET 16"],
    ["E17", "1", "CESSNA", "172XP", "SECRET 17"],
]
YEARS = {"E1": 2010, "E2": 2010, "E3": 2012, "E4": 2013, "E5": 2014, "E6": 2015, "E7": 2016, "E8": 2017, "E9": 2018, "E10": 2019, "E11": 2020, "E12": 2021,
         "E13": 2022, "E15": 2023, "E16": 2024, "E17": 2025}
EVENTS = [["ev_id", "ev_year", "narr"]] + [[e, str(y), "text"] for e, y in YEARS.items()]
FC = ["ev_id", "Aircraft_Key", "finding_no", "finding_description", "category_no", "subcategory_no", "section_no", "subsection_no", "modifier_no", "Cause_Factor"]


def F(ev, key, code, desc="d"):
    p = (code.split(".") + ["", "", "", "", ""])[:5]
    return [ev, key, "1", desc] + p + ["C"]


FINDINGS = [
    FC,
    F("E1", "1", "01.05.85.30.12", "cyl"), F("E1", "1", "01.05.85.30.12", "cyl again"), F("E1", "1", "01.05.85.30.34"), F("E1", "1", "01.05.71.12"),
    F("E1", "2", "01.05.85.00.00"),                                   # the 152 of the same event: not counted
    F("E2", "1", "01.05.85.00.20"), F("E2", "1", "01.05.73"),
    F("E3", "1", "03.01.02.01.01", "personnel"), F("E3", "1", "01.05.71.00.05", "power plant general"),
    F("E4", "1", "01.05.71.60.03"),
    F("E5", "1", "01.04.61.00.00"),
    F("E6", "1", "01.05.85.30.12"),                                   # REIMS without CESSNA: not selected
    F("E7", "1", "01.05.74.10"),
    F("E9", "1", "01.05.85.30.12"),                                   # R172K
    F("E11", "1", "01.05.78.00.00", "exhaust"),
    F("E12", "1", "01.05.76", "engine controls"),
]
SEQ = [
    ["ev_id", "Aircraft_Key", "Occurrence_No", "Occurrence_Code", "Occurrence_Description"],
    ["E2", "1", "1", "401340", "malfunction"],
    ["E3", "1", "1", "540340", "malfunction"],
    ["E1", "2", "1", "402340", "malfunction of the 152"],
    ["E4", "1", "1", "402341", "loss of power"],
    ["E7", "1", "1", "300180", "hard landing"],
]
NAMES = [f"c{k}" for k in range(1, 20)]


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)


def make_export(tmp_path, drop_col=None):
    out = tmp_path / "ntsb"
    (out / "tables").mkdir(parents=True)
    tables = []
    for name, rows in (("aircraft", AIRCRAFT), ("events", EVENTS), ("Findings", FINDINGS), ("Events_Sequence", SEQ)):
        if drop_col and drop_col[0] == name:
            i = rows[0].index(drop_col[1])
            rows = [r[:i] + r[i + 1:] for r in rows]
        write_csv(out / "tables" / f"{name}.csv", rows)
        tables.append({"name": name, "file": f"tables/{name}.csv", "rows": len(rows) - 1, "columns": rows[0], "csv_sha256": "x"})
    man = {"schema": ntsb.SCHEMA, "downloaded": "2026-11-20",
           "source": {"file": "avall.zip", "bytes": 1, "sha256": "ab" * 32, "zip_member": "avall.mdb", "zip_member_date_time": [2026, 11, 1, 6, 49, 52]},
           "mdb": "avall.mdb", "tables": tables}
    (out / ntsb.MANIFEST).write_text(json.dumps(man), encoding="utf-8")
    return out


CODES = {0: ["F:01.05.85.30"], 1: ["F:01.05.71.12"], 2: ["F:01.05.85", "O:340"], 3: ["F:01.05.73"], 4: ["F:01.05.71.60"], 5: ["F:01.05.74"], 6: ["F:01.04.61"]}


def entries(codes=CODES):
    return [{"class": NAMES[k], "ntsb_codes": list(codes.get(k, []))} for k in range(19)]


def write_map(root, ents):
    (root / "grounding").mkdir(parents=True, exist_ok=True)
    lines = ["entries:"] + [f'  - {{class: "{e["class"]}", ntsb_codes: [{", ".join(chr(34) + c + chr(34) for c in e["ntsb_codes"])}]}}' for e in ents]
    (root / "grounding" / "issue_map.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---- the Cessna 172 rule ----------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("make,model,want", [
    ("CESSNA", "172", True), ("Cessna ", " 172S", True), ("CESSNA", "172SP", True), ("CESSNA", "172 SP", True), ("CESSNA", "172 - S", True), ("CESSNA", "F172N", True),
    ("CESSNA", "CE-172M", True), ("CESSNA", "C172", True), ("CESSNA AIRCRAFT COMPANY", "172N", True), ("TEXTRON AVIATION INC", "172S", True), ("TEXTRON AVIATION", "172S", True),
    ("REIMS AVIATION CESSNA", "F172N", True), ("POOL CESSNA", "172", True), ("CESSNA", "172A", True),
    ("REIMS", "F172N", False), ("PIPER", "172", False), ("CESSNA", "182", False), ("CESSNA", "152", False), ("CESSNA", "172RG", False), ("CESSNA", "172XP", False),
    ("CESSNA", "R172K", False), ("CESSNA", "FR172J", False), ("CESSNA", "P172D", False), ("CESSNA", "172S1", False), ("CESSNA", "1720", False), ("CESSNA", "", False),
])
def test_the_primary_rule(make, model, want):
    assert nc.sel_primary(make, model) is want


def test_normalisation_and_the_other_rules():
    assert nc.norm_model(" Cessna 172 - sp ") == "172SP" and nc.norm_model("CE-172M") == "CE172M"
    assert nc.VARIANTS["without_textron"][1]("TEXTRON AVIATION INC", "172S") is False and nc.VARIANTS["without_textron"][1]("CESSNA", "172S") is True
    r = nc.VARIANTS["plus_reims"][1]
    assert r("REIMS", "F172N") and r("REIMS", "F172") and r("REIMS AVIATION SA", "F172N") and not r("REIMS", "FR172J") and not r("REIMS", "172RG") and r("CESSNA", "172S")
    assert nc.VARIANTS["plus_172RG"][1]("CESSNA", "172RG") and not nc.VARIANTS["plus_172RG"][1]("CESSNA", "R172K")
    w = nc.VARIANTS["all_named_172"][1]
    assert w("CESSNA", "172RG") and w("CESSNA", "R172K") and w("CESSNA", "FR172J") and w("CESSNA", "P172D") and w("CESSNA", "172XP") and not w("CESSNA", "182") and not w("PIPER", "172")
    assert nc.sel_first_guess("Cessna ", " 172") and nc.sel_first_guess("CESSNA", "SKYHAWK 172") and not nc.sel_first_guess("TEXTRON AVIATION INC", "172S")


# ---- codes -------------------------------------------------------------------------------------------------------------------------------------------
def test_a_finding_matches_a_prefix_only_at_a_dot():
    assert nc.code_matches("01.05.85", "01.05.85") and nc.code_matches("01.05.85.30.12", "01.05.85") and nc.code_matches("01.05.85.30", "01.05.85.30")
    assert not nc.code_matches("01.05.85", "01.05.85.30") and not nc.code_matches("01.05.850", "01.05.85") and not nc.code_matches("01.05.8", "01.05.85")
    assert not nc.code_matches("01.05.85.3", "01.05.85.30")


def test_finding_code_drops_trailing_empty_parts():
    r = dict(zip(nc.NEED["Findings"], ["E", "1", "d", "01", "05", "71", "", ""]))
    assert nc.finding_code(r) == "01.05.71"
    r = dict(zip(nc.NEED["Findings"], ["E", "1", "d", "01", "05", "71", "12", "07"]))
    assert nc.finding_code(r) == "01.05.71.12.07"


@pytest.mark.parametrize("bad", ["F:1.05", "F:01.05.85.30.12.01", "F:01.5", "O:34", "O:3400", "01.05.85", "X:01", "F:", "f:01.05", "O:34a", "F:01..05"])
def test_bad_codes_stop(bad):
    e = entries()
    e[0]["ntsb_codes"] = [bad]
    with pytest.raises(ntsb.Stop, match="entry 1"):
        nc.check_codes(e)


def test_good_codes_pass():
    nc.check_codes(entries())
    e = entries()
    e[0]["ntsb_codes"] = ["F:01", "F:01.05.85.30.12", "O:341"]
    nc.check_codes(e)


# ---- counts by hand ----------------------------------------------------------------------------------------------------------------------------------
def test_counts_by_hand(tmp_path):
    out = make_export(tmp_path)
    man = ntsb.load_manifest(out)
    counts, rec = nc.build(man, out, entries())
    c = counts["classes"]
    assert [x["n_events"] for x in c] == [1, 1, 3, 1, 1, 1, 0] + [0] * 12
    assert c[0]["event_ids"] == ["E1"] and c[1]["event_ids"] == ["E1"] and c[2]["event_ids"] == ["E1", "E2", "E3"]   # E1 twice in the rows, once in the count; the 152 of E1 does not count
    assert c[3]["event_ids"] == ["E2"] and c[4]["event_ids"] == ["E4"] and c[5]["event_ids"] == ["E7"] and c[6]["event_ids"] == []
    assert all(x["n_events"] == 0 and x["event_ids"] == [] for x in c[7:])
    assert [x["target_class"] for x in c] == list(range(1, 20)) and [x["class"] for x in c] == NAMES
    assert counts["rule"]["n_aircraft_records"] == 7 and counts["rule"]["n_events"] == 7 and counts["rule"]["event_years"] == [2010, 2021]
    assert [x["n_events"] for x in rec["classes"]] == [x["n_events"] for x in c] and "event_ids" not in rec["classes"][0]


def test_an_occurrence_counts_by_its_last_three_digits_and_by_the_selected_record_only(tmp_path):
    out = make_export(tmp_path)
    man = ntsb.load_manifest(out)
    e = entries({0: ["O:340"], 1: ["O:341"], 2: ["O:180"], 3: ["O:402"]})
    counts, _ = nc.build(man, out, e)
    ev = [x["event_ids"] for x in counts["classes"][:4]]
    # O:340: E2 (401340) and E3 (540340); the 152 of E1 has 402340 but is not a selected record. O:341: E4 (402341). O:180: E7 (300180).
    # O:402 is the phase of flight of the E1/2 and E4 rows, not an occurrence number: it matches nothing.
    assert ev == [["E2", "E3"], ["E4"], ["E7"], []]


def test_a_class_without_a_code_has_the_count_zero_and_a_code_without_events_too(tmp_path):
    out = make_export(tmp_path)
    man = ntsb.load_manifest(out)
    counts, _ = nc.build(man, out, entries({0: [], 1: ["F:01.05.99"]}))
    assert counts["classes"][0]["n_events"] == 0 and counts["classes"][1]["n_events"] == 0


def test_sensitivity_to_the_rule_by_hand(tmp_path):
    out = make_export(tmp_path)
    man = ntsb.load_manifest(out)
    _, rec = nc.build(man, out, entries())
    s = rec["sensitivity_to_the_rule"]
    assert list(s) == ["primary", "without_textron", "plus_reims", "plus_172RG", "all_named_172", "first_guess"]
    assert (s["primary"]["n_aircraft_records"], s["primary"]["n_events"]) == (7, 7)
    assert s["primary"]["events_per_class"][:7] == [1, 1, 3, 1, 1, 1, 0]
    assert (s["without_textron"]["n_aircraft_records"], s["without_textron"]["events_per_class"][:7]) == (6, [1, 1, 3, 1, 0, 1, 0])
    assert (s["plus_reims"]["n_aircraft_records"], s["plus_reims"]["events_per_class"][:7]) == (8, [2, 1, 4, 1, 1, 1, 0])
    assert (s["plus_172RG"]["n_aircraft_records"], s["plus_172RG"]["events_per_class"][:7]) == (8, [1, 1, 3, 1, 1, 1, 1])
    assert (s["all_named_172"]["n_aircraft_records"], s["all_named_172"]["events_per_class"][:7]) == (12, [2, 1, 4, 1, 1, 1, 1])
    assert (s["first_guess"]["n_aircraft_records"], s["first_guess"]["events_per_class"][:7]) == (12, [2, 1, 4, 1, 0, 1, 1])
    assert all(len(v["events_per_class"]) == 19 for v in s.values())


def test_unmapped_nodes_are_the_findings_under_01_04_and_01_05_that_no_class_covers(tmp_path):
    out = make_export(tmp_path)
    man = ntsb.load_manifest(out)
    _, rec = nc.build(man, out, entries())
    n = rec["unmapped_power_plant_and_propeller_nodes"]["nodes"]
    assert list(n) == ["01.05.71.00", "01.05.76", "01.05.78.00"]
    assert n["01.05.76"] == {"n_aircraft_records": 1, "example_text": "engine controls"}
    # nothing under 03 (personnel), nothing of a record that is not selected, nothing covered by a code
    assert "03.01.02.01" not in n and "01.05.85.30" not in n and "01.04.61" not in n
    _, rec = nc.build(man, out, entries({**CODES, 7: ["F:01.05.76"]}))
    assert "01.05.76" not in rec["unmapped_power_plant_and_propeller_nodes"]["nodes"]


def test_the_database_block_and_the_label(tmp_path):
    out = make_export(tmp_path)
    man = ntsb.load_manifest(out)
    counts, rec = nc.build(man, out, entries(), page_date="2026-10-30")
    d = counts["database"]
    assert d["zip_member_date"] == "2026-11-01" and d["downloaded"] == "2026-11-20" and d["page_date"] == "2026-10-30" and d["sha256"] == "ab" * 32
    assert d["event_years_in_file"] == [2010, 2025] and rec["database"] == d
    assert "context for the flag, not evidence for it" in counts["label"] and counts["schema"] == "ntsb_counts/1" and rec["schema"] == "p9_ntsb/1"
    counts, _ = nc.build(man, out, entries())
    assert counts["database"]["page_date"] is None


def test_the_record_lists_what_differs_from_dec71(tmp_path):
    out = make_export(tmp_path)
    man = ntsb.load_manifest(out)
    dec = {NAMES[k]: list(CODES.get(k, [])) for k in range(19)}
    _, rec = nc.build(man, out, entries(), dec71=dec)
    assert rec["codes_differ_from_dec71"] == []
    e = entries()
    e[3]["ntsb_codes"] = ["F:01.05.73", "F:01.05.76"]
    _, rec = nc.build(man, out, e, dec71=dec)
    assert rec["codes_differ_from_dec71"] == ["c4"]
    _, rec = nc.build(man, out, entries())
    assert rec["codes_differ_from_dec71"] is None


def test_no_personal_column_reaches_the_outputs(tmp_path):
    out = make_export(tmp_path)
    man = ntsb.load_manifest(out)
    counts, rec = nc.build(man, out, entries())
    txt = nc.dumps(counts) + nc.dumps(rec)
    assert "SECRET" not in txt and "owner_street" not in txt


# ---- stops -------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("drop", [("aircraft", "acft_model"), ("events", "ev_year"), ("Findings", "modifier_no"), ("Events_Sequence", "Occurrence_Code")])
def test_a_missing_column_stops_with_its_name(tmp_path, drop):
    out = make_export(tmp_path, drop_col=drop)
    man = ntsb.load_manifest(out)
    with pytest.raises(ntsb.Stop, match=drop[1]):
        nc.build(man, out, entries())


def test_wrong_number_of_classes_stops(tmp_path):
    out = make_export(tmp_path)
    man = ntsb.load_manifest(out)
    with pytest.raises(ntsb.Stop, match="18 entries"):
        nc.build(man, out, entries()[:18])


# ---- run: files, determinism, nothing else written ---------------------------------------------------------------------------------------------------
def test_run_writes_two_files_with_matching_hash_and_is_deterministic(tmp_path):
    out = make_export(tmp_path)
    root = tmp_path / "repo"
    write_map(root, entries())
    lines = []
    nc.run(root, out, log=lines.append)
    c1 = (root / nc.COUNTS_FILE).read_bytes()
    r1 = (root / nc.RECORD_FILE).read_bytes()
    rec = json.loads(r1)
    assert rec["ok"] is True and rec["counts_file_sha256"] == hashlib.sha256(c1).hexdigest() and rec["counts_file"] == nc.COUNTS_FILE
    assert rec["codes_differ_from_dec71"] is None          # no codes file in this tmp repo
    nc.run(root, out, log=lines.append)
    assert (root / nc.COUNTS_FILE).read_bytes() == c1 and (root / nc.RECORD_FILE).read_bytes() == r1
    assert sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()) == sorted([nc.COUNTS_FILE, nc.RECORD_FILE, "grounding/issue_map.yaml"])
    text = "\n".join(lines)
    assert "database:" in text and "rule cessna172_fixed_gear_family/1: 7 aircraft records in 7 events" in text and "sensitivity to the rule" in text and "not committed here" in text


def test_run_says_when_a_code_differs_from_dec71(tmp_path):
    out = make_export(tmp_path)
    root = tmp_path / "repo"
    write_map(root, entries())
    (root / "grounding" / "ntsb_codes_dec71.json").write_text(json.dumps({"schema": "ntsb_codes_dec71/1", "decision": "DEC-71", "codes": {n: [] for n in NAMES}}), encoding="utf-8")
    lines = []
    nc.run(root, out, log=lines.append)
    assert any(l.startswith("NOTE: other codes than in DEC-71") and "for 7 of the 19 classes" in l for l in lines)
    assert len(json.loads((root / nc.RECORD_FILE).read_text())["codes_differ_from_dec71"]) == 7


def test_main_rejects_a_bad_page_date(capsys):
    assert nc.main(["--page-date", "01/11/2026"]) == 1
    assert "STOP: --page-date" in capsys.readouterr().err


def test_main_reports_a_missing_export_as_stop(tmp_path, capsys):
    assert nc.main(["--out", str(tmp_path / "nothing")]) == 1
    assert capsys.readouterr().err.startswith("STOP:")


# ---- the codes file and the issue map ----------------------------------------------------------------------------------------------------------------
def load_dec71():
    return nc.load_dec71_codes(ROOT / nc.CODES_FILE)


def test_the_dec71_codes_file_names_the_19_classes_of_the_issue_map_and_its_codes_are_valid():
    codes = load_dec71()
    names = im.class_names(im.load(ROOT / nc.MAP_FILE))
    assert list(codes) == names and len(set(names)) == 19
    nc.check_codes([{"class": n, "ntsb_codes": codes[n]} for n in names])
    assert codes["pilot/in-flight noticed issue"] == [] and codes["rocker cover leak/loose/damage"] == []
    assert sum(1 for v in codes.values() if v) == 17


def test_the_real_issue_map_holds_valid_codes():
    ents = im.load(ROOT / nc.MAP_FILE)
    nc.check_codes(ents)
    assert im.validate(ents, im.channel_groups()) == []


def reset_codes(text):
    return re.sub(r"ntsb_codes:\s*\[[^\]]*\]", "ntsb_codes: []", text)


def test_apply_codes_sets_only_the_empty_lists_and_changes_nothing_else():
    text = reset_codes((ROOT / nc.MAP_FILE).read_text(encoding="utf-8"))
    codes = load_dec71()
    new = nc.apply_codes(text, codes)
    old_l, new_l = text.splitlines(), new.splitlines()
    assert len(old_l) == len(new_l)
    changed = [i for i, (a, b) in enumerate(zip(old_l, new_l)) if a != b]
    assert len(changed) == 17
    for i in changed:
        assert re.sub(r"ntsb_codes:\s*\[[^\]]*\]", "X", old_l[i]) == re.sub(r"ntsb_codes:\s*\[[^\]]*\]", "X", new_l[i])
    d = Path(ROOT / "tests" / "_p9c2_tmp_map.yaml")
    try:
        d.write_text(new, encoding="utf-8")
        ents = im.load(d)
    finally:
        d.unlink()
    assert [e["ntsb_codes"] for e in ents] == [codes[e["class"]] for e in ents]
    assert im.validate(ents, im.channel_groups()) == []
    assert nc.apply_codes(new, codes) == new                                      # a second run changes nothing


def test_apply_codes_never_overwrites_another_list_and_finds_every_class():
    text = reset_codes((ROOT / nc.MAP_FILE).read_text(encoding="utf-8"))
    codes = load_dec71()
    edited = text.replace('ntsb_codes: []', 'ntsb_codes: ["F:01.05.85"]', 1)
    with pytest.raises(ntsb.Stop, match="already has ntsb_codes"):
        nc.apply_codes(edited, codes)
    with pytest.raises(ntsb.Stop, match="not found exactly once"):
        nc.apply_codes(text.replace('class: "engine run rough"', 'class: "engine run rough x"'), codes)
    with pytest.raises(ntsb.Stop, match="not found exactly once"):
        nc.apply_codes(text + text, codes)
    with pytest.raises(ntsb.Stop, match="no 'ntsb_codes"):
        nc.apply_codes(re.sub(r'(class: "engine run rough"[^\n]*?)ntsb_codes:\s*\[\]', r"\1", text), codes)


def test_write_codes_on_a_copy_of_the_repo_files(tmp_path):
    (tmp_path / "grounding").mkdir()
    (tmp_path / nc.MAP_FILE).write_text(reset_codes((ROOT / nc.MAP_FILE).read_text(encoding="utf-8")), encoding="utf-8")
    (tmp_path / nc.CODES_FILE).write_text((ROOT / nc.CODES_FILE).read_text(encoding="utf-8"), encoding="utf-8")
    lines = []
    assert nc.write_codes(tmp_path, log=lines.append) == 17 and "17 lines set" in lines[0]
    assert nc.write_codes(tmp_path, log=lines.append) == 0 and "already as in" in lines[1]
    ents = im.load(tmp_path / nc.MAP_FILE)
    assert [e["ntsb_codes"] for e in ents] == [load_dec71()[e["class"]] for e in ents]


def test_load_dec71_codes_rejects_another_file(tmp_path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"schema": "other", "codes": {}}), encoding="utf-8")
    with pytest.raises(ntsb.Stop):
        nc.load_dec71_codes(p)
