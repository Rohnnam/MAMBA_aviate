"""P9.1, P9.2, G9.2: the issue map. These tests read the real files and must keep passing when the user fills the POH fields and sets verified (P9.3)."""
import copy

import pytest

from grounding import issue_map as im

ENTRIES = im.load()
GROUPS = im.channel_groups()
CARD = im.DATA_CARD.read_text(encoding="utf-8")


def test_the_file_has_19_entries_with_exactly_the_plan_fields():
    assert len(ENTRIES) == 19
    for e in ENTRIES:
        assert sorted(e) == sorted(["class", "ata_chapter", "poh_section", "poh_page", "expected_channels", "ntsb_codes", "verified"])


def test_the_real_file_is_valid():
    assert im.validate(ENTRIES, GROUPS) == []


def test_class_names_and_order_are_the_data_card_rows_1_to_19():
    want = im.data_card_classes(CARD)
    assert sorted(want) == list(range(1, 20))
    assert im.check_names_against_data_card(ENTRIES, CARD) == []
    assert im.class_names(ENTRIES) == [want[k] for k in range(1, 20)]


def test_data_card_parser_reads_only_the_class_table():
    # the class 0 row and the rows of other tables are not read
    txt = "### Other\n\n| 1 | wrong name | 5 |\n\n### Flight class in the 2days header\n\n| target_class | Issue name | Flights |\n|---|---|---|\n| 0 | after maintenance (no issue) | 5 |\n| 1 | a/b | 7 |\n| 2 | c d | 9 |\n\n### Next\n\n| 3 | not this | 1 |\n"
    assert im.data_card_classes(txt) == {1: "a/b", 2: "c d"}
    assert im.data_card_classes("no heading here") == {}


def test_a_misspelt_or_misplaced_class_is_found():
    e = copy.deepcopy(ENTRIES)
    e[3]["class"] = "engine failure"
    assert any("entry 4" in p for p in im.check_names_against_data_card(e, CARD))
    e = copy.deepcopy(ENTRIES)
    e[0], e[1] = e[1], e[0]
    assert len(im.check_names_against_data_card(e, CARD)) == 2


@pytest.mark.parametrize("mutate,needle", [
    (lambda e: e[0].update(verified="yes"), "verified must be true or false"),
    (lambda e: e[0].update(expected_channels=["nope"]), "is not a channel"),
    (lambda e: e[0].update(expected_channels=["OAT"]), "only monitoring and mixed"),
    (lambda e: e[0].update(expected_channels=["E1 OilT", "E1 OilT"]), "distinct"),
    (lambda e: e[0].update(poh_section="2", poh_page=""), "both filled or both empty"),
    (lambda e: e[0].update(ata_chapter=""), "ata_chapter"),
    (lambda e: e[0].update(ntsb_codes=[""]), "ntsb_codes"),
    (lambda e: e[0].update(poh_page=3), "poh_page must be a string"),
    (lambda e: e[0].pop("verified"), "the fields are"),
    (lambda e: e[0].update(extra=1), "the fields are"),
    (lambda e: e[1].update(**{"class": e[0]["class"]}), "appears twice"),
])
def test_validate_finds_each_defect(mutate, needle):
    e = copy.deepcopy(ENTRIES)
    mutate(e)
    probs = im.validate(e, GROUPS)
    assert probs and any(needle in p for p in probs), probs


def test_validate_wrong_length():
    assert "expected 19 entries" in im.validate(ENTRIES[:18], GROUPS)[0]


def test_a_filled_entry_is_still_valid():
    e = copy.deepcopy(ENTRIES)
    e[0].update(poh_section="2", poh_page="14", verified=True)
    assert im.validate(e, GROUPS) == []


def test_gate_g92():
    e = copy.deepcopy(ENTRIES)
    for x in e:
        x["verified"] = True
    assert im.gate_g92(e) == []
    e[4]["verified"] = False
    assert im.gate_g92(e) == ["entry 5: verified is not true"]
    assert any("expected 19" in p for p in im.gate_g92(e[:18]))
    e[5]["verified"] = "true"          # a string is not true
    assert len(im.gate_g92(e)) == 2


def test_class_13_names_no_system_in_the_draft_or_if_the_user_keeps_it():
    # the draft: no chapter, no expected channel. After P9.3 the user may change this, so only the shape is tested.
    e = ENTRIES[12]
    assert e["class"] == "pilot/in-flight noticed issue"
    assert e["ata_chapter"] is None or isinstance(e["ata_chapter"], str)
