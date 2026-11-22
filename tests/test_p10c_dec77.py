"""DEC-77 and STATUS.md (package P10C)."""
import re
from pathlib import Path

import serve.engine as E
from serve import ingest

ROOT = Path(__file__).resolve().parents[1]


def records():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^(?=## DEC-\d+\s*$)", text)
    return {re.match(r"## (DEC-\d+)", p).group(1): p for p in parts if p.startswith("## DEC-")}


def test_dec77_is_present_once_and_after_dec76():
    heads = re.findall(r"(?m)^## (DEC-\d+)\s*$", (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8"))
    assert heads.count("DEC-77") == 1 and heads.index("DEC-77") == heads.index("DEC-76") + 1


def test_dec77_has_its_items_and_the_two_points_it_settles():
    d = records()["DEC-77"]
    for item in "abcdefghijklmnopqr":
        assert f"\n({item}) " in d, item
    for word in ("DEC-36 (4)", "DEC-76 (j)", "least favourable", "u_from_key", "Table P8-A", "G10.2", "G10.3", "TOL_REL_EQUIV", "R10", "422", "409", "1008", "1013", "X-Processing-Seconds",
                 "docs/results/P10C_wiring.json", "R14", "end_of_flight", "WS_SCORE_INTERVAL_S"):
        assert word in d, word


def test_the_numbers_in_dec77_are_the_numbers_of_the_code():
    d = records()["DEC-77"]
    assert f"MAX_FLIGHT_ROWS = {ingest.MAX_FLIGHT_ROWS}" in d and "64 MiB" in d and ingest.MAX_UPLOAD_BYTES == 64 * 1024 * 1024
    assert f"TOP_CHANNELS = {E.TOP_CHANNELS}" in d and E.TOP_CHANNELS == 3
    assert E.CAL_SCHEMA in d and E.CLEAN_SCHEMA in d and "p10_weights_manifest/1" in d
    assert "4 interpolation points per chunk" in d and E.IG_CHUNK == 4


def test_dec77_says_what_it_does_not_do():
    d = records()["DEC-77"]
    for word in ("dashboard", "Docker", "resume", "Authentication"):
        assert word in d, word


def test_status_rows():
    s = (ROOT / "STATUS.md").read_text(encoding="utf-8")
    for t in ("P10.4", "P10.5", "P10.6", "P10.7"):
        assert f"| {t} | DONE | P10.C |" in s, t
    assert "| P10.3 | DONE |" in s and "| P10.8 | DONE |" in s
    assert re.search(r"\| G10\.2 \| GATE \| PASS \|", s) and re.search(r"\| G10\.3 \| GATE \| PASS \|", s)
    assert re.search(r"\| G10\.1 \| GATE \| (not run|PASS|FAIL) \|", s)  # run on the reports of the whole service at the end-to-end check (PASS after P10F)
    assert re.search(r"\| P10\.9 \| (TODO|DONE) \|", s) and re.search(r"\| P10\.10 \| (TODO|IN_PROGRESS|DONE) \|", s) and re.search(r"\| P10\.11 \| (TODO|IN_PROGRESS|DONE) \|", s)  # P10.10 and P10.11 are IN_PROGRESS after P10.E
    assert re.search(r"\| G10\.4 \| GATE \| (not run|PASS|FAIL) \|", s) and re.search(r"\| G10\.5 \| GATE \| (not run|PASS|FAIL|skipped) \|", s) and re.search(r"\| R10\.1 \| RECORD \|", s)  # P10F records them
