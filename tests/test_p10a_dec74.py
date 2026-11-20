"""DEC-74 and STATUS.md (package P10A)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def records():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^(?=## DEC-\d+\s*$)", text)
    return {re.match(r"## (DEC-\d+)", p).group(1): p for p in parts if p.startswith("## DEC-")}


def test_dec74_is_present_once_and_after_dec73():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    heads = re.findall(r"(?m)^## (DEC-\d+)\s*$", text)
    assert heads.count("DEC-74") == 1 and heads.index("DEC-74") == heads.index("DEC-73") + 1


def test_frozen_copy_of_p9_is_still_a_prefix():
    live = (ROOT / "docs" / "decisions.md").read_bytes()
    frozen = (ROOT / "docs" / "decisions_P9_frozen.md").read_bytes()
    assert frozen and live.startswith(frozen)


def test_dec74_has_its_items_and_names_amd3():
    d = records()["DEC-74"]
    for item in "abcdefghijk":
        assert f"\n({item}) " in d, item
    assert "AMD-3" in d and "seed 0" in d


def test_the_count_in_dec74_is_the_count_of_the_file():
    d = records()["DEC-74"]
    said = int(re.search(r"The count is (\d+)\.", d).group(1))
    f = json.loads((ROOT / "docs" / "results" / "P10_epochs.json").read_text(encoding="utf-8"))
    assert f["epochs"] == said


def test_status_no_longer_says_six_runs_or_not_started():
    s = (ROOT / "STATUS.md").read_text(encoding="utf-8")
    assert "(6 runs)" not in s
    assert "Phase start date: not started" not in s
    assert "| P10.2 | DONE |" in s
