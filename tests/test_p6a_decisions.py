"""DEC-50 is in docs/decisions.md once, after the frozen DEC-01 to DEC-49 (tests/test_p5_decisions.py checks the frozen bytes)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_dec50_is_there_once_and_names_its_amendments():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert len(re.findall(r"^## DEC-50$", text, flags=re.M)) == 1
    dec = text[text.index("## DEC-50"):]
    for key in ("AMD-7", "AMD-8", "at most 4 of the 20", "mean of the R2 of the 3 components", "205,441"):
        assert key in dec, key
    assert text.index("## DEC-49") < text.index("## DEC-50")
