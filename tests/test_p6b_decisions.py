"""DEC-51 is in docs/decisions.md once, after DEC-50 (tests/test_p5_decisions.py checks the frozen bytes of DEC-01 to DEC-49)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_dec51_is_there_once_and_names_its_parts():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert len(re.findall(r"^## DEC-51$", text, flags=re.M)) == 1
    dec = text[text.index("## DEC-51"):]
    for key in ("The nine models", "MambaBlock", "float32", "does not fall back", "INPUT_KEYS", "data.ncmapss_analysis"):
        assert key in dec, key
    assert text.index("## DEC-50") < text.index("## DEC-51")
