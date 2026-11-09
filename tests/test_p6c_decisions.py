"""DEC-52 is in docs/decisions.md once, after DEC-51 (tests/test_p5_decisions.py checks the frozen bytes of DEC-01 to DEC-49)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_dec52_is_there_once_and_names_its_parts():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert len(re.findall(r"^## DEC-52$", text, flags=re.M)) == 1
    dec = text[text.index("## DEC-52"):]
    for key in ("P6_inputs.sha256", "option A", "unit 11", "default_rng(0)", "joint permutation", "table_p1b", "PB_checks.md", "No probe has been run"):
        assert key in dec, key
    assert text.index("## DEC-51") < text.index("## DEC-52")
