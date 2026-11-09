"""DEC-53 is in docs/decisions.md once, after DEC-52 (tests/test_p5_decisions.py checks the frozen bytes of DEC-01 to DEC-49)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_dec53_is_there_once_and_names_its_parts():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert len(re.findall(r"^## DEC-53$", text, flags=re.M)) == 1
    dec = text[text.index("## DEC-53"):]
    for key in ("PB2_plan.json", "null median", "strict", "R6.4b", "unit 11", "Rule C1", "0.01 RUL", "1e-3", "test_p6c_wsum.py", "No probe has been run", "PB_checks.json", "git add -f"):
        assert key in dec, key
    assert text.index("## DEC-52") < text.index("## DEC-53")
