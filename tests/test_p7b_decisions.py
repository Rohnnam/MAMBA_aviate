"""DEC-56 is in docs/decisions.md once, after DEC-55."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_dec56_is_there_once_and_names_its_parts():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert len(re.findall(r"^## DEC-56$", text, flags=re.M)) == 1
    dec = text[text.index("## DEC-56"):]
    for key in ("G7.3", "No repeat rule", "FloatingPointError", "best_pt_sha256", "eval_ok=True", "P7_runs.json", "P7_representations.sha256", "No variant is selected", "git add -f",
                "audit/p7_extract.py", "lock-P7", "REGN_ds02_s0", "GRL_l3_ds02_s0", "F4_ds02_s0", "eval_metrics.json", "No P7 variant exists yet"):
        assert key in dec, key
    assert text.index("## DEC-55") < text.index("## DEC-56")
