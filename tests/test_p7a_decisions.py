"""DEC-55 is in docs/decisions.md once, after DEC-54 (tests/test_p6_decisions.py checks the frozen bytes of DEC-01 to DEC-54)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_dec55_is_there_once_and_names_its_parts():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert len(re.findall(r"^## DEC-55$", text, flags=re.M)) == 1
    dec = text[text.index("## DEC-55"):]
    for key in ("AMD-9", "AMD-10", "Fc was not erased", "CE is undefined whenever", "delta R2", "NOT SUPPORTED", "y_std^2", "RegimeFitError", "lambda = 0 gives back the F*-N training exactly",
                "G7.1", "G7.2", "in-sample", "require_gates", "git add -f", "Drop Fc", "1e-5", "simulated", "REGIME_KMEANS", "No LEACE setting is changed without the user's approval"):
        assert key in dec, key
    assert text.index("## DEC-54") < text.index("## DEC-55")


def test_dec55_is_the_last_record_so_far():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    nums = [int(n) for n in re.findall(r"^## DEC-(\d+)$", text, flags=re.M)]
    assert nums == sorted(nums) and 55 in nums
