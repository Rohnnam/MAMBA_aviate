"""DEC-57 is in docs/decisions.md once, after DEC-56, and says what the code does."""
import re
from pathlib import Path

from audit import er1

ROOT = Path(__file__).resolve().parents[1]


def dec57():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert len(re.findall(r"^## DEC-57$", text, flags=re.M)) == 1
    assert text.index("## DEC-56") < text.index("## DEC-57")
    return text[text.index("## DEC-57"):]


def test_dec57_names_its_parts():
    d = dec57()
    for key in ("audit.er1", "scripts/run_p7c.sh", "G6.3", "PB1.json", "1e-5", "R15", "default_rng(0)", "AMD-10", "Table P11-A", "ER1.md", "ER1.json", "ER1_plot.svg", "git add -f", "Written before the ER1 driver was run",
                "context_removal", "collateral_erasure", "delta_r2", "Skill above the permutation null", "Random-concept control", "seed spread", "changes DEC-55 (g)(6)", "three panels", "R6", "lock-P7",
                "No confidence interval", "P11.5", "F4", "does not set the status of Claim 2", "TRAIN mean"):
        assert key in d, key


def test_dec57_constants_are_those_of_the_code():
    d = dec57()
    assert f"K = {er1.K_CONTROL} draws" in d and f"default_rng({er1.CONTROL_SEED} + k)" in d and "(446, 6)" in d
    assert (er1.TOL_PB1, er1.TOL_G72, er1.TOL_META_RMSE) == (1e-5, 1e-6, 1e-3)
    assert "to 1e-5" in d and "to 1e-6" in d and "(1e-3)" in d  # the three tolerances of the code
    assert "Rows (8)" in d and len(er1.variant_rows()) == 8


def test_dec57_says_the_added_columns_are_not_in_the_plan_and_do_not_enter_table_p11a():
    d = dec57()
    assert "not in the PLAN" in d and "None of them enters Table P11-A" in d and "can drop panels B and C" in d
    assert "changes no definition" in d
