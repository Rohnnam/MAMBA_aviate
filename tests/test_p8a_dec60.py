"""DEC-60 is in docs/decisions.md once, after DEC-59, and says what the code does."""
import re
from pathlib import Path

from audit import p8_checks as ck
from audit import p8_constants as pc

ROOT = Path(__file__).resolve().parents[1]


def dec60():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert len(re.findall(r"^## DEC-60$", text, flags=re.M)) == 1
    assert text.index("## DEC-59") < text.index("## DEC-60")
    return text[text.index("## DEC-60"):]


def test_dec60_names_its_parts():
    d = dec60()
    for key in ("Fix attempt 1 under R11", "Written before the new G8.4 run", "0.6471", "0.1650", "10 of 20", "17 of 20",
                "0e07a5b0177853e314067a06f9575d9e845056ad028d375e7a92733d1797e18e", "5.53, 4.46, 4.17, 4.15", "no error floor",
                "30041, 31850 and 2951", "Gauss-Legendre, 64 points", "four offered options", "leggauss", "previous_attempts", "R8 disclosure",
                "not an independent test of the rule", "Extra record, not in the PLAN, not a gate", "midpoint rule and 512 steps", "For the README",
                "(g) Order", "DEC-61", "Risks disclosed before the numbers"):
        assert key in d, key


def test_dec60_matches_the_code():
    d = dec60()
    rule, nodes = pc.ig_settings()
    assert rule == "gauss_legendre" and nodes == 64 == pc.constants()["IG_STEPS_FALLBACK"]
    assert "Gauss-Legendre quadrature with IG_STEPS_FALLBACK = 64 nodes" in d
    assert ck.M_REF_STEPS == 512
    assert "This record changes no PLAN constant" in d and "IG_STEPS (32) is not used in P8 any more" in d
    assert "IG_COMPLETENESS_TOL = 0.05" in d and pc.constants()["IG_COMPLETENESS_TOL"] == 0.05
