"""P11.6 (DEC-90 (f)): the README against the result files and against the repository.

It shows that a headline number was not mistyped, that the claims block equals scripts/claims.py, that the files and scripts the README names exist,
and that some words are absent. It does not show that a sentence of the README is right."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import claims as C  # noqa: E402

R = "docs/results/"
# (string in the README, string in the files, files that must hold the string). A number of the README must be in the file it came from.
NUMBERS = [
    ("2,290 flights", "2290 flights", [R + "P11_holdout.md"]),
    ("11,446", "11446", ["docs/data_card_ngafid.md"]),
    ("9,156", "9156", ["docs/data_card_ngafid.md"]),
    ("208,980", "208,980", [R + "E1.md"]),
    ("135,188", "135,188", [R + "E1.md"]),
    ("65,066", "65,066", [R + "E3.md"]),
    ("0.8413", "0.8413", [R + "P11_holdout.md"]),
    ("0.7653", "0.7653", [R + "P11_holdout.md"]),
    ("0.7591", "0.7591", [R + "P11_holdout.md"]),
    ("0.3602", "0.3602", [R + "P11_holdout.md"]),
    ("0.8304", "0.8304", [R + "P11_holdout.md"]),
    ("0.7633", "0.7633", [R + "P11_holdout.md"]),
    ("0.7600", "0.7600", [R + "P11_holdout.md"]),
    ("0.4155", "0.4155", [R + "P11_holdout.md"]),
    ("0.0109", "0.0109", [R + "P11_holdout.md"]),
    ("0.0554", "-0.0554", [R + "P11_holdout.md"]),
    ("0.9314", "0.9314", [R + "P11_holdout.md"]),
    ("0.9204", "0.9204", [R + "P11_holdout.md"]),
    ("0.9411", "0.9411", [R + "P11_holdout.md"]),
    ("0.9475", "0.9475", [R + "P11_holdout.md"]),
    ("9.839", "9.839", [R + "P11_holdout.md"]),
    ("2,235 VALIDATED, 3 CONTEXT-DRIVEN, 52 INCONCLUSIVE", "2235 / 3 / 52 of 2290", [R + "P11_holdout.md"]),
    ("0.8120 ± 0.0075", "0.8120 ± 0.0075", [R + "E1.md"]),
    ("0.8389 ± 0.0210", "0.8389 ± 0.0210", [R + "E1.md"]),
    ("3 of 4 folds", "3 of 4 folds", [R + "E1.md"]),
    ("-0.0092", "-0.0092", [R + "E1.md"]),
    ("0.0145", "0.0145", [R + "E1.md"]),
    ("+0.0100", "+0.0100", [R + "B1.md"]),
    ("0.5581", "0.5581", [R + "AU1.md"]),
    ("0.0036", "0.0036", [R + "AU1.md"]),
    ("0.8276", "0.8276", [R + "AU1.md"]),
    ("0.0199", "0.0199", [R + "AU1.md"]),
    ("0.8290", "0.8290", [R + "AU1.md"]),
    ("10.626 ± 1.006", "10.626 ± 1.006", [R + "E2.md"]),
    ("11.743 ± 0.367", "11.743 ± 0.367", [R + "E2.md"]),
    ("20.458", "20.458", [R + "E2.md"]),
    ("14.291", "14.291", [R + "E2.md"]),
    ("16.107", "16.107", [R + "E2.md"]),
    ("0.8416", "0.8416", [R + "G1.md"]),
    ("0.7237", "0.7237", [R + "G1.md"]),
    ("0.682", "0.682", [R + "E3.md"]),
    ("0.386", "0.386", [R + "E3.md"]),
    ("1.546", "1.546", [R + "E3.md"]),
    ("0.779", "0.779", [R + "E3.md"]),
    ("2,048,008", "2,048,008", [R + "E3.md"]),
    ("32,768,008", "32,768,008", [R + "E3.md"]),
    ("2.47e-05", "2.47e-05", [R + "E3.md"]),
    ("-0.283", "-0.283", [R + "PB1.md"]),
    ("-0.365", "-0.365", [R + "PB1.md"]),
    ("-0.588", "-0.588", [R + "PB1.md"]),
    ("-0.197", "-0.197", [R + "PB1.md"]),
    ("0.701", "0.701", [R + "PB1.md"]),
    ("0.215", "0.215", [R + "PB1.md", R + "PB4.md"]),
    ("0.24", "0.24", [R + "PB_checks.md"]),
    ("2 of 20", "2 of 20", [R + "PB_checks.md"]),
    ("0 of 8", "0 of 8", [R + "ER1.md"]),
    ("2 of 4", "2 of 4", [R + "R8_1.md"]),
    ("0 of 3", "0 of 3", [R + "R8_1.md"]),
    ("0 of 4", "0 of 4", [R + "R8_1.md"]),
]
SUFFIXES = (".py", ".md", ".yaml", ".yml", ".json", ".lock", ".sh")


@pytest.fixture(scope="module")
def readme():
    return (ROOT / "README.md").read_text(encoding="utf-8")


def test_the_claims_block_equals_claims_py(readme):
    got = C.readme_statuses(readme)
    assert got == {c["claim"]: c["status"] for c in C.compute(str(ROOT))}


@pytest.mark.parametrize("in_readme,in_file,files", NUMBERS, ids=[n[0] for n in NUMBERS])
def test_a_headline_number_is_in_the_readme_and_in_its_file(readme, in_readme, in_file, files):
    assert in_readme in readme
    for f in files:
        p = ROOT / f
        assert p.is_file(), f
        assert in_file in p.read_text(encoding="utf-8"), (in_file, f)


def test_the_paths_named_in_the_readme_exist(readme):
    bad = []
    for tok in re.findall(r"`([^`\n]+)`", readme):
        if not re.fullmatch(r"[A-Za-z0-9_./-]+", tok):
            continue
        if "/" not in tok and not tok.endswith(SUFFIXES):
            continue
        if not (ROOT / tok.rstrip("/")).exists():
            bad.append(tok)
    assert not bad, bad


def test_the_scripts_of_the_commands_exist(readme):
    cmds = re.findall(r"^python (scripts/\S+)", readme, re.M)
    assert cmds and all((ROOT / c).is_file() for c in cmds), cmds
    assert "docker compose -f docker/compose.yaml up --build" in readme
    assert "https://github.com/Rohnnam/MAMBA_aviate.git" in readme


def test_the_licence_is_mit_and_names_the_author():
    t = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert t.startswith("MIT License") and "Copyright (c) 2026 Rohan Nambiar" in t
    assert "MIT licence" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_the_readme_keeps_the_honest_points(readme):
    low = readme.lower()
    for s in ("not a delivered contribution", "in-sample", "i did not find", "not recomputed", "no authentication", "does not say the model encodes health",
              "rule c1 is false", "one seed", "no aircraft id", "not clearly", "never run", "was approved and recorded", "claude (anthropic)",
              "not a clear win", "grids were widened after the instance statistics were known", "not proof"):
        assert s in low, s


def test_the_readme_has_no_marketing_words(readme):
    assert not re.search(r"\b(novel|state[- ]of[- ]the[- ]art|first to|groundbreaking|revolutionary|cutting[- ]edge|production[- ]ready|robust)\b", readme, re.I)


def test_the_readme_says_that_no_handbook_text_is_included(readme):
    assert "no pilot's operating handbook text is included" in readme.lower()
