"""DEC-66: written before the clean audit runs; corrects the weight list of DEC-65 (j) and says what --check-inputs does."""
import re
from pathlib import Path

from audit import run_clean as rc

ROOT = Path(__file__).resolve().parents[1]


def dec66():
    t = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert t.count("\n## DEC-66\n") + t.startswith("## DEC-66\n") == 1
    i = t.index("## DEC-66\n")
    nxt = re.search(r"^## DEC-\d+\s*$", t[i + 5:], flags=re.M)
    return t[i:] if nxt is None else t[i:i + 5 + nxt.start()]


def test_dec66_is_there_once_and_comes_right_after_dec65():
    t = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    heads = re.findall(r"^## (DEC-\d+)\s*$", t, flags=re.M)
    assert heads.count("DEC-66") == 1 and heads.index("DEC-66") == heads.index("DEC-65") + 1


def test_dec66_names_the_list_the_code_reads_and_the_command_the_code_has():
    t = dec66()
    assert rc.WEIGHTS_LIST in t and "docs/results/P5_run_binaries.sha256" in t and "docs/results/P8a_run_binaries.sha256" in t
    assert "python -m audit.run_clean --check-inputs" in t and "Written 2026-11-19, before any clean number exists (R8)" in t
    for k in ("97f70835b2edfd07", "89cf42e26b20adaa", "b3b44701422211f6", "c75825989332215a"):
        assert k in t, k
    assert "1.8" in t and "1.7" in t and "0.011441" in t


def test_the_job_reads_the_fstar_hashes_from_the_weights_list_only():
    src = (ROOT / "audit" / "run_clean.py").read_text(encoding="utf-8")
    assert "P8a_run_binaries" not in src.replace("DEC-65 (j) named the list of the 11 P8 runs by mistake", "")
    assert 'lists["weights"]' in src and "WEIGHTS_LIST" in src
