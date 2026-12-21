"""P11.E (DEC-92): scripts/trace.py is now scripts/trace_results.py; the stale tag test is fixed."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import p11e_record as R  # noqa: E402


def test_the_script_has_its_new_name_and_the_old_name_is_gone():
    assert (ROOT / "scripts" / "trace_results.py").is_file()
    assert not (ROOT / "scripts" / "trace.py").exists()


def test_no_script_has_the_name_of_a_standard_module():
    std = set(getattr(sys, "stdlib_module_names", ())) | set(sys.builtin_module_names)
    names = {p.stem for p in (ROOT / "scripts").glob("*.py")}
    assert not (names & std), sorted(names & std)
    assert "trace" in std or not hasattr(sys, "stdlib_module_names")


def test_readme_and_make_results_name_the_new_script():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "python scripts/trace_results.py" in readme and "scripts/trace.py" not in readme
    mk = (ROOT / "scripts" / "make_results.py").read_text(encoding="utf-8")
    assert "scripts/trace_results.py" in mk and "scripts/trace.py" not in mk
    res = ROOT / "docs" / "results.md"
    if res.exists():
        assert "scripts/trace.py" not in res.read_text(encoding="utf-8")


def test_the_stale_tag_test_does_not_ask_for_a_missing_tag():
    text = (ROOT / "tests" / "test_p10h_webui_dec83.py").read_text(encoding="utf-8")
    assert "refs/tags/lock-P10" not in text
    assert "def test_no_tag_was_made_and_the_locked_paths_are_untouched" in text and "requirements.lock" in text


def test_rename_text_only_changes_whole_word_trace_py():
    assert R.rename_text("python scripts/trace.py --json x") == "python scripts/trace_results.py --json x"
    assert R.rename_text("and trace.py reads") == "and trace_results.py reads"
    assert R.rename_text("tests/test_p11b_trace.py (DEC-89)") == "tests/test_p11b_trace.py (DEC-89)"
    assert R.rename_text("docs/results/P11_trace.json") == "docs/results/P11_trace.json"


def test_diff_check_accepts_the_rename_and_sees_other_changes():
    old = "a\nrun `scripts/trace.py` here\nb 0.8123\n"
    assert R.diff_problems(old, R.rename_text(old)) == []
    assert R.diff_problems(old, R.rename_text(old).replace("0.8123", "0.8124"))
    assert R.diff_problems(old, old + "x\n")
    assert R.diff_problems(old, old.replace("a\n", "b\n", 1))


STATUS = """| P11.3 | DONE | P11.B | trace scripts/trace.py (G11.1 PASS); tests/test_p11b_trace.py (DEC-89). |
| G11.1 | GATE | PASS | 0 | docs/results/P11_trace.json (sha256 f85095e9b070e227); 21 blocks |
| G11.2 | GATE | PASS | 0 | python scripts/claims.py --check README.md; README.md sha256 b6348bc09c63ad04 |
"""


def test_status_rows_are_updated_once_and_a_rerun_changes_nothing():
    new = R.update_status(STATUS, "1111111111111111", "2222222222222222")
    assert "scripts/trace_results.py (G11.1 PASS; renamed from scripts/trace.py in P11.E, DEC-92)" in new
    assert "(sha256 1111111111111111)" in new and "README.md sha256 2222222222222222" in new
    assert "f85095e9b070e227" not in new and "b6348bc09c63ad04" not in new
    again = R.update_status(new, "1111111111111111", "2222222222222222")
    assert again == new


def test_status_update_stops_on_a_row_it_does_not_know():
    with pytest.raises(ValueError):
        R.update_status(STATUS.replace("(sha256 f85095e9b070e227)", "(sha256 x)"), "1" * 16, "2" * 16)
    with pytest.raises(ValueError):
        R.update_status(STATUS.replace("scripts/trace.py (G11.1 PASS)", "something else"), "1" * 16, "2" * 16)
    with pytest.raises(ValueError):
        R.update_status(STATUS.replace("README.md sha256 b6348bc09c63ad04", "README.md"), "1" * 16, "2" * 16)


def test_the_p11b_test_imports_the_new_module():
    t = (ROOT / "tests" / "test_p11b_trace.py").read_text(encoding="utf-8")
    assert "import trace_results as T" in t and not re.search(r"^import trace as T", t, flags=re.M)
