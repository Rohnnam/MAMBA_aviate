"""DEC-79 and STATUS.md (package P10E): the numbers of the record are the numbers of the files, and the record says what it does not claim.
v1.1: the checks of the decision log, the status file and the lock files that were in this file were removed with those files (they are at tag v1.0.1)."""
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import e2e  # noqa: E402


def test_the_result_file_name_of_dec79_is_the_one_the_script_writes():
    p = ROOT / "scripts" / "e2e.py"
    assert 'f"P10E_e2e_{a.variant}.json"' in p.read_text(encoding="utf-8") and 'docs" / "results"' in p.read_text(encoding="utf-8")
