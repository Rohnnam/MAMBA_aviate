"""DEC-66: written before the clean audit runs; corrects the weight list of DEC-65 (j) and says what --check-inputs does.
v1.1: the checks of the decision log, the status file and the lock files that were in this file were removed with those files (they are at tag v1.0.1)."""
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_the_job_reads_the_fstar_hashes_from_the_weights_list_only():
    src = (ROOT / "audit" / "run_clean.py").read_text(encoding="utf-8")
    assert "P8a_run_binaries" not in src.replace("DEC-65 (j) named the list of the 11 P8 runs by mistake", "")
    assert 'lists["weights"]' in src and "WEIGHTS_LIST" in src
