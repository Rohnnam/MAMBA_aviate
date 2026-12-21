"""The two end-to-end result records of the CPU service runs (P10E and P10I) are the files that docs/results.md lists.

v1.1 replaced the local cache path in both files with the relative path data/cache/ngafid; nothing else in them changed."""
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
E2E1 = ROOT / "docs" / "results" / "P10E_e2e_cpu.json"
E2E2 = ROOT / "docs" / "results" / "P10I_e2e_cpu.json"
E2E1_SHA = "b29c27e220ae9554182133b6ef379b80a07fcde13ac608ba31b10b670be2d8e9"
E2E2_SHA = "4d61578357cc7b5ffcad9f0887493638901134397f8075624f9ac290c956b01b"


def _is_real_run() -> bool:
    """True where the records are those of the real runs (the stand-in repository of a rehearsal has made-up ones)."""
    try:
        return json.loads(E2E2.read_text(encoding="utf-8"))["git"]["commit"].startswith("f0f39b3")
    except Exception:
        return False


@pytest.mark.skipif(not _is_real_run(), reason="the records of the real runs are not here")
def test_the_two_end_to_end_records_are_the_files_of_the_runs():
    assert hashlib.sha256(E2E1.read_bytes()).hexdigest() == E2E1_SHA
    assert hashlib.sha256(E2E2.read_bytes()).hexdigest() == E2E2_SHA
