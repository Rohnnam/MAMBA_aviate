"""P11.5 and P11.6 (DEC-90 (h)): p11c_record.py on a made-up STATUS.md and a made-up README."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import claims as C  # noqa: E402
import p11c_record as R  # noqa: E402

STATUS = """Current phase: P11
| P11.4 | DONE | P11.B | claims |
| P11.5 | TODO | | literature check |
| P11.6 | TODO | | README |
| P11.7 | TODO | | tag |
| G11.1 | GATE | PASS | 0 | x |
| G11.2 | GATE | not run | 0 | |
"""
README = """# x
<!-- claims:begin -->
| Claim | Name | Status |
|---|---|---|
| 1 | Probe bench | SUPPORTED |
| 2 | Collateral erasure | NOT SUPPORTED |
| 3 | Real-data audit | PARTIAL |
| 4 | Service | SUPPORTED |
<!-- claims:end -->
"""
WANT = [{"claim": 1, "status": "SUPPORTED"}, {"claim": 2, "status": "NOT SUPPORTED"}, {"claim": 3, "status": "PARTIAL"}, {"claim": 4, "status": "SUPPORTED"}]


@pytest.fixture()
def cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "STATUS.md").write_text(STATUS)
    (tmp_path / "README.md").write_text(README)
    monkeypatch.setattr(C, "compute", lambda root: WANT)
    return tmp_path


def test_done_and_rerun_changes_nothing(cwd, capsys):
    assert R.main() == 0
    t = (cwd / "STATUS.md").read_text()
    assert "| P11.5 | DONE | P11.C | literature check docs/lit_check_P11_5.md" in t
    assert "| P11.6 | DONE | P11.C | README README.md and LICENSE" in t
    assert "| G11.2 | GATE | PASS | 0 | python scripts/claims.py --check README.md; README.md sha256 " in t
    assert "| P11.7 | TODO | | tag |" in t and "| G11.1 | GATE | PASS | 0 | x |" in t
    assert R.main() == 0
    assert (cwd / "STATUS.md").read_text() == t
    assert "recorded already" in capsys.readouterr().out


def test_stops(cwd, capsys):
    (cwd / "README.md").write_text(README.replace("| 3 | Real-data audit | PARTIAL |", "| 3 | Real-data audit | SUPPORTED |"))
    assert R.main() == 1 and "not what scripts/claims.py computes" in capsys.readouterr().out
    (cwd / "README.md").write_text(README)
    (cwd / "STATUS.md").write_text(STATUS.replace("| P11.5 | TODO |", "| P11.5 | IN_PROGRESS |"))
    assert R.main() == 1
    (cwd / "STATUS.md").write_text(STATUS.replace("| P11.6 | TODO |", "| P11.6 | TODO |\n| P11.6 | TODO |"))
    assert R.main() == 1
    (cwd / "STATUS.md").write_text(STATUS)
    (cwd / "README.md").unlink()
    assert R.main() == 1
