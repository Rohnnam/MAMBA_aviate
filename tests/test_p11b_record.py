"""P11.2 to P11.4 (DEC-89 (k)): p11b_record.py on a made-up STATUS.md."""
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import p11b_record as R  # noqa: E402

STATUS = """Current phase: P11
| P11.1 | DONE | 018ac34 | x |
| P11.2 | TODO | | write docs/results.md |
| P11.3 | TODO | | trace |
| P11.4 | TODO | | claims |
| G11.1 | GATE | not run | 0 | |
| G11.2 | GATE | not run | 0 | |
"""


@pytest.fixture()
def cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "STATUS.md").write_text(STATUS)
    (tmp_path / "docs/results").mkdir(parents=True)
    (tmp_path / "docs/results/P11_trace.json").write_text(json.dumps({"pass": True, "n_blocks": 21}))
    (tmp_path / "docs/results/P11_claims.json").write_text("{}")
    return tmp_path


def test_done_and_rerun_changes_nothing(cwd, capsys):
    assert R.main() == 0
    t = (cwd / "STATUS.md").read_text()
    assert "| P11.2 | DONE | P11.B | write docs/results.md" in t and "| P11.4 | DONE | P11.B |" in t
    assert "| G11.1 | GATE | PASS | 0 | docs/results/P11_trace.json (sha256 " in t and "21 blocks" in t
    assert "| G11.2 | GATE | not run | 0 | |" in t and "| P11.1 | DONE | 018ac34 | x |" in t
    assert R.main() == 0
    assert (cwd / "STATUS.md").read_text() == t
    assert "recorded already" in capsys.readouterr().out


def test_stops(cwd, capsys):
    (cwd / "docs/results/P11_trace.json").write_text(json.dumps({"pass": False}))
    assert R.main() == 1
    (cwd / "docs/results/P11_trace.json").write_text(json.dumps({"pass": True, "n_blocks": 1}))
    (cwd / "STATUS.md").write_text(STATUS.replace("| P11.3 | TODO |", "| P11.3 | IN_PROGRESS |"))
    assert R.main() == 1
    (cwd / "STATUS.md").write_text(STATUS.replace("| P11.4 | TODO |", "| P11.4 | TODO |\n| P11.4 | TODO |"))
    assert R.main() == 1
    os.remove(cwd / "docs/results/P11_claims.json")
    assert R.main() == 1
