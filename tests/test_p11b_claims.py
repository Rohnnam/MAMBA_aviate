"""P11.4 (DEC-89): claims.py on made-up records. Each claim changes with its input; the README check compares the table."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import claims as C  # noqa: E402


def _w(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj), encoding="utf-8")


def _er1(n_def, n_rows=8):
    st = "SUPPORTED" if n_def >= 3 else ("PARTIAL" if n_def >= 1 else "NOT SUPPORTED")
    return {"claim2": {"n_rows": n_rows, "n_cr_and_ce_defined": n_def, "status_table_p11a_as_written": st}}


def _r81(rec, fa, excluded=(), n=7, calibrated=True):
    return {"n_instances": n, "widened": {"recall_shortcut": rec, "false_alarm_rate_genuine": fa, "excluded": list(excluded), "calibrated": calibrated},
            "as_written": {"recall_shortcut": 0, "false_alarm_rate_genuine": 0}}


def _e2e(passed=True, variant="cpu", clean=True):
    return {"passed": passed, "variant": variant, "mode": "compose", "git": {"git_dir": True, "tracked_files_clean": clean}, "checks": [{}] * 27}


@pytest.fixture()
def repo(tmp_path):
    r = tmp_path
    _w(r / "docs/results/PB_checks.json", {"g61": {"pass": True}, "g62": {"pass": True}})
    _w(r / "docs/results/ER1.json", _er1(0))
    _w(r / "docs/results/R8_1.json", _r81(0.5, 0.0))
    _w(r / "docs/results/P10E_e2e_cpu.json", _e2e())
    return r


def st(root):
    return {c["claim"]: c["status"] for c in C.compute(root)}


def test_the_real_preview(repo):
    assert st(repo) == {1: "SUPPORTED", 2: "NOT SUPPORTED", 3: "PARTIAL", 4: "SUPPORTED"}


@pytest.mark.parametrize("n,expected", [(0, "NOT SUPPORTED"), (1, "PARTIAL"), (2, "PARTIAL"), (3, "SUPPORTED"), (8, "SUPPORTED")])
def test_claim2_thresholds(repo, n, expected):
    _w(repo / "docs/results/ER1.json", _er1(n))
    assert st(repo)[2] == expected


def test_claim2_stops_if_the_file_string_disagrees(repo):
    d = _er1(5)
    d["claim2"]["status_table_p11a_as_written"] = "PARTIAL"
    _w(repo / "docs/results/ER1.json", d)
    with pytest.raises(C.Stop):
        C.compute(repo)


@pytest.mark.parametrize("rec,fa,expected", [
    (0.75, 0.25, "SUPPORTED"), (0.8, 0.1, "SUPPORTED"), (0.74, 0.1, "PARTIAL"), (0.9, 0.26, "PARTIAL"),
    (0.5, 0.0, "PARTIAL"), (0.5, 0.5, "NOT SUPPORTED"), (None, 0.5, "NOT SUPPORTED"), (None, 0.1, "PARTIAL"),
])
def test_claim3_thresholds(repo, rec, fa, expected):
    _w(repo / "docs/results/R8_1.json", _r81(rec, fa))
    assert st(repo)[3] == expected


def test_claim3_fb81_when_fewer_than_two_instances_are_included(repo):
    _w(repo / "docs/results/R8_1.json", _r81(1.0, 0.0, excluded=list("abcdef")))
    assert st(repo)[3] == "NOT SUPPORTED"
    _w(repo / "docs/results/R8_1.json", _r81(1.0, 0.0, excluded=list("abcde")))
    assert st(repo)[3] == "SUPPORTED"
    _w(repo / "docs/results/R8_1.json", _r81(1.0, 0.0, calibrated=False))
    assert st(repo)[3] == "NOT SUPPORTED"


def test_claim1_and_claim4_flip(repo):
    _w(repo / "docs/results/PB_checks.json", {"g61": {"pass": False}, "g62": {"pass": True}})
    assert st(repo)[1] == "NOT SUPPORTED"
    for kw in ({"passed": False}, {"variant": "gpu"}, {"clean": False}):
        _w(repo / "docs/results/P10E_e2e_cpu.json", _e2e(**kw))
        assert st(repo)[4] == "NOT SUPPORTED", kw


def test_a_missing_file_or_key_is_a_stop(repo):
    (repo / "docs/results/ER1.json").unlink()
    with pytest.raises(C.Stop):
        C.compute(repo)
    _w(repo / "docs/results/ER1.json", {"claim2": {}})
    with pytest.raises(C.Stop):
        C.compute(repo)


def test_the_status_row_of_g104_must_agree_with_the_record(repo):
    (repo / "STATUS.md").write_text("| G10.4 | GATE | FAIL | 0 | x |\n")
    with pytest.raises(C.Stop):
        C.compute(repo)
    (repo / "STATUS.md").write_text("| G10.4 | GATE | PASS | 0 | x |\n")
    assert st(repo)[4] == "SUPPORTED"


README = """# FleetState
<!-- claims:begin -->
| Claim | Name | Status |
|---|---|---|
| 1 | Probe bench | SUPPORTED |
| 2 | Collateral erasure | NOT SUPPORTED |
| 3 | Real-data audit | PARTIAL |
| 4 | Service | SUPPORTED |
<!-- claims:end -->
"""


def test_readme_check(repo, tmp_path, capsys):
    rd = tmp_path / "README.md"
    rd.write_text(README)
    assert C.main(["--root", str(repo), "--check", str(rd)]) == 0
    assert "G11.2 PASS" in capsys.readouterr().out
    rd.write_text(README.replace("| PARTIAL |", "| SUPPORTED |"))
    assert C.main(["--root", str(repo), "--check", str(rd)]) == 1
    assert "claim 3" in capsys.readouterr().out
    rd.write_text(README.replace("| 4 | Service | SUPPORTED |\n", ""))
    assert C.main(["--root", str(repo), "--check", str(rd)]) == 1
    rd.write_text("no block")
    assert C.main(["--root", str(repo), "--check", str(rd)]) == 1
    rd.write_text(README.replace("| 4 |", "| 3 |"))
    assert C.main(["--root", str(repo), "--check", str(rd)]) == 1


def test_the_table_and_the_record(repo, tmp_path):
    out = tmp_path / "c.json"
    assert C.main(["--root", str(repo), "--write", str(out)]) == 0
    d = json.loads(out.read_text())
    assert d["schema"] == "p11_claims/1" and [c["claim"] for c in d["claims"]] == [1, 2, 3, 4]
    assert C.readme_statuses("<!-- claims:begin -->\n" + C.table(d["claims"]) + "\n<!-- claims:end -->") == {1: "SUPPORTED", 2: "NOT SUPPORTED", 3: "PARTIAL", 4: "SUPPORTED"}
