"""P8.15 and G8.7 (DEC-65 b): run_clean.py stops when the thresholds file is not locked. Also the small readers of run_clean."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from audit import p8e_checks as chk
from audit import run_clean as rc

ROOT = Path(__file__).resolve().parents[1]


def test_g87_all_cases_pass_and_the_record_says_so(tmp_path):
    g = chk.gate_g87()
    assert g["id"] == "G8.7" and g["ok"] and g["n_cases"] == 7
    assert all(r["ok"] for r in g["cases"])
    out = tmp_path / "P8E_checks.json"
    assert chk.main(["--out", str(out)]) == 0
    rec = json.loads(out.read_text())
    assert rec["schema"] == "p8e_checks/1" and rec["ok"] is True and rec["g87"]["ok"] is True


def test_the_guard_stops_with_exit_2_when_the_file_is_changed_after_the_lock(tmp_path):
    chk._make(tmp_path, lock_lines=[(chk._sha(chk.CONTENT), rc.THRESHOLDS)])
    assert rc.require_locked_thresholds(tmp_path)["locked_in"] == "locks/P8a.sha256"
    (tmp_path / rc.THRESHOLDS).write_bytes(chk.CONTENT + b"TAU_STAR: 0.5\n")
    with pytest.raises(rc.Stop) as e:
        rc.require_locked_thresholds(tmp_path)
    assert e.value.code == 2 and "another hash" in str(e.value)
    assert rc.main(["--root", str(tmp_path)]) == 2


def test_any_lock_file_will_do_and_the_matching_line_is_the_one_that_counts(tmp_path):
    h = chk._sha(chk.CONTENT)
    chk._make(tmp_path, lock_lines=[("0" * 64, rc.THRESHOLDS)], lock_name="P8a.sha256")
    chk._make(tmp_path, lock_lines=[(h, rc.THRESHOLDS)], lock_name="P9.sha256")
    assert rc.require_locked_thresholds(tmp_path)["locked_in"] == "locks/P9.sha256"


def test_the_guard_runs_before_numpy_or_torch_is_imported(tmp_path):
    code = ("import sys; sys.path.insert(0, sys.argv[2]); from audit import run_clean as rc; code = rc.main(['--root', sys.argv[1]]);"
            "assert code == 2, code; bad = [m for m in ('torch', 'numpy', 'scipy', 'yaml') if m in sys.modules]; assert not bad, bad; print('guard first')")
    p = subprocess.run([sys.executable, "-c", code, str(tmp_path), str(ROOT)], cwd=tmp_path, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "STOP:" in p.stdout and "guard first" in p.stdout


def test_a_locked_output_is_not_written_again(tmp_path):
    chk._make(tmp_path, lock_lines=[(chk._sha(chk.CONTENT), rc.THRESHOLDS), ("1" * 64, rc.OUT_JSON)])
    with pytest.raises(rc.Stop, match="R7"):
        rc.require_outputs_unlocked(tmp_path)
    assert rc.main(["--root", str(tmp_path), "--check-lock"]) == 0   # the guard alone does not look at the outputs
    assert rc.main(["--root", str(tmp_path), "--estimate"]) == 0
    assert rc.main(["--root", str(tmp_path)]) == 2


def test_read_hash_list_takes_only_hash_lines(tmp_path):
    f = tmp_path / "l.sha256"
    f.write_text("# header\n" + "A" * 64 + "  runs/x/best.pt\n" + "b" * 64 + " *runs/y.npz\nnot a line\n" + "c" * 63 + "  short\n")
    assert rc.read_hash_list(f) == {"runs/x/best.pt": "a" * 64, "runs/y.npz": "b" * 64}


def test_b1_check_reports_what_it_found(tmp_path):
    assert rc.b1_check(tmp_path, ["0.8120"]) is None
    (tmp_path / "docs" / "results").mkdir(parents=True)
    (tmp_path / "docs" / "results" / "B1.md").write_text("| A0 | DEV | 0.8120 ± 0.0075 |\n| A0 | RANDOM | 0.8220 |\n")
    r = rc.b1_check(tmp_path, ["0.8120", "0.8220", "0.8067"])
    assert r == {"found": ["0.8120", "0.8220"], "missing": ["0.8067"]}


def test_the_estimate_is_computed_from_the_suite_record(tmp_path):
    assert "missing" in rc.estimate_text(tmp_path)
    (tmp_path / "docs" / "results").mkdir(parents=True)
    rec = {"detail": {"F5a": {"m": {"seconds": 3600.0, "n": 1200}}, "F6": {"m": {"seconds": 1800.0, "n": 600}}, "F8": {}}}
    (tmp_path / "docs" / "results" / "P8C_suite.json").write_text(json.dumps(rec))
    t = rc.estimate_text(tmp_path)
    assert "3.00 s per flight" in t and "1800 flights" in t and "about 7.6 hours" in t and "estimate" in t
    (tmp_path / "docs" / "results" / "P8C_suite.json").write_text(json.dumps({"detail": {"F5a": {}}}))
    assert "no timed" in rc.estimate_text(tmp_path)
