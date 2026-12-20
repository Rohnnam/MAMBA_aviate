"""P11.1 (DEC-88 (o)): scripts/p11_record.py on a copy of STATUS.md in a temporary folder."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import p11_record as pr  # noqa: E402


def fake_result(mode="holdout"):
    blk = lambda a, b, c, d, e: {"auroc": a, "balanced_accuracy": b, "f1": c, "macro_f1": d, "issue_accuracy": e}  # noqa: E731
    return {"schema": "p11_holdout/1", "mode": mode, "decision": "DEC-88", "data": {"n_flights": 2290},
            "e1": {"Fstar": {"fp32": blk(0.8123, 0.7511, 0.7022, 0.2101, 0.4001)}, "A0": {"fp32": blk(0.7999, 0.7311, 0.6922, 0.1801, 0.3901)}},
            "conformal": {"lac_binary": {"coverage": 0.8812, "mean_size": 1.2345}, "aps_issue": {"coverage": 0.8707, "mean_size": 9.5, "n_classes": 19}},
            "audit": {"binary_task": {"class_audit": "PASS"}, "status_counts": {"all": {"VALIDATED": 100, "CONTEXT-DRIVEN": 2000, "INCONCLUSIVE": 190, "n": 2290}}}}


STATUS = """# STATUS
Current phase: P11
Phase start date: none yet (it starts when the user says go)
Time box (days): 5    Days used: 0

## Tasks
| Task | Status (TODO / IN_PROGRESS / DONE / BLOCKED) | Commit | Note |
|---|---|---|---|
| P11.1 | TODO | | CAUTION: do this task one time only. |
| P11.2 | TODO | | docs/results.md with all tables. |

## Checks
| Check | Type | Result (PASS / FAIL / value) | Fix attempts | Run IDs |
|---|---|---|---|---|
| G11.1 | GATE | not run | 0 | |
| R11.1 | RECORD | not run | 0 | |

## P10 task and check rows (as at the lock of P10)
| P10.1 | DONE | P10.A, P10.A2 | Final F* and A0 on all DEV. |
| R10.1 | RECORD | CPU: upload 180 s | 0 | docs/results/P10E_e2e_cpu.json |
"""


@pytest.fixture()
def work(tmp_path, monkeypatch):
    (tmp_path / "STATUS.md").write_text(STATUS, encoding="utf-8")  # the text of STATUS.md at the lock of P10, made up here: the real file changes when this package is installed
    monkeypatch.chdir(tmp_path)
    return tmp_path


def put_result(work, mode="holdout"):
    (work / "docs/results").mkdir(parents=True, exist_ok=True)
    (work / pr.RESULT).write_text(json.dumps(fake_result(mode)))


def row(work, key):
    return [ln for ln in (work / "STATUS.md").read_text().split("\n") if ln.startswith(f"| {key} |")][0]


def test_start_sets_the_date_and_the_row_and_nothing_else(work):
    before = (work / "STATUS.md").read_text()
    assert pr.cmd_start("2026-12-07") == 0
    after = (work / "STATUS.md").read_text()
    assert "Phase start date: 2026-12-07" in after and "| P11.1 | IN_PROGRESS |" in row(work, "P11.1") and pr.START_NOTE in row(work, "P11.1")
    changed = [(a, b) for a, b in zip(before.split("\n"), after.split("\n")) if a != b]
    assert len(changed) == 2 and len(before.split("\n")) == len(after.split("\n"))
    assert pr.cmd_start("2026-12-09") == 0 and (work / "STATUS.md").read_text() == after  # a rerun changes nothing, not even the date


def test_start_stops_on_another_phase_or_a_done_row(work):
    p = work / "STATUS.md"
    p.write_text(p.read_text().replace("Current phase: P11", "Current phase: P10", 1))
    with pytest.raises(pr.Stop):
        pr.cmd_start("2026-12-07")
    p.write_text(p.read_text().replace("Current phase: P10", "Current phase: P11", 1).replace("| P11.1 | TODO |", "| P11.1 | DONE |"))
    with pytest.raises(pr.Stop, match="DONE"):
        pr.cmd_start("2026-12-07")


def test_done_needs_a_real_result_and_a_started_task(work):
    with pytest.raises(pr.Stop, match="missing"):
        pr.cmd_done()
    put_result(work, "dry_run")
    with pytest.raises(pr.Stop, match="not the record of a real HOLDOUT run"):
        pr.cmd_done()
    put_result(work)
    with pytest.raises(pr.Stop, match="expected IN_PROGRESS"):
        pr.cmd_done()


def test_done_writes_the_two_rows_from_the_record(work):
    pr.cmd_start("2026-12-07")
    put_result(work)
    before = (work / "STATUS.md").read_text()
    assert pr.cmd_done() == 0
    r1, r2 = row(work, "P11.1"), row(work, "R11.1")
    assert "| DONE | P11.A |" in r1 and pr.DONE_NOTE in r1
    for s in ("2290 flights", "one seed, no spread", "F*: AUROC 0.8123", "A0: AUROC 0.7999", "coverage 0.8812", "coverage 0.8707", "100/2000/190 of 2290", "class audit PASS"):
        assert s in r2, s
    assert r2.endswith("| 0 | docs/results/P11_holdout.json (sha256 " + pr.hashlib.sha256((work / pr.RESULT).read_bytes()).hexdigest()[:16] + ") |")
    after = (work / "STATUS.md").read_text()
    assert len([1 for a, b in zip(before.split("\n"), after.split("\n")) if a != b]) == 2
    assert pr.cmd_done() == 0 and (work / "STATUS.md").read_text() == after


def test_main_prints_usage_on_a_bad_argument(work, capsys):
    assert pr.main(["frobnicate"]) == 1
    assert pr.main(["line"]) == 1  # no result yet: STOP, exit 1
    put_result(work)
    assert pr.main(["line"]) == 0
    assert "HOLDOUT, 2290 flights" in capsys.readouterr().out
