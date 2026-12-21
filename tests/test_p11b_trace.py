"""P11.2 and P11.3 (DEC-89): make_results.py and trace_results.py on made-up results and runs. No real result file is read."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_results as M  # noqa: E402
import p11_results_spec as S  # noqa: E402
import trace_results as T  # noqa: E402

B1_MD = """# B1 first baselines

## Runs

| Run | Best epoch | Epochs | Stop | AUROC |
|---|---|---|---|---|
| runA_s0 | 3 | 8 | early stop | 0.8123 |
| runB_s0 | 5 | 10 | early stop | 0.7000 |
"""
E2_MD = """# E2

## Per seed

| Seed | F*-N RMSE | A0-N RMSE | diff | F*-N NASA | A0-N NASA |
|---|---|---|---|---|---|
| 0 | 10.655 | 11.200 | -0.545 | 284.9 | 300.1 |
"""
X1_MD = "# X1 a table of data only\n\n| a | b |\n|---|---|\n| 1 | 2 |\n"


def _w(p, text):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def _git(root, *a):
    subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True)


@pytest.fixture()
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "ORDER", ["B1", "E2", "X1"])
    monkeypatch.setattr(S, "STATIC", {"X1": {"data": ["data/x1.json"]}})
    monkeypatch.setattr(S, "RECORD_FILES", {"recA": ("docs/results/recA.json", "recA/1")})
    r = tmp_path
    _w(r / "docs/results/B1.md", B1_MD)
    _w(r / "docs/results/E2.md", E2_MD)
    _w(r / "docs/results/X1.md", X1_MD)
    _w(r / "docs/results/E2.json", json.dumps({"models": {"fstar": {"seeds": [0]}, "a0": {"seeds": [0]}}}))
    _w(r / "docs/results/recA.json", '{"schema": "recA/1"}')
    _w(r / "data/x1.json", '{"x": 1}')
    for run, be, ep, au in (("runA_s0", 3, 8, 0.81234), ("runB_s0", 5, 10, 0.70001)):
        _w(r / f"runs/{run}/metrics.json", json.dumps({"best_epoch": be, "epochs_run": ep, "val": {"auroc": au}}))
    _w(r / "runs/FstarN_ds02_s0/eval_metrics.json", json.dumps({"eval": {"rmse": 10.6546, "nasa_score": 284.93}}))
    _w(r / "runs/A0N_ds02_s0/eval_metrics.json", json.dumps({"eval": {"rmse": 11.2001, "nasa_score": 300.12}}))
    _git(r, "init", "-q")
    _git(r, "add", "-A")
    assert M.main(["--root", str(r)]) == 0
    _git(r, "add", "-A")
    return r


def test_the_clean_repo_passes_with_and_without_git(repo):
    for use_git in (True, False):
        rep = T.trace(repo, use_git=use_git)
        assert rep["pass"], rep["fails"]
        assert rep["n_ok"] == 3 * 2 + 4 and rep["n_fail"] == 0 and rep["n_unchecked"] == 0
        assert rep["n_blocks"] == 3


def test_make_results_check_and_idempotence(repo):
    assert M.main(["--root", str(repo), "--check"]) == 0
    before = (repo / "docs/results.md").read_bytes()
    assert M.main(["--root", str(repo)]) == 0
    assert (repo / "docs/results.md").read_bytes() == before


def test_the_block_holds_the_source_byte_for_byte_and_its_ids(repo):
    text = (repo / S.RESULTS_MD).read_text()
    blocks = {i["id"]: (i, b) for i, b in S.parse_blocks(text)}
    assert blocks["B1"][1] == B1_MD
    assert blocks["B1"][0]["runs"] == ["runA_s0", "runB_s0"]
    assert blocks["E2"][0]["runs"] == ["A0N_ds02_s0", "FstarN_ds02_s0"]
    assert blocks["E2"][0]["data"][0][0] == "docs/results/E2.json"
    assert blocks["X1"][0]["runs"] == [] and blocks["X1"][0]["data"][0][0] == "data/x1.json"


def test_a_source_file_changed_after_the_build_fails(repo):
    p = repo / "docs/results/B1.md"
    p.write_text(p.read_text().replace("0.8123", "0.9999"))
    rep = T.trace(repo)
    assert not rep["pass"] and any("sha256 of docs/results/B1.md" in f for f in rep["fails"])


def test_a_number_edited_in_results_md_fails(repo):
    p = repo / S.RESULTS_MD
    p.write_text(p.read_text().replace("0.8123", "0.8124"))
    rep = T.trace(repo)
    assert not rep["pass"] and any("text of the block is not the text" in f for f in rep["fails"])


def test_a_run_file_that_disagrees_with_a_printed_number_fails(repo):
    _w(repo / "runs/runA_s0/metrics.json", json.dumps({"best_epoch": 3, "epochs_run": 8, "val": {"auroc": 0.5}}))
    rep = T.trace(repo)
    assert not rep["pass"] and rep["n_fail"] == 1 and any("runA_s0 AUROC" in f for f in rep["fails"])


def test_a_missing_key_is_not_checked_and_is_listed(repo):
    _w(repo / "runs/runA_s0/metrics.json", json.dumps({"best_epoch": 3, "epochs_run": 8}))
    rep = T.trace(repo)
    assert rep["pass"] and rep["n_unchecked"] == 1 and "runA_s0" in rep["unchecked"][0]


def test_a_run_without_a_metrics_file_fails(repo):
    (repo / "runs/runB_s0/metrics.json").unlink()
    rep = T.trace(repo)
    assert not rep["pass"] and any("runB_s0" in f for f in rep["fails"])


def test_a_run_file_that_is_not_in_git_fails(repo):
    _git(repo, "rm", "-q", "--cached", "runs/runB_s0/metrics.json")
    rep = T.trace(repo)
    assert not rep["pass"] and any("not in git" in f and "runB_s0" in f for f in rep["fails"])
    assert T.trace(repo, use_git=False)["pass"]


def test_a_data_file_changed_fails(repo):
    _w(repo / "data/x1.json", '{"x": 2}')
    rep = T.trace(repo)
    assert not rep["pass"] and any("data/x1.json" in f for f in rep["fails"])


def test_a_results_file_without_a_block_fails(repo):
    _w(repo / "docs/results/Z9.md", "# Z9\n")
    rep = T.trace(repo)
    assert not rep["pass"] and any("Z9.md has no block" in f for f in rep["fails"])


def test_a_record_file_stands_for_a_run_id_and_must_hold_its_token(repo):
    ok, where = S.resolve_run(repo, "recA", S.git_tracked(repo))
    assert ok and where == "docs/results/recA.json"
    _w(repo / "docs/results/recA.json", '{"schema": "other"}')
    ok, why = S.resolve_run(repo, "recA", None)
    assert not ok and "does not contain" in why


def test_a_block_without_runs_or_data_cannot_be_made(repo, monkeypatch):
    monkeypatch.setattr(S, "STATIC", {})
    with pytest.raises(S.Stop) as e:
        M.build(repo)
    assert "block X1" in str(e.value)


def test_broken_block_structure_is_a_stop():
    with pytest.raises(S.Stop):
        S.parse_blocks("<!-- begin block | id=A | source=x | sha256=1 | runs=- | data=- -->\ntext\n")
    with pytest.raises(S.Stop):
        S.parse_blocks("<!-- begin block | id=A | source=x | sha256=1 | runs=- | data=- -->\n<!-- end block | id=B -->\n")


def test_missing_results_md_fails(repo):
    (repo / S.RESULTS_MD).unlink()
    assert not T.trace(repo)["pass"]


def test_cli_writes_the_record_and_the_exit_code(repo, capsys):
    out = repo / "rec.json"
    assert T.main(["--root", str(repo), "--json", str(out)]) == 0
    d = json.loads(out.read_text())
    assert d["pass"] is True and d["schema"] == "p11_trace/1" and d["n_blocks"] == 3
    (repo / "runs/runB_s0/metrics.json").unlink()
    assert T.main(["--root", str(repo)]) == 1
    assert "G11.1 FAIL" in capsys.readouterr().out


@pytest.mark.parametrize("printed,actual,ok", [
    ("0.8123", 0.81234, True), ("0.8123", 0.81226, True), ("0.8123", 0.8124, False), ("10.655", 10.6546, True),
    ("3", 3, True), ("-0.545", -0.5449, True), ("0.80", 0.8049, True), ("0.80", 0.8051, False), ("x", 1, False), ("1", None, False),
])
def test_num_match(printed, actual, ok):
    assert S.num_match(printed, actual) is ok


def test_the_spec_has_no_run_id_that_is_a_guess_for_a_folder_we_know_is_missing():
    # the static lists are built from names that the records of the phases use; a typo would make G11.1 fail on the laptop, so check the shapes here
    assert len(S.FOLD_RUNS) == 4 and len(S.SUITE_RUNS) == 7 and len(S.CONTROL_RUNS) == 4 and len(S.P7_RUNS) == 7 and len(S.PB_RUNS) == 9
    assert all(not n.startswith("_") for n in S.PB_RUNS + S.P7_RUNS)


def test_a_record_id_resolves_by_its_record_file_when_its_run_file_is_not_in_git(repo, monkeypatch):
    monkeypatch.setattr(S, "RECORD_FILES", {"runB_s0": ("docs/results/recA.json", None)})
    _git(repo, "rm", "-q", "--cached", "runs/runB_s0/metrics.json")
    ok, where = S.resolve_run(repo, "runB_s0", S.git_tracked(repo))
    assert ok and where == "docs/results/recA.json"
    _git(repo, "rm", "-q", "--cached", "docs/results/recA.json")
    ok, why = S.resolve_run(repo, "runB_s0", S.git_tracked(repo))
    assert not ok and "not in git" in why
