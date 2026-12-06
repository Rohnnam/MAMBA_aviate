"""P10.J (DEC-86): the record of the end-to-end run of the images that run the web UI (DEC-85). The numbers of the record are the numbers of the file; the run describes the files of its commit.

Some tests compare with the real result file of the user's run (its sha256, the real weights manifest). They are skipped when P10F_REHEARSAL=1 or P10J_REHEARSAL=1, which only the stand-in repository of the author sets.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REHEARSAL = os.environ.get("P10F_REHEARSAL") == "1" or os.environ.get("P10J_REHEARSAL") == "1"
REAL_ONLY = pytest.mark.skipif(REHEARSAL, reason="compares with the real files of the user's run (not the stand-in)")

NEW_JSON = ROOT / "docs" / "results" / "P10I_e2e_cpu.json"
OLD_JSON = ROOT / "docs" / "results" / "P10E_e2e_cpu.json"
NEW_JSON_SHA = "a121586bdad42f7ae3ff362877caffc10e55692afced9841bca831233ffbc19a"
E2E_P10I_SHA = "d9741209a0a09c37b7a5d560750888ae5f49e78005c16523592a401d4291ded5"  # scripts/e2e.py after DEC-85: the file that made the run
RUN_COMMIT = "f0f39b32593fe4e4a3d8a9c37870a3a78a7cecfd"  # the commit "P10.I: DEC-85 ..." of the user's repository
SERVICE_PATHS = ["serve", "docker", "grounding/report.py", "weights/MANIFEST.json", "requirements.lock", ".dockerignore", "configs"]  # the lock paths of P10 and the lock of the dependencies
WEB_UI_CHECKS = [
    "web UI: /healthz",
    "web UI: the page is served with its content security policy",
    "web UI: the fleet screen has both aircraft, each in the state of its latest report",
    "web UI: the screen of E2E-UP shows its latest flight, its state and its score",
    "web UI: the screen of E2E-STREAM shows its latest flight, its state and its score",
    "web UI: an aircraft that does not exist is a 404 with a plain message",
]
STREAMLIT_CHECKS = ["dashboard: /_stcore/health", "dashboard: the page is served"]


def new():
    return json.loads(NEW_JSON.read_text(encoding="utf-8"))


def old():
    return json.loads(OLD_JSON.read_text(encoding="utf-8"))


def git(*a):
    r = subprocess.run(["git", "--no-pager", *a], cwd=str(ROOT), capture_output=True, text=True)
    return r.returncode, r.stdout.strip()


def have_git():
    return (ROOT / ".git").exists() and git("rev-parse", "--git-dir")[0] == 0


def have_commit():
    return have_git() and git("cat-file", "-e", f"{new()['git']['commit']}^{{commit}}")[0] == 0


def records():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^## (DEC-\d+)\s*$", text)
    return {parts[i]: parts[i + 1] for i in range(1, len(parts) - 1, 2)}


def status_row(key):
    m = re.search(rf"(?m)^\| {re.escape(key)} \|.*$", (ROOT / "STATUS.md").read_text(encoding="utf-8"))
    assert m, key
    return m.group(0)


def s1(v):
    return f"{v:.1f}"


# ---------------------------------------------------------------------------------------------- the result file of the run
@REAL_ONLY
def test_the_result_file_is_the_file_of_the_run():
    assert hashlib.sha256(NEW_JSON.read_bytes()).hexdigest() == NEW_JSON_SHA
    assert new()["git"]["commit"] == RUN_COMMIT


def test_the_result_file_is_a_passed_cpu_run_through_compose_with_31_checks():
    d = new()
    assert d["schema"] == "p10e_e2e/1" and d["variant"] == "cpu" and d["mode"] == "compose" and d["passed"] is True
    names = [c["name"] for c in d["checks"]]
    assert len(names) == 31 and len(set(names)) == 31 and all(c["ok"] is True for c in d["checks"])
    assert sum(n.startswith("G10.1 schema") for n in names) == 4  # three uploads and one stream
    assert d["git"]["tracked_files_clean"] is True and d["git"]["git_dir"] is True and re.fullmatch(r"[0-9a-f]{40}", d["git"]["commit"])
    assert d["health"]["device"] == "cpu" and d["health"]["backend"] == "ref"
    assert len(d["flights"]) == 3 and all(f["split"] == "dev" for f in d["flights"])
    assert sorted(d["r"]) == sorted(f["flight_id"] for f in d["flights"])
    assert d["tol_rel_equiv"] == 1.0e-3 and d["stream_vs_upload_R_rel_err"] <= d["tol_rel_equiv"]
    assert set(d["images"]) == {"fleetstate-api:cpu", "fleetstate-dashboard:cpu"} and len(d["timings_s"]["upload_wall"]) == 3
    assert d["timings_s"]["stream_wall"] > 0 and d["timings_s"]["compose_up"] > 0


def test_the_checks_are_the_25_of_the_first_run_and_the_six_of_the_web_ui_and_no_streamlit_check():
    names = [c["name"] for c in new()["checks"]]
    first = [c["name"] for c in old()["checks"]]
    assert [n for n in names if n.startswith("web UI")] == WEB_UI_CHECKS
    assert not any(n.startswith("dashboard") for n in names) and sorted(set(first) - set(names)) == sorted(STREAMLIT_CHECKS)
    assert sorted(set(names) - set(first)) == sorted(WEB_UI_CHECKS) and len(set(names) & set(first)) == 25
    assert [n for n in names if n not in WEB_UI_CHECKS] == [n for n in first if n not in STREAMLIT_CHECKS]  # the same checks, in the same order


def test_the_run_used_the_same_flights_and_the_same_weights_as_the_first_run():
    a, b = new(), old()
    assert a["flights"] == b["flights"]
    for k in ("device", "backend", "n_params", "model_version", "weights_file"):
        assert a["health"][k] == b["health"][k], k
    assert a["r"].keys() == b["r"].keys()


def test_the_details_of_the_web_ui_checks_say_what_the_status_rows_and_dec86_quote():
    det = {c["name"]: c["detail"] for c in new()["checks"]}
    assert det["web UI: /healthz"] == 'HTTP 200, \'{"ok":true}\''
    assert "HTTP 200" in det[WEB_UI_CHECKS[1]] and "boot data True" in det[WEB_UI_CHECKS[1]] and "default-src 'self'" in det[WEB_UI_CHECKS[1]]
    assert "wrong state: []" in det[WEB_UI_CHECKS[2]] and "'E2E-STREAM', 'E2E-UP'" in det[WEB_UI_CHECKS[2]]
    up, st = det[WEB_UI_CHECKS[3]], det[WEB_UI_CHECKS[4]]
    assert "flight 'e2e-2947'" in up and "state 'no_flag'" in up and "score 0.007689630393626983" in up
    assert "flight 'e2e-2872'" in st and "state 'attention'" in st and "score 0.9909496850290079" in st
    assert det[WEB_UI_CHECKS[5]] == "HTTP 404"


# ---------------------------------------------------------------------------------------------- the commit of the run and the files it describes
@pytest.mark.skipif(not have_git(), reason="needs the git history")
def test_the_run_was_made_on_the_commit_of_p10i_with_the_script_of_dec85():
    if not have_commit():
        pytest.skip("the commit of the run is not in this repository")
    c = new()["git"]["commit"]
    assert git("merge-base", "--is-ancestor", c, "HEAD")[0] == 0
    assert git("log", "-1", "--format=%s", c)[1].startswith("P10.I: ")
    rc = subprocess.run(["git", "--no-pager", "show", f"{c}:scripts/e2e.py"], cwd=str(ROOT), capture_output=True)
    assert rc.returncode == 0 and hashlib.sha256(rc.stdout).hexdigest() == E2E_P10I_SHA
    assert hashlib.sha256((ROOT / "scripts" / "e2e.py").read_bytes()).hexdigest() == E2E_P10I_SHA  # the script is still the file of the run


@pytest.mark.skipif(not have_git(), reason="needs the git history")
def test_the_files_of_the_images_are_unchanged_since_the_commit_of_the_run():
    if not have_commit():
        pytest.skip("the commit of the run is not in this repository")
    c = new()["git"]["commit"]
    rc, names = git("diff", "--name-only", c, "--", *SERVICE_PATHS)
    assert rc == 0 and names == "", names  # the run describes these files (serve/ with the web UI and the Streamlit app, docker/, the report, the manifest, the lock, .dockerignore, configs); a change needs its own record (DEC-86 (h))


@REAL_ONLY
def test_the_weights_of_the_run_are_the_committed_weights():
    import sys

    sys.path.insert(0, str(ROOT))
    import grounding.report as rp

    assert new()["health"]["model_version"] == rp.load_model_version(ROOT)


# ---------------------------------------------------------------------------------------------- STATUS.md
def test_status_rows_carry_the_second_record_after_the_first_one():
    d = new()
    t = d["timings_s"]
    c7 = d["git"]["commit"][:7]
    sha16 = hashlib.sha256(NEW_JSON.read_bytes()).hexdigest()[:16]
    g4, r1, g1 = status_row("G10.4"), status_row("R10.1"), status_row("G10.1")
    # the text of the first record is still there, word for word (the tests of P10F read it)
    assert g4.startswith("| G10.4 | GATE | PASS | 0 |") and "27 of 27" in g4 and "CPU variant only" in g4 and "docs/results/P10E_e2e_cpu.json" in g4
    assert r1.startswith("| R10.1 | RECORD | CPU: upload ") and "GPU processing time not measured" in r1 and "(DEC-80 (c), (d))" in r1
    assert g1.startswith("| G10.1 | GATE | PASS | 0 |") and "784 made-up reports" in g1
    # the second record
    assert "docs/results/P10I_e2e_cpu.json" in g4 and sha16 in g4 and c7 in g4 and "31 of 31" in g4 and "DEC-86" in g4 and "web UI" in g4
    assert "docs/results/P10I_e2e_cpu.json" in g1 and "DEC-86" in g1
    assert "docs/results/P10I_e2e_cpu.json" in r1 and "DEC-86" in r1
    tail = r1.split("images that run the web UI")[-1]  # the text that this record adds
    assert ", ".join(f"{v:.0f}" for v in t["upload_wall"]) + " s per flight" in tail
    assert f"stream {t['stream_wall']:.0f} s" in tail and f"compose up {t['compose_up']:.0f} s" in tail
    assert f"{d['images']['fleetstate-api:cpu'] / 1e9:.2f} GB" in tail


def test_the_rows_of_the_tasks_say_that_the_images_run_the_web_ui():
    for key in ("P10.9", "P10.10", "P10.11"):
        row = status_row(key)
        assert "DEC-85" in row and "web UI" in row, key
    assert "docs/results/P10I_e2e_cpu.json" in status_row("P10.11") and "31" in status_row("P10.11")
    assert re.match(r"\| P10\.9 \| DONE \| P10\.D \|", status_row("P10.9"))
    assert re.match(r"\| P10\.10 \| DONE \| P10\.E, P10\.F \|", status_row("P10.10")) and re.match(r"\| P10\.11 \| DONE \| P10\.E, P10\.F \|", status_row("P10.11"))


def test_the_rows_that_this_record_does_not_change_are_not_changed():
    for key in ("G10.2", "G10.3", "G10.5"):
        assert "P10I_e2e_cpu" not in status_row(key) and "DEC-86" not in status_row(key), key
    assert status_row("G10.5").startswith("| G10.5 | GATE | skipped | 0 |")
    for key in ("P10.9", "P10.10", "P10.11", "G10.1", "G10.4", "R10.1"):
        assert "182.8" not in status_row(key) and "196.2" not in status_row(key), key  # the upload times of the run that did not finish are not a record


def test_no_row_of_status_is_broken_by_the_new_text():
    text = (ROOT / "STATUS.md").read_text(encoding="utf-8")
    for key in ("P10.9", "P10.10", "P10.11", "G10.1", "G10.4", "R10.1"):
        cells = status_row(key).strip().strip("|").split("|")
        assert len(cells) == (4 if key.startswith("P") else 5), (key, len(cells))
        assert text.count(f"\n| {key} |") == 1, key


# ---------------------------------------------------------------------------------------------- DEC-86
def test_dec86_follows_dec85_and_names_the_file_and_the_numbers():
    heads = re.findall(r"(?m)^## (DEC-\d+)\s*$", (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8"))
    assert heads.count("DEC-86") == 1 and heads.index("DEC-86") == heads.index("DEC-85") + 1
    d, j, o = records()["DEC-86"], new(), old()
    t, ot = j["timings_s"], o["timings_s"]
    for k, v in j["images"].items():
        assert f"{k} {v} bytes" in d
    for word in (j["health"]["model_version"], f"{j['health']['n_params']}", j["started_at"], j["finished_at"], j["git"]["commit"], E2E_P10I_SHA, hashlib.sha256(OLD_JSON.read_bytes()).hexdigest(),
                 "31 checks, every one ok", "0.007689630393626983", "0.9909496850290079"):
        assert word in d, word
    for v in t["upload_wall"] + t["upload_processing_header"] + [t["stream_wall"], t["compose_up"]] + ot["upload_wall"] + [ot["stream_wall"], ot["compose_up"]]:
        assert s1(v) in d, v
    for f in j["flights"]:
        assert f"{f['master_index']} ({f['rows']} rows)" in d
    assert hashlib.sha256(NEW_JSON.read_bytes()).hexdigest() in d
    for name in WEB_UI_CHECKS:
        assert name[len("web UI: "):] in d, name
    for name in STREAMLIT_CHECKS:
        assert name in d, name


def test_dec86_says_what_it_does_not_claim_and_what_is_left_to_the_user():
    d = records()["DEC-86"]
    for word in ("R7 and R8", "Server disconnected without sending a response", "22:40:29", "not known to Claude", "not a run repeated to get another number", "are not a record",
                 "They do not show that the page draws", "not a result about the model", "fitted on all DEV flights", "no spread", "a merge commit keeps it", "a squash or a rebase",
                 "never run", "The time box of P10", "2026-11-28", "nothing here extends the box", "lock-P10 (the lock package, locks/P10.md) is made only when the user says so",
                 "No HOLDOUT file is opened", "no dependency is added", "the user may overrule any of them", "No authentication and no TLS (DEC-77 (q))"):
        assert word in d, word


def test_the_test_of_dec85_reads_the_text_of_dec85_only_and_not_to_the_end_of_the_file():
    t = (ROOT / "tests" / "test_p10i_docker_webui.py").read_text(encoding="utf-8")
    assert 'heads[-1] == "DEC-85"' not in t and 'text.split("## DEC-85", 1)[1])[0]' in t
    assert "tests/test_p10i_docker_webui.py" in records()["DEC-86"]


def test_the_files_that_dec86_says_it_adds_exist():
    for p in ("docs/results/P10I_e2e_cpu.json", "docs/results/P10E_e2e_cpu.json", "tests/test_p10j_record.py", "scripts/e2e.py"):
        assert (ROOT / p).is_file(), p
