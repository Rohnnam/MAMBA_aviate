"""P10.J (DEC-86): the record of the end-to-end run of the images that run the web UI (DEC-85). The numbers of the record are the numbers of the file; the run describes the files of its commit.

Some tests compare with the real result file of the user's run (its sha256, the real weights manifest). They are skipped when P10F_REHEARSAL=1 or P10J_REHEARSAL=1, which only the stand-in repository of the author sets.
v1.1: the checks of the decision log, the status file and the lock files that were in this file were removed with those files (they are at tag v1.0.1).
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
NEW_JSON_SHA = "4d61578357cc7b5ffcad9f0887493638901134397f8075624f9ac290c956b01b"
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


@REAL_ONLY
def test_the_weights_of_the_run_are_the_committed_weights():
    import sys

    sys.path.insert(0, str(ROOT))
    import grounding.report as rp

    assert new()["health"]["model_version"] == rp.load_model_version(ROOT)


# ---------------------------------------------------------------------------------------------- STATUS.md


# ---------------------------------------------------------------------------------------------- DEC-86


def test_the_files_that_dec86_says_it_adds_exist():
    for p in ("docs/results/P10I_e2e_cpu.json", "docs/results/P10E_e2e_cpu.json", "tests/test_p10j_record.py", "scripts/e2e.py"):
        assert (ROOT / p).is_file(), p
