"""P10.I (DEC-85): the images run the web UI (serve/webui) as their dashboard, in place of the Streamlit app.

Docker cannot build an image here, so these tests read the files: the three docker files changed by exactly the lines of DEC-85 and no others (since the commit of the run), the compose service and
the Dockerfiles say what the web UI needs, every file that the web UI reads at run time is in the build context, and the e2e script's checks of the web UI exist and look at the right things.
The checks themselves run against a real web UI and the toy service in tests/test_p10e_e2e.py.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import e2e  # noqa: E402
from serve import dashdata as dd  # noqa: E402
from test_p10e_docker import CPU, GPU, COMPOSE, COMPOSE_GPU, compose, ignored, instr, pip_specs, spec_name  # noqa: E402

DOCKER_FILES = ["docker/compose.yaml", "docker/Dockerfile.cpu", "docker/Dockerfile.gpu"]
EXPECTED_LINES = json.loads(r"""[
 "-# 3. A check at build time: the service and the dashboard import (the model is not loaded here; it needs the weights volume).",
 "-RUN python -c \"import serve.api, serve.dashboard; print('serve.api and serve.dashboard import')\"",
 "+# 3. A check at build time: the service, the Streamlit dashboard and the web UI import (DEC-85: compose runs the web UI as the dashboard) (the model is not loaded here; it needs the weights volume).",
 "+RUN python -c \"import serve.api, serve.dashboard, serve.webui.app; print('serve.api, serve.dashboard and serve.webui.app import')\"",
 "-EXPOSE 8000 8501",
 "+EXPOSE 8000 8502",
 "-RUN python -c \"import serve.api, serve.dashboard; print('serve.api and serve.dashboard import')\"",
 "+RUN python -c \"import serve.api, serve.dashboard, serve.webui.app; print('serve.api, serve.dashboard and serve.webui.app import')\"",
 "-EXPOSE 8000 8501",
 "+EXPOSE 8000 8502",
 "-# FleetState: the service (api) and its dashboard (PLAN P10.10, DEC-79).",
 "+# FleetState: the service (api) and its dashboard (PLAN P10.10, DEC-79). Since DEC-85 the dashboard is the web UI of DEC-83 and DEC-84 (serve/webui), not the Streamlit app.",
 "-# The ports are bound to 127.0.0.1: the service has no authentication and no TLS (DEC-77 (q)). Change the ports with FLEETSTATE_API_PORT and FLEETSTATE_DASHBOARD_PORT.",
 "+# The ports are bound to 127.0.0.1: the service has no authentication and no TLS (DEC-77 (q)). Change the ports with FLEETSTATE_API_PORT and FLEETSTATE_DASHBOARD_PORT (the web UI is on 8502, as it is when it runs outside Docker).",
 "-    command: [\"streamlit\", \"run\", \"serve/dashboard.py\", \"--server.port=8501\", \"--server.address=0.0.0.0\", \"--server.headless=true\", \"--global.developmentMode=false\", \"--browser.gatherUsageStats=false\"]",
 "+    command: [\"uvicorn\", \"serve.webui.app:app\", \"--host\", \"0.0.0.0\", \"--port\", \"8502\"]",
 "-      - \"127.0.0.1:${FLEETSTATE_DASHBOARD_PORT:-8501}:8501\"",
 "+      - \"127.0.0.1:${FLEETSTATE_DASHBOARD_PORT:-8502}:8502\"",
 "-      test: [\"CMD\", \"python\", \"-c\", \"import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=5).status == 200 else 1)\"]",
 "+      test: [\"CMD\", \"python\", \"-c\", \"import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8502/healthz', timeout=5).status == 200 else 1)\"]"
]""")  # every line that DEC-85 removed (-) or added (+) in the three files, in file order (git diff -U0)


def changed_lines(base):
    """The removed and added lines of the three docker files since `base`, as `git diff -U0` shows them (without the file headers)."""
    r = subprocess.run(["git", "--no-pager", "diff", "-U0", base, "--", *DOCKER_FILES], cwd=str(ROOT), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return [ln for ln in r.stdout.splitlines() if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]


def run_commit():
    d = json.loads((ROOT / "docs" / "results" / "P10E_e2e_cpu.json").read_text(encoding="utf-8"))
    return d["git"]["commit"]


def have_run_commit():
    if not (ROOT / ".git").exists():
        return False
    return subprocess.run(["git", "cat-file", "-e", run_commit() + "^{commit}"], cwd=str(ROOT), capture_output=True).returncode == 0


# ---------------------------------------------------------------------------------------------- what changed in docker/
@pytest.mark.skipif(not have_run_commit(), reason="needs the git history (the commit of the run of DEC-80)")
def test_the_docker_files_differ_from_the_run_by_the_lines_of_dec85_and_no_others():
    assert changed_lines(run_commit()) == EXPECTED_LINES


def test_the_expected_lines_are_twenty_and_touch_no_package_and_no_base_image():
    assert all(ln[1:].strip() for ln in EXPECTED_LINES) and len(EXPECTED_LINES) == 20
    text = "\n".join(EXPECTED_LINES)
    assert "pip install" not in text and "requirements.lock" not in text and "FROM " not in text  # R10: no package, no base image changes


@pytest.mark.skipif(not have_run_commit(), reason="needs the git history (the commit of the run of DEC-80)")
def test_the_gpu_compose_file_the_dockerignore_and_the_lock_are_unchanged_since_the_run():
    r = subprocess.run(["git", "--no-pager", "diff", "--name-only", run_commit(), "--", "docker/compose.gpu.yaml", ".dockerignore", "requirements.lock"], cwd=str(ROOT), capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "", r.stdout


# ---------------------------------------------------------------------------------------------- the compose service
def test_the_dashboard_service_runs_the_web_ui_on_8502_with_one_worker_and_reads_the_logs_only():
    c = compose()
    assert sorted(c["services"]) == ["api", "dashboard"]  # replaced, not added: the Streamlit service is gone
    d = c["services"]["dashboard"]
    assert d["command"] == ["uvicorn", "serve.webui.app:app", "--host", "0.0.0.0", "--port", "8502"] and "--workers" not in d["command"]
    assert d["ports"] == ["127.0.0.1:${FLEETSTATE_DASHBOARD_PORT:-8502}:8502"]
    assert d["healthcheck"]["test"][-1].count("http://127.0.0.1:8502/healthz") == 1
    assert d["volumes"] == ["fleetstate_logs:/state/flight_logs:ro"] and d["environment"] == {"FLEETSTATE_API": "http://api:8000"}
    assert d["depends_on"] == {"api": {"condition": "service_healthy"}} and d["cap_drop"] == ["ALL"] and d["security_opt"] == ["no-new-privileges:true"]
    assert "FLEETSTATE_ENGINEERING_URL" not in json.dumps(c)  # the Streamlit app is not run by compose, so there is nothing to link to
    assert "streamlit" not in COMPOSE.read_text(encoding="utf-8").lower().replace("not the streamlit app", "")


def test_the_module_that_uvicorn_is_told_to_start_has_an_app_and_the_build_time_check_imports_it():
    import serve.webui.app as W

    assert W.app.title == "FleetState web UI"
    for df in (CPU, GPU):
        assert any(re.search(r"python -c \"import [^;\"]*\bserve\.webui\.app;", r) for r in instr(df, "RUN")), df  # the import statement itself (not the words of its print) runs at build time: a missing file breaks the build, not the start
        assert instr(df, "EXPOSE") == ["8000 8502"]
        cmd = json.loads(instr(df, "CMD")[0])
        assert cmd[:2] == ["uvicorn", "serve.api:app"] and cmd[cmd.index("--port") + 1] == "8000"  # the image still starts the service by default


def test_no_package_was_added_streamlit_stays_installed_and_the_web_ui_needs_nothing_new():
    for df in (CPU, GPU):
        names = {spec_name(s) for s in pip_specs(df)}
        assert {"fastapi", "uvicorn", "httpx", "pydantic", "numpy", "pyyaml", "streamlit"} <= names, df  # R10: the set of DEC-79; streamlit stays (the engineering view runs from the image on request)
    import ast

    for f in ("app.py", "viewmodel.py", "copy.py", "__init__.py"):
        tree = ast.parse((ROOT / "serve" / "webui" / f).read_text(encoding="utf-8"))
        mods = {n.names[0].name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)} | {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module and not n.level}
        assert not ({"streamlit", "torch", "pandas", "flask"} & mods), (f, mods)  # no model, no Streamlit in the web UI (DEC-83 (b))


# ---------------------------------------------------------------------------------------------- the files that the web UI reads at run time are in the image
def test_every_file_the_web_ui_reads_at_run_time_is_in_the_build_context():
    needed = ["serve/webui/__init__.py", "serve/webui/app.py", "serve/webui/viewmodel.py", "serve/webui/copy.py", "serve/webui/static/index.html", "serve/webui/static/app.css", "serve/webui/static/app.js",
              dd.CLEAN, dd.R81, dd.ISSUE_MAP, dd.CHANNELS_YAML, "serve/dashdata.py", "serve/flightlog.py", "serve/state_store.py"]
    for rel in needed:
        assert (ROOT / rel).is_file(), rel
        assert not ignored(rel), f"{rel} is left out of the build context by .dockerignore"
    for df in (CPU, GPU):
        text = df.read_text(encoding="utf-8")
        assert re.search(r"(?m)^COPY .*\. /app$", text) and re.search(r"(?m)^WORKDIR /app$", text), df  # the whole repository root, so the static files and the two result files are in /app


# ---------------------------------------------------------------------------------------------- the checks of the e2e script
def test_the_script_has_six_web_ui_checks_that_only_read_and_the_default_dashboard_is_the_web_ui():
    import ast

    src = (ROOT / "scripts" / "e2e.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "web_ui_checks"]
    assert len(fn) == 1
    body = ast.get_source_segment(src, fn[0])
    assert not re.search(r"client\.(post|put|delete|patch)\(", body) and body.count("client.get(") == 5  # GET only: healthz, page, fleet, aircraft (in a loop), a missing aircraft
    for needle in ("/healthz", "/api/fleet", "/api/aircraft/", "content-security-policy", "NO-SUCH-AIRCRAFT", "maintenance_score", "VALIDATED"):
        assert needle in body, needle
    args = e2e.build_parser().parse_args(["run"])
    assert args.dashboard_kind == "webui"
    assert e2e.build_parser().parse_args(["run", "--dashboard-kind", "streamlit"]).dashboard_kind == "streamlit"


def test_the_ports_and_the_variables_are_the_ones_that_the_compose_file_reads():
    cp = e2e.Compose(ROOT, "cpu")
    env = cp.env()
    assert env["FLEETSTATE_DASHBOARD_PORT"] == str(cp.dashboard_port) and "${FLEETSTATE_DASHBOARD_PORT:-8502}" in COMPOSE.read_text(encoding="utf-8")


def test_dec85_follows_dec84_and_says_what_it_does_not_show():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    heads = re.findall(r"(?m)^## (DEC-\d+)\s*$", text)
    assert heads.count("DEC-85") == 1 and heads.index("DEC-85") == heads.index("DEC-84") + 1  # DEC-85 is not the last record after DEC-86 (P10.J)
    d = re.split(r"(?m)^## DEC-\d+\s*$", text.split("## DEC-85", 1)[1])[0]  # the text of DEC-85 only
    for word in ("G10.4", "Streamlit", "bda101a", "not run again", "The user decides", "lock-P10", "R9", "R10", "docker/compose.yaml", "scripts/e2e.py", "CHECKS_SRC_SHA", "E2E_NEW_SHA", "fleetstate-dashboard:cpu",
                 "does not show that the containers run", "FLEETSTATE_DASHBOARD_PORT", "P10I_e2e_cpu.json", "No tag"):
        assert word in d, word
