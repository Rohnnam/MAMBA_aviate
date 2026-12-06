"""P10.F (DEC-80): the record of the end-to-end run. The numbers of the record are the numbers of the files; the checks of the script are those of the run; the two changes of the script work.

Some tests compare with the real result file of the user's run (sha256, the real weights manifest). They are skipped when P10F_REHEARSAL=1, which only the stand-in repository of the author sets.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import e2e  # noqa: E402
from test_p10e_e2e import live, run, world  # noqa: E402,F401  (fixtures and the helper of the P10E tests)

REHEARSAL = os.environ.get("P10F_REHEARSAL") == "1"
REAL_ONLY = pytest.mark.skipif(REHEARSAL, reason="compares with the real files of the user's run (not the stand-in)")

CPU_JSON = ROOT / "docs" / "results" / "P10E_e2e_cpu.json"
G105_JSON = ROOT / "docs" / "results" / "P10E_g105.json"
CPU_JSON_SHA = "ff93b7a7cf0b236dea4319694ef9f84eb0a7deb1638b3cd83ef50dbac6aea4d6"
E2E_NEW_SHA = "a7f6406142f52d2da87056583165e57bfcb025356f0f46993525fc1f24beaeec"
E2E_P10I_SHA = "d9741209a0a09c37b7a5d560750888ae5f49e78005c16523592a401d4291ded5"  # scripts/e2e.py after DEC-85 (P10.I): the web UI checks. E2E_NEW_SHA above is the file that DEC-80 names and that made no run
E2E_OLD_SHA = "c43045e590e0dcb6a5cab312544d9a1ca22045c8037c53be08bb00007eaef5f9"  # the file that made the run (commit bda101a)
CHECKS_SRC_SHA = "a2ffc235c9610df42fe6058083ba9a3b76dd25aafa011ca72e03ff3250857ac8"  # sha256 of the SOURCE TEXT of the 23 calls ck.add(...) of the file that made the run (text, not a syntax tree: ast.dump differs between Python versions)
GPU_IMAGE_BYTES = 14828451713
SERVICE_PATHS = ["serve", "docker", "grounding/report.py", "weights/MANIFEST.json", "requirements.lock"]  # lock-P10 paths and the lock of the dependencies
DASHBOARD_FILES = ["serve/dashboard.py", "serve/dashdata.py"]  # the one part of serve/ that may change after the run (DEC-80 (k)); a change there has its own DEC
DOCKER_P10I = ["docker/compose.yaml", "docker/Dockerfile.cpu", "docker/Dockerfile.gpu"]  # DEC-85: the web UI replaces the Streamlit app in the images; the exact changed lines are pinned in tests/test_p10i_docker_webui.py
WEBUI_PATHS = ["serve/webui"]  # P10.H (DEC-83): a second app that the run did not describe (it is not in any image or compose file); a new folder, not a change of a service file


def cpu():
    return json.loads(CPU_JSON.read_text(encoding="utf-8"))


def git(*a):
    r = subprocess.run(["git", "--no-pager", *a], cwd=str(ROOT), capture_output=True, text=True)
    return r.returncode, r.stdout.strip()


def have_git():
    return (ROOT / ".git").exists() and git("rev-parse", "--git-dir")[0] == 0


def records():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^## (DEC-\d+)\s*$", text)
    return {parts[i]: parts[i + 1] for i in range(1, len(parts) - 1, 2)}


def status_row(key):
    m = re.search(rf"(?m)^\| {re.escape(key)} \|.*$", (ROOT / "STATUS.md").read_text(encoding="utf-8"))
    assert m, key
    return m.group(0)


# ---------------------------------------------------------------------------------------------- the result file of the run
@REAL_ONLY
def test_the_result_file_is_the_file_of_the_run():
    assert hashlib.sha256(CPU_JSON.read_bytes()).hexdigest() == CPU_JSON_SHA


def test_the_result_file_is_a_passed_cpu_run_through_compose():
    d = cpu()
    assert d["schema"] == e2e.SCHEMA == "p10e_e2e/1" and d["variant"] == "cpu" and d["mode"] == "compose" and d["passed"] is True
    names = [c["name"] for c in d["checks"]]
    assert len(names) == 27 and len(set(names)) == 27 and all(c["ok"] is True for c in d["checks"])
    assert sum(n.startswith("G10.1 schema") for n in names) == 4  # three uploads and one stream
    assert d["git"]["tracked_files_clean"] is True and d["git"]["git_dir"] is True and re.fullmatch(r"[0-9a-f]{40}", d["git"]["commit"])
    assert d["health"]["device"] == "cpu" and d["health"]["backend"] == "ref"
    assert len(d["flights"]) == 3 and all(f["split"] == "dev" for f in d["flights"])
    assert sorted(d["r"]) == sorted(f["flight_id"] for f in d["flights"])
    assert d["tol_rel_equiv"] == e2e.tol_rel_equiv(ROOT) == 1.0e-3 and d["stream_vs_upload_R_rel_err"] <= d["tol_rel_equiv"]
    assert set(d["images"]) == {"fleetstate-api:cpu", "fleetstate-dashboard:cpu"} and len(d["timings_s"]["upload_wall"]) == 3


@pytest.mark.skipif(not have_git(), reason="needs the git history")
def test_the_run_was_made_on_the_commit_of_p10e_and_the_service_files_are_unchanged_since():
    c = cpu()["git"]["commit"]
    assert git("merge-base", "--is-ancestor", c, "HEAD")[0] == 0
    assert git("log", "-1", "--format=%s", c)[1].startswith("P10.E: ")
    rc, names = git("diff", "--name-only", c, "--", *SERVICE_PATHS, *[f":(exclude){f}" for f in DASHBOARD_FILES + WEBUI_PATHS + DOCKER_P10I])
    assert rc == 0 and names == "", names  # the run describes these files; lock-P10 will lock them (the two dashboard files and the web UI are left out, DEC-80 (k), DEC-83; the three docker files of DEC-85 are left out and pinned line by line in test_p10i_docker_webui.py)


@REAL_ONLY
def test_the_weights_of_the_run_are_the_committed_weights():
    import grounding.report as rp

    assert cpu()["health"]["model_version"] == rp.load_model_version(ROOT)


# ---------------------------------------------------------------------------------------------- G10.5
def test_g105_is_recorded_skipped_with_its_reason():
    g = json.loads(G105_JSON.read_text(encoding="utf-8"))
    assert g["schema"] == e2e.COMPARE_SCHEMA == "p10e_g105/1" and g["result"] == "skipped"
    assert g["worst_rel_err"] is None and g["rel_err"] == {} and g["checks"] == []
    assert g["tol_rel_equiv"] == e2e.tol_rel_equiv(ROOT) == 1.0e-3
    for word in ("NVIDIA container toolkit", "no nvidia runtime", "RTX 4060", str(GPU_IMAGE_BYTES), "never run"):
        assert word in g["reason"], word
    assert "|" not in g["reason"] and "\n" not in g["reason"]  # it goes into a table row
    assert g["reason"] in records()["DEC-80"]


def test_the_skipped_record_is_refused_for_a_cpu_run_that_did_not_pass():
    bad = cpu()
    bad["passed"] = False
    with pytest.raises(e2e.Stop):
        e2e.compare_skipped(bad, "reason", 1.0e-3)
    with pytest.raises(e2e.Stop):
        e2e.compare_skipped(cpu(), "  ", 1.0e-3)  # a reason is needed


# ---------------------------------------------------------------------------------------------- scripts/e2e.py: what changed, what did not
def _check_calls(source, skip_function=None):
    """The source text of every call ck.add(...) in the file, in file order. Calls inside the function `skip_function` are left out (DEC-85: web_ui_checks)."""
    tree = ast.parse(source)
    skipped = set()
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and fn.name == skip_function:
            skipped.update(id(n) for n in ast.walk(fn))
    nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "add"
             and isinstance(n.func.value, ast.Name) and n.func.value.id == "ck" and id(n) not in skipped]
    nodes.sort(key=lambda n: (n.lineno, n.col_offset))
    segments = [ast.get_source_segment(source, n) for n in nodes]
    assert all(segments)
    return segments


def test_the_checks_of_the_script_are_those_of_the_run_that_made_g104():
    # DEC-85 added web_ui_checks (new calls, in their own function); the 23 calls of the run (the Streamlit ones among them) are still in the file, in the same order, word for word
    segments = _check_calls((ROOT / "scripts" / "e2e.py").read_text(encoding="utf-8"), skip_function="web_ui_checks")
    assert len(segments) == 23
    assert hashlib.sha256("\n".join(segments).encode()).hexdigest() == CHECKS_SRC_SHA


def test_the_script_is_the_file_that_dec85_names_and_dec80_named_the_one_before():
    assert hashlib.sha256((ROOT / "scripts" / "e2e.py").read_bytes()).hexdigest() == E2E_P10I_SHA
    assert E2E_P10I_SHA in records()["DEC-85"] and E2E_NEW_SHA in records()["DEC-85"]  # DEC-85 names the file it changed
    d = records()["DEC-80"]
    assert E2E_NEW_SHA in d and E2E_OLD_SHA in d


def test_only_the_build_skips_the_check_for_the_nvidia_runtime():
    tree = ast.parse((ROOT / "scripts" / "e2e.py").read_text(encoding="utf-8"))
    sites = {}
    for fn in [n for n in tree.body if isinstance(n, ast.FunctionDef)]:
        for n in ast.walk(fn):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "docker_prechecks":
                sites.setdefault(fn.name, []).append({k.arg: ast.literal_eval(k.value) for k in n.keywords})
    assert sites == {"cmd_build": [{"need_runtime": False}], "cmd_run": [{}]}


class FakeDocker:
    def __init__(self, runtimes):
        self.info = json.dumps({"DockerRootDir": "/var/lib/docker", "Runtimes": runtimes})
        self.calls = []

    def sh(self, cmd, cwd=None, env=None, timeout=None):
        line = " ".join(cmd)
        self.calls.append(line)
        if cmd[:2] == ["docker", "--version"]:
            return 0, "Docker version 29.10.0\n", ""
        if cmd[:3] == ["docker", "compose", "version"]:
            return 0, "Docker Compose version v5.8.0\n", ""
        if cmd[:2] == ["docker", "info"]:
            return 0, self.info, ""
        if " config --format json" in line:
            return 0, json.dumps({"services": {"api": {"image": "fleetstate-api:gpu"}}}), ""
        if cmd[:3] == ["docker", "image", "inspect"]:
            return 0, f"{GPU_IMAGE_BYTES}\n", ""
        return 0, "", ""

    def run_to_file(self, cmd, cwd, env, log_path, timeout):
        self.calls.append(" ".join(cmd))
        Path(log_path).write_text("$ " + " ".join(cmd) + "\nbuild line\n", encoding="utf-8")
        return 0


def test_the_gpu_image_can_be_built_where_docker_has_no_nvidia_runtime(tmp_path, monkeypatch, capsys):
    fd = FakeDocker({"runc": {}})
    monkeypatch.setattr(e2e, "sh", fd.sh)
    monkeypatch.setattr(e2e, "run_to_file", fd.run_to_file)
    monkeypatch.setattr(e2e.shutil, "disk_usage", lambda p: types.SimpleNamespace(free=100e9))
    rc = e2e.main(["build", "--variant", "gpu", "--root", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 0, out
    assert any(c.endswith(" build") and "docker/compose.gpu.yaml" in c for c in fd.calls)
    assert "needs no NVIDIA runtime" in out and "14.83 GB" in out
    # a run of the same variant still stops, with the way to record G10.5
    with pytest.raises(e2e.Stop, match="no `nvidia` runtime"):
        e2e.docker_prechecks("gpu", tmp_path, run=fd.sh, disk_usage=lambda p: types.SimpleNamespace(free=100e9))
    assert e2e.docker_prechecks("gpu", tmp_path, run=fd.sh, disk_usage=lambda p: types.SimpleNamespace(free=100e9), need_runtime=False)["runtimes"] == ["runc"]


def test_the_build_still_keeps_the_disk_guard_for_the_gpu_image(tmp_path):
    fd = FakeDocker({"runc": {}})
    with pytest.raises(e2e.Stop, match="the gpu variant needs 20 GB"):
        e2e.docker_prechecks("gpu", tmp_path, run=fd.sh, disk_usage=lambda p: types.SimpleNamespace(free=15e9), need_runtime=False)


def test_a_line_is_printed_before_each_upload_and_before_the_stream(live, capsys):
    res = run(live, echo=True)
    assert res["checks"] and all(c["ok"] for c in res["checks"])
    out = capsys.readouterr().out
    ups = [m.group(1) for m in re.finditer(r"(?m)^  uploading (e2e-\d+) \((\d+) rows\)", out)]
    assert len(ups) == 3
    for fid in ups:
        assert out.index(f"  uploading {fid} (") < out.index(f"  PASS  upload {fid} (")  # the line comes before the answer
    assert re.search(r"(?m)^  streaming e2e-\d+ \(\d+ rows\)", out)
    assert out.index("  streaming e2e-") < out.index("  PASS  stream: ready message")
    assert "takes minutes" in out


def test_nothing_is_printed_when_echo_is_off(live, capsys):
    run(live)
    assert capsys.readouterr().out == ""


# ---------------------------------------------------------------------------------------------- STATUS.md
def test_status_rows_say_what_the_files_say():
    d = cpu()
    c7 = d["git"]["commit"][:7]
    assert re.fullmatch(r"\| P10\.10 \| DONE \| P10\.E, P10\.F \|.*\|", status_row("P10.10")) and re.fullmatch(r"\| P10\.11 \| DONE \| P10\.E, P10\.F \|.*\|", status_row("P10.11"))
    assert str(GPU_IMAGE_BYTES) in status_row("P10.10") and "never been run" in status_row("P10.10")
    g1, g4, g5, r1 = status_row("G10.1"), status_row("G10.4"), status_row("G10.5"), status_row("R10.1")
    assert g1.startswith("| G10.1 | GATE | PASS | 0 |") and "4 reports" in g1
    assert g4.startswith("| G10.4 | GATE | PASS | 0 |") and c7 in g4 and "27 of 27" in g4 and "CPU variant only" in g4
    assert g5.startswith("| G10.5 | GATE | skipped | 0 |") and "toolkit" in g5 and str(GPU_IMAGE_BYTES) in g5
    t = d["timings_s"]
    assert r1.startswith("| R10.1 | RECORD | CPU: upload " + ", ".join(f"{v:.0f}" for v in t["upload_wall"]) + " s per flight (" + ", ".join(str(f["rows"]) for f in d["flights"]) + " rows)")
    assert f"stream {t['stream_wall']:.0f} s" in r1 and f"compose up {t['compose_up']:.0f} s" in r1
    assert f"{d['images']['fleetstate-api:cpu'] / 1e9:.2f} GB (CPU)" in r1 and f"{GPU_IMAGE_BYTES / 1e9:.2f} GB (GPU, built, never run)" in r1 and "GPU processing time not measured" in r1


def test_no_row_of_status_is_broken_by_the_new_text():
    text = (ROOT / "STATUS.md").read_text(encoding="utf-8")
    for key in ("P10.10", "P10.11", "G10.1", "G10.4", "G10.5", "R10.1"):
        row = status_row(key)
        cells = row.strip().strip("|").split("|")
        assert len(cells) == (4 if key.startswith("P") else 5), (key, len(cells))
    assert text.count("\n| G10.5 |") == 1 and text.count("\n| R10.1 |") == 1


# ---------------------------------------------------------------------------------------------- DEC-80
def test_dec80_follows_dec79_and_names_the_files_and_the_numbers():
    heads = re.findall(r"(?m)^## (DEC-\d+)\s*$", (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8"))
    assert heads.count("DEC-80") == 1 and heads.index("DEC-80") == heads.index("DEC-79") + 1
    d, j = records()["DEC-80"], cpu()
    t = j["timings_s"]
    for k, v in j["images"].items():
        assert f"{k} {v} bytes" in d
    for word in ("27 checks, every one ok", j["health"]["model_version"], f"{j['health']['n_params']}"):
        assert word in d, word
    for v in t["upload_wall"] + t["upload_processing_header"] + [t["stream_wall"], t["compose_up"]]:
        assert f"{v:.1f}" in d, v
    for f in j["flights"]:
        assert f"master index {f['master_index']}" in d or f"{f['master_index']} ({f['rows']} rows)" in d
    for word in (j["started_at"], j["finished_at"], f"relative error {j['stream_vs_upload_R_rel_err']}", str(GPU_IMAGE_BYTES), "2.3.2.post1", "1.6.2.post1", "47 min 24 s"):
        assert word in d, word
    if not REHEARSAL:
        assert hashlib.sha256(CPU_JSON.read_bytes()).hexdigest() in d and j["git"]["commit"] in d


def test_dec80_says_what_it_does_not_claim_and_what_is_left_to_the_user():
    d = records()["DEC-80"]
    for word in ("R8", "nothing was run again", "restyled", "serve/dashboard.py and serve/dashdata.py", "never run", "does not show that the GPU image runs", "not a result about the model", "no spread", "not the file of the run",
                 "TOL_REL_EQUIV", "GHCR", "amendment (R9)", "the user decides", "no authentication and no TLS", "not hash-pinned", "p10c_diag.py",
                 "No tag is made", "only when the user says so", "not a file that a script wrote", "no HOLDOUT file is opened"):
        assert word in d, word


def test_the_files_that_dec80_says_it_changes_are_the_files_that_exist():
    for p in ("docs/results/P10E_e2e_cpu.json", "docs/results/P10E_g105.json", "scripts/e2e.py", "tests/test_p10f_record.py"):
        assert (ROOT / p).is_file(), p
    cfg = yaml.safe_load((ROOT / "configs" / "plan_constants.yaml").read_text(encoding="utf-8"))
    assert any(isinstance(sec, dict) and sec.get("TOL_REL_EQUIV") == 1.0e-3 for sec in cfg.values())
