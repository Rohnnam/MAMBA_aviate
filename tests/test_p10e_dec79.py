"""DEC-79 and STATUS.md (package P10E): the numbers of the record are the numbers of the files, and the record says what it does not claim."""
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import e2e  # noqa: E402


def records():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^(?=## DEC-\d+\s*$)", text)
    return {re.match(r"## (DEC-\d+)", p).group(1): p for p in parts if p.startswith("## DEC-")}


def test_dec79_is_present_once_and_after_dec78():
    heads = re.findall(r"(?m)^## (DEC-\d+)\s*$", (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8"))
    assert heads.count("DEC-79") == 1 and heads.index("DEC-79") == heads.index("DEC-78") + 1


def test_dec79_has_its_items_and_names_what_it_rests_on():
    d = records()["DEC-79"]
    for item in "abcdefghijklmn":
        assert f"\n({item}) " in d, item
    for word in ("P10.10", "P10.11", "G10.1", "G10.4", "G10.5", "R10.1", "CONTEXT 11.2", "CONTEXT 11.3", "R10", "R14", "TOL_REL_EQUIV", "requirements.lock", "python:3.11-slim-bookworm",
                 "FLEETSTATE_BACKEND=ref", "FLEETSTATE_BACKEND=fused", "docker/compose.gpu.yaml", ".dockerignore", "127.0.0.1", "--cache-dir", "--skipped", "--api-url", "clean clone",
                 "docs/results/P10E_e2e_<variant>.json", "nvidia/cuda", "no image was built"):
        assert word in d or word.lower() in d.lower(), word


def test_the_numbers_in_dec79_are_the_numbers_of_the_code():
    d = records()["DEC-79"]
    assert e2e.N_UPLOAD == 3 and "3 DEV flights" in d and "first three DEV flights" in d
    assert e2e.FLIGHT_ROWS == (600, 2000) and "600 to 2000 rows" in d
    assert e2e.MIN_FREE_GB == {"cpu": 10.0, "gpu": 20.0} and "at least 10 GB free for the CPU variant and 20 GB for the GPU variant" in d
    assert e2e.PROJECT == "fleetstate-e2e" and "fleetstate-e2e" in d
    assert "uid 10001" in d and "10001" in (ROOT / "docker" / "Dockerfile.cpu").read_text(encoding="utf-8") and "10001" in (ROOT / "docker" / "Dockerfile.gpu").read_text(encoding="utf-8")
    assert "default 8000" in d and "default 8501" in d
    plan = yaml.safe_load((ROOT / "configs" / "plan_constants.yaml").read_text(encoding="utf-8"))
    tol = next(sec["TOL_REL_EQUIV"] for sec in plan.values() if isinstance(sec, dict) and "TOL_REL_EQUIV" in sec)
    assert tol == 1.0e-3 and "1.0e-3" in d and e2e.tol_rel_equiv(ROOT) == tol
    assert e2e.EXPECTED == {"cpu": {"device": "cpu", "backend": "ref"}, "gpu": {"device": "cuda", "backend": "fused"}}


def test_dec79_says_what_it_does_not_claim():
    d = records()["DEC-79"]
    for word in ("no image was built", "not a FAIL of the gate and not a PASS", "never from a run in the working copy", "never \"skipped\"", "not hash-pinned", "guesses",
                 "no authentication and no TLS", "not made without the user's word", "builds no image and starts no container", "HOLDOUT is never opened"):
        assert word in d or word.lower() in d.lower(), word


def test_the_result_file_name_of_dec79_is_the_one_the_script_writes():
    p = ROOT / "scripts" / "e2e.py"
    assert 'f"P10E_e2e_{a.variant}.json"' in p.read_text(encoding="utf-8") and 'docs" / "results"' in p.read_text(encoding="utf-8")


def test_status_rows():
    s = (ROOT / "STATUS.md").read_text(encoding="utf-8")
    assert re.search(r"\| P10\.10 \| (IN_PROGRESS|DONE) \| P10\.E[^|]*\|", s) and re.search(r"\| P10\.11 \| (IN_PROGRESS|DONE) \| P10\.E[^|]*\|", s)
    assert "| P10.9 | DONE | P10.D |" in s
    for g in ("G10.1", "G10.4", "G10.5"):
        assert re.search(rf"\| {re.escape(g)} \| GATE \| (not run|PASS|FAIL|skipped)[^|]*\|", s), g
    assert re.search(r"\| R10\.1 \| RECORD \|", s)
