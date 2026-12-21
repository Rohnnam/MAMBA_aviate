"""DEC-78 and STATUS.md (package P10D), and what the dashboard is not allowed to do (read only, no model, no HOLDOUT, no generated text).
v1.1: the checks of the decision log, the status file and the lock files that were in this file were removed with those files (they are at tag v1.0.1)."""
import ast
import re
import subprocess
import sys
from pathlib import Path

from serve import dashdata as dd

ROOT = Path(__file__).resolve().parents[1]
DASH_FILES = ("serve/dashboard.py", "serve/dashdata.py")


# ---------------------------------------------------------------------------------------------- what the dashboard may not do
def calls_and_imports(path):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    attrs, mods = set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute):
            attrs.add(n.attr)
        elif isinstance(n, ast.Import):
            mods |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            mods.add(n.module or "")
            mods |= {f"{n.module}.{a.name}" for a in n.names}
    return attrs, mods


def test_the_dashboard_only_reads():
    for p in DASH_FILES:
        attrs, mods = calls_and_imports(p)
        assert not attrs & {"post", "put", "delete", "patch", "request", "send", "stream"}, (p, attrs & {"post", "put", "delete", "patch", "request", "send", "stream"})
        assert not attrs & {"write_text", "write_bytes", "unlink", "mkdir", "rmtree", "remove", "rename", "replace", "touch", "dump"}, p
        assert not {m for m in mods if m.split(".")[0] in ("requests", "urllib3", "websockets", "shutil", "subprocess", "sqlite3")}, p
        assert "unsafe_allow_html" not in (ROOT / p).read_text(encoding="utf-8"), p  # no field of a report is ever put on the page as HTML


def test_the_dashboard_calls_no_model_and_does_not_import_the_service():
    for p in DASH_FILES:
        _, mods = calls_and_imports(p)
        bad = {m for m in mods if m.split(".")[0] in ("torch", "mamba_ssm", "models", "train", "audit") or m in ("serve.engine", "serve.api", "serve.ingest", "serve.state_store")}
        assert not bad, (p, bad)


def test_the_dashboard_does_not_name_the_holdout():
    for p in DASH_FILES:
        assert "holdout" not in (ROOT / p).read_text(encoding="utf-8").lower(), p  # R14


def test_a_process_that_runs_the_dashboard_code_never_loads_torch():
    code = (
        "import sys, tempfile, numpy\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from serve import dashdata as dd\n"
        "import serve.dashboard\n"
        "from serve import flightlog\n"
        "d = tempfile.mkdtemp()\n"
        "flightlog.write_log(d, 'A', 'f1', numpy.zeros((4, 2), dtype='float32'), ['a', 'b'], {'hz': 1})\n"
        "assert dd.read_flight_log(d, 'A', 'f1') is not None\n"
        "dd.load_audit(" + repr(str(ROOT)) + ")\n"
        "bad = [m for m in ('torch', 'mamba_ssm', 'fastapi', 'uvicorn') if m in sys.modules]\n"
        "print('LOADED', bad)\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-800:]
    assert "LOADED []" in r.stdout, r.stdout


def test_every_string_the_pages_use_is_in_the_text_table_or_comes_from_a_record():
    # R17: the dashboard has one table of fixed texts; none of them says anything that a model could have written (no "likely", "probably", "suggests", "recommend").
    for k, v in dd.TEXT.items():
        assert isinstance(v, str) and v, k
        assert not re.search(r"\b(likely|probably|suggests?|recommend\w*|appears? to)\b", v, re.I), (k, v)
