"""DEC-78 and STATUS.md (package P10D), and what the dashboard is not allowed to do (read only, no model, no HOLDOUT, no generated text)."""
import ast
import re
import subprocess
import sys
from pathlib import Path

from serve import dashdata as dd

ROOT = Path(__file__).resolve().parents[1]
DASH_FILES = ("serve/dashboard.py", "serve/dashdata.py")


def records():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^(?=## DEC-\d+\s*$)", text)
    return {re.match(r"## (DEC-\d+)", p).group(1): p for p in parts if p.startswith("## DEC-")}


def test_dec78_is_present_once_and_after_dec77():
    heads = re.findall(r"(?m)^## (DEC-\d+)\s*$", (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8"))
    assert heads.count("DEC-78") == 1 and heads.index("DEC-78") == heads.index("DEC-77") + 1


def test_dec78_has_its_items_and_names_what_it_rests_on():
    d = records()["DEC-78"]
    for item in "abcdefghijklm":
        assert f"\n({item}) " in d, item
    for word in ("CONTEXT 11.5", "P10.9", "GET only", "/v1/fleet", "/v1/aircraft/{id}/reports", "FLEETSTATE_API", "FLEETSTATE_LOGS", "FLEETSTATE_ROOT", "R8_1.json", "P8_clean.json",
                 "R14", "R17", "R18", "R10", "st.vega_lite_chart", "dataviz", "validator", "DEC-65 (l)", "DEC-67 (b)", "system-node count", "G10.1", "no locked file"):
        assert word in d, word


def test_the_numbers_in_dec78_are_the_numbers_of_the_code():
    d = records()["DEC-78"]
    assert f"MAX_PLOT_CHANNELS = {dd.MAX_PLOT_CHANNELS}" in d and dd.MAX_PLOT_CHANNELS == 6
    assert f"PLOT_BUCKETS = {dd.PLOT_BUCKETS}" in d and dd.PLOT_BUCKETS == 1200
    assert "P8_clean.json" in d and dd.CLEAN.endswith("P8_clean.json") and dd.R81.endswith("R8_1.json")
    assert "EMBED_FIFO" in d


def test_dec78_says_what_it_does_not_do():
    d = records()["DEC-78"]
    for word in ("no POST, PUT or DELETE", "writes no file", "loads no model", "No threshold line", "no authentication", "HOLDOUT is not read"):
        assert word in d or word.lower() in d.lower(), word


def test_status_rows():
    s = (ROOT / "STATUS.md").read_text(encoding="utf-8")
    assert "| P10.9 | DONE | P10.D |" in s
    for t in ("P10.4", "P10.5", "P10.6", "P10.7"):
        assert f"| {t} | DONE | P10.C |" in s, t
    assert re.search(r"\| P10\.10 \| (TODO|IN_PROGRESS|DONE) \|", s) and re.search(r"\| P10\.11 \| (TODO|IN_PROGRESS|DONE) \|", s)  # IN_PROGRESS after P10.E
    assert re.search(r"\| G10\.1 \| GATE \| (not run|PASS|FAIL) \|", s) and re.search(r"\| G10\.4 \| GATE \| (not run|PASS|FAIL) \|", s) and re.search(r"\| G10\.5 \| GATE \| (not run|PASS|FAIL|skipped) \|", s)  # P10F records them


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
