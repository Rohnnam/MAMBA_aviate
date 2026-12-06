"""DEC-82, DEC-83 and DEC-84 (package P10H) and what the web UI is not allowed to do: read only, no model, no HOLDOUT, no text from a model; and the sentence table is in step with the code.

The records are read from docs/decisions.md and the table of sentences from docs/webui_copy.md.
"""
import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

from serve.webui import copy as C

ROOT = Path(__file__).resolve().parents[1]
WEBUI = sorted((ROOT / "serve" / "webui").glob("*.py"))
DOC = ROOT / "docs" / "webui_copy.md"


def records():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^(?=## DEC-\d+\s*$)", text)
    return {re.match(r"## (DEC-\d+)", p).group(1): p for p in parts if p.startswith("## DEC-")}


def doc_rows():
    rows = {}
    for line in DOC.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\| `([\w]+)` \| (.*?) \| (.*) \|$", line)
        if m:
            rows[m.group(1)] = (m.group(2), m.group(3))
    return rows


# ---------------------------------------------------------------------------------------------- the records
def test_dec82_and_dec83_are_present_once_in_order_after_dec81():
    heads = re.findall(r"(?m)^## (DEC-\d+)\s*$", (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8"))
    for d in ("DEC-82", "DEC-83"):
        assert heads.count(d) == 1
    assert heads.index("DEC-82") == heads.index("DEC-81") + 1 and heads.index("DEC-83") == heads.index("DEC-82") + 1


def test_dec82_has_its_items_and_says_what_was_not_checked():
    d = records()["DEC-82"]
    for item in "abcdefg":
        assert f"\n({item}) " in d, item
    for word in ("Expected channels", "Pooled over the four fold models", "per-class table", "wrapped_table", "note_lines", "tests/test_p10h_cutoff.py", "five deliberate breakages",
                 "at.table", "1024 px", "Firefox", "not changed", "unsafe_allow_html", "R10", "DEC-81"):
        assert word in d, word


def test_dec83_has_its_items_and_the_decisions_of_the_brief():
    d = records()["DEC-83"]
    for item in "abcdefghij":
        assert f"\n({item}) " in d, item
    for word in ("it just looks like logs", "FastAPI, not Flask", "R10", "second app", "serve/webui/", "uvicorn serve.webui.app:app --host 127.0.0.1 --port 8502", "GET-only", "no torch",
                 "Maintenance controller", "Flight or maintenance engineer", "Safety reviewer", "Fleet", "Aircraft", "Assurance", "deny-list",
                 "R17", "R18", "docs/webui_copy.md", "HOLDOUT_EVALUATED = False", "P11.1", "apple-design", "frontend-design", "not available in this session",
                 "Content-Security-Policy", "createTextNode", "innerHTML", "no TLS", "textContent" if False else "setAttribute", "16 deliberate breakages",
                 "Not done", "docker/compose.yaml", "scripts/e2e.py", "tests/test_p10f_record.py", "E2E_NEW_SHA", "CHECKS_SRC_SHA", "lock-P10", "R9", "Safari", "a screen reader",
                 "channel names", "WEBUI_PATHS", "3156 passed in 9 min 22 s", "~/Downloads/p10h_shots.zip", "Do not drift"):
        assert word in d, word


def test_dec83_states_the_four_state_rule_and_the_four_ways_it_differs_from_the_brief():
    d = records()["DEC-83"]
    for s in ("Awaiting first report", "No flag raised", "Needs attention", "Review with caution", "DEC-76 (c)", "DEC-65 (l) 7", "DEC-67 (b)", "37.2%",
              "The evidence is consistent", "(iii)", "(iv)", "coverage_target", "binary flag"):
        assert s in d, s
    for k in ("state_attention", "state_caution", "state_no_flag", "state_awaiting"):
        assert C.COPY[k] in d, k  # the labels of the record are the labels of the page
    assert C.COPY["state_attention_sub"] in d


def test_dec83_names_the_limits_and_the_flag_that_the_owner_flips():
    d = records()["DEC-83"]
    assert "HOLDOUT_EVALUATED" in d and "sets it to True when P11.1 is done" in d
    for words in ("airworthiness determination", "not a clearance", "37%", "one flight school", "40 to 45 in 100", "9 of 19", "drafts", "four development models", "one training seed", "NTSB counts are context only"):
        assert words in d, words


def test_dec84_is_present_once_after_dec83_and_says_what_it_changes_and_what_it_does_not():
    heads = re.findall(r"(?m)^## (DEC-\d+)\s*$", (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8"))
    assert heads.count("DEC-84") == 1 and heads.index("DEC-84") == heads.index("DEC-83") + 1
    d = records()["DEC-84"]
    for item in "abcdefghi":
        assert f"\n({item}) " in d, item
    for word in ("Do not drift", "bland", "Cessna 172", "not a statement about the aircraft", "No state is green", "cyan", "WCAG 2.2.2", "three times", "56 KB", "Docker", "R10", "R17",
                 "legend", "stats", "as_stat_*", "docs/webui_copy.md", "never glass", "No test of safety", "Safari", "screen reader", "no screen, route, sentence or limit"):
        assert word.lower() in d.lower(), word
    for k in ("state_attention", "state_caution", "state_no_flag", "state_awaiting", "as_stat_flights", "as_stat_validated", "as_stat_context", "as_stat_inconclusive"):
        assert C.COPY[k] in d, k  # the labels of the record are the labels of the page


def test_no_tag_was_made_and_the_locked_paths_are_untouched():
    assert subprocess.run(["git", "rev-parse", "-q", "--verify", "refs/tags/lock-P10"], cwd=ROOT, capture_output=True).returncode != 0 or not (ROOT / ".git").exists()
    for p in ("requirements.lock", ".dockerignore"):  # DEC-85 (P10.I) changed the docker files and scripts/e2e.py on purpose; tests/test_p10i_docker_webui.py pins their changed lines
        r = subprocess.run(["git", "--no-pager", "diff", "--name-only", "e60914f", "--", p], cwd=ROOT, capture_output=True, text=True)
        if (ROOT / ".git").exists() and r.returncode == 0:
            assert r.stdout.strip() == "", p  # this package does not touch them
    lock = (ROOT / "requirements.lock").read_text(encoding="utf-8").lower()
    assert "flask" not in lock  # the reason for FastAPI (R10)


def test_the_files_that_the_record_names_exist():
    for p in ("serve/webui/__init__.py", "serve/webui/app.py", "serve/webui/viewmodel.py", "serve/webui/copy.py", "serve/webui/static/index.html", "serve/webui/static/app.css",
              "serve/webui/static/app.js", "docs/webui_copy.md", "tests/webui_gallery.py", "tests/test_p10h_cutoff.py", "tests/test_p10h_webui_viewmodel.py",
              "tests/test_p10h_webui_http.py", "tests/test_p10h_webui_static.py"):
        assert (ROOT / p).is_file(), p
    assert "WEBUI_PATHS" in (ROOT / "tests" / "test_p10f_record.py").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------- the table of sentences
def test_every_key_of_the_sentence_table_has_a_row_with_the_same_sentence_and_a_source():
    rows = doc_rows()
    missing = sorted(set(C.COPY) - {k for k in rows})
    assert not missing, missing  # a key that is not in docs/webui_copy.md
    assert not (set(rows) - set(C.COPY) - set(C.CHANNEL_NAMES)), set(rows) - set(C.COPY) - set(C.CHANNEL_NAMES)
    for k, tpl in C.COPY.items():
        sentence, source = rows[k]
        assert sentence == tpl.replace("|", "\\|"), k  # the document shows the sentence that the code has
        assert source.strip() and len(source.strip()) > 3, k


def test_every_source_is_a_record_or_the_uis_own_wording():
    rows = doc_rows()
    for k in C.COPY:
        src = rows[k][1]
        assert re.search(r"DEC-\d+|CONTEXT|PLAN|R1[48]|grounding/|configs/|docs/results|serve/dashdata|FB9|the UI's own wording|the brief|as above", src), (k, src)


def test_the_limit_sentences_and_the_sensor_names_are_in_the_document():
    text = DOC.read_text(encoding="utf-8")
    for s in C.limits():
        assert s in text, s
    for ch, name in C.CHANNEL_NAMES.items():
        assert f"| `{ch}` | {name} |" in text, ch
    assert "not checked against a Garmin document" in text.replace("**", "") or "not checked against a Garmin document" in text
    assert "no maintenance professional" in text  # the one claim of the brief that no record backs is named as such


def test_no_sentence_of_the_table_claims_what_a_model_could_have_written():
    for k, s in C.COPY.items():
        assert not re.search(r"\b(probably|likely to|suggests?|recommend\w*|you should|we think|it seems)\b", s, re.I), (k, s)


# ---------------------------------------------------------------------------------------------- what the web UI may not do
def calls_and_imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    attrs, names, mods, froms = set(), set(), set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute):
            attrs.add(n.attr)
        elif isinstance(n, ast.Name):
            names.add(n.id)
        elif isinstance(n, ast.Import):
            mods |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            froms.add((n.module or "", tuple(a.name for a in n.names)))
            mods.add(n.module or "")
    return attrs, names, mods, froms


def test_the_web_ui_only_reads():
    for p in WEBUI:
        attrs, names, mods, _ = calls_and_imports(p)
        assert not attrs & {"post", "put", "delete", "patch", "options", "websocket", "api_route", "add_api_route", "route", "request", "send", "stream"}, (p.name, attrs)
        assert not attrs & {"write_text", "write_bytes", "unlink", "mkdir", "rmtree", "remove", "rename", "touch", "dump"}, p.name
        assert "open" not in names, p.name
        assert not {m for m in mods if m.split(".")[0] in ("requests", "urllib3", "websockets", "shutil", "subprocess", "sqlite3", "socket", "http")}, p.name
        assert "unsafe_allow_html" not in p.read_text(encoding="utf-8")


def test_the_web_ui_calls_no_model_and_imports_none_of_the_service():
    for p in WEBUI:
        _, _, mods, froms = calls_and_imports(p)
        bad = {m for m in mods if m.split(".")[0] in ("torch", "mamba_ssm", "models", "train", "audit", "streamlit", "pandas") or m in ("serve.engine", "serve.api", "serve.ingest")}
        assert not bad, (p.name, bad)
        for mod, names in froms:  # serve.state_store is imported for one name only: the error class of an id that the store refuses
            if mod == "serve.state_store":
                assert names == ("BadValue",), (p.name, names)


def test_the_web_ui_does_not_name_the_holdout_outside_the_one_constant():
    for p in WEBUI:
        text = p.read_text(encoding="utf-8")
        if p.name == "copy.py":
            assert len(re.findall(r"(?i)holdout", text)) >= 5  # the constant, its comment, the two sentences, their keys
            continue
        text = re.sub(r'holdout_sentence|"holdout"', "", text)  # the view model has a key for the sentence about the held-out flights, and calls the function of copy.py that picks it
        assert "holdout" not in text.lower(), p.name  # R14: nothing here opens or names a HOLDOUT file


def test_a_process_that_builds_every_view_never_loads_torch_or_streamlit():
    code = (
        "import sys, tempfile, numpy\n"
        f"sys.path.insert(0, {str(ROOT)!r}); sys.path.insert(0, {str(ROOT / 'tests')!r})\n"
        "import webui_gallery as G\n"
        "from serve.webui import app as W, viewmodel as V, copy as C\n"
        "from fastapi.testclient import TestClient\n"
        "d = tempfile.mkdtemp()\n"
        "tc = TestClient(W.create_app(client=G.Gallery('all', d), logs=d, root=" + repr(str(ROOT)) + "))\n"
        "for path in ('/', '/api/fleet', '/api/aircraft/GAL-ATTENTION', '/api/assurance'):\n"
        "    assert tc.get(path).status_code == 200, path\n"
        "bad = [m for m in ('torch', 'mamba_ssm', 'streamlit', 'models', 'train', 'serve.engine', 'serve.api', 'serve.ingest') if m in sys.modules]\n"
        "print('LOADED', bad)\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-800:]
    assert "LOADED []" in r.stdout, r.stdout


def test_the_package_names_no_dependency_that_the_lock_does_not_have():
    lock = (ROOT / "requirements.lock").read_text(encoding="utf-8").lower()
    stdlib = set(sys.stdlib_module_names)
    local = {"serve", "__future__"}
    for p in WEBUI:
        _, _, mods, _ = calls_and_imports(p)
        for m in mods:
            top = m.split(".")[0]
            if top in stdlib or top in local or not top:
                continue
            assert re.search(rf"(?m)^{re.escape(top.lower())}==", lock) or top in ("yaml",) and re.search(r"(?m)^pyyaml==", lock), (p.name, top)
