"""P10G (DEC-81): the look of the dashboard. The theme file, the one place where HTML goes onto a page, how a table writes its cells, and what the pages show now.

What is drawn did not change (the tests of P10D still read the same tables, charts and texts); these tests are about how it is drawn.
Skipped where streamlit is not installed (it is pinned in requirements.lock)."""
import ast
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from test_p10d_dashboard import app, charts, frame, go, world  # noqa: E402,F401  (the fixtures and helpers of the page tests)

from serve import dashboard as dash  # noqa: E402
from serve import dashdata as dd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / ".streamlit" / "config.toml"
DASH = ROOT / "serve" / "dashboard.py"
DASH_SOURCES = ("serve/dashboard.py", "serve/dashdata.py")
DASH_IMPORTS = {"__future__", "sys", "pathlib", "numpy", "streamlit", "serve"}  # at the top of serve/dashboard.py; pandas is imported in a function (no new dependency: R10)


# ---------------------------------------------------------------------------------------------- the theme file
def test_streamlit_reads_the_theme_file_and_knows_every_key_of_it():
    r = subprocess.run([sys.executable, "-m", "streamlit", "config", "show"], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-800:]
    assert "is not a valid config option" not in r.stdout + r.stderr, (r.stdout + r.stderr)[-800:]  # a misspelt key is only a warning of Streamlit; here it fails
    conf = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    for section in (conf["client"], {k: v for k, v in conf["theme"].items() if not isinstance(v, (dict, list))}, conf["theme"]["sidebar"]):
        for k, v in section.items():
            assert f'{k} = "{v}"' in r.stdout, (k, v)  # `config show` prints the value that it read, between quotes


def test_the_theme_keeps_the_colours_of_the_data_for_the_data():
    conf = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    data_colours = {c.lower() for c in (*dd.STATUS_COLORS, *dd.PHASE_COLORS, dd.BAR_COLOR)}
    ui = {v.lower() for sec in (conf["theme"], conf["theme"]["sidebar"]) for k, v in sec.items() if isinstance(v, str) and v.startswith("#") and k != "linkColor"}
    assert not ui & data_colours, ui & data_colours  # the interface is ink and grey; blue, orange and green mean a status
    assert conf["client"]["toolbarMode"] == "minimal"  # no Deploy button: this is not an app that is deployed from the browser


def test_the_images_carry_the_theme_file_to_the_folder_that_the_dashboard_starts_in():
    ignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert not [ln for ln in ignore if ln.strip() and not ln.startswith("#") and ln.strip().strip("/").startswith(".streamlit")]
    for f in ("Dockerfile.cpu", "Dockerfile.gpu"):
        text = (ROOT / "docker" / f).read_text(encoding="utf-8")
        assert re.search(r"(?m)^WORKDIR /app$", text) and re.search(r"(?m)^COPY .*\. /app$", text), f  # the whole repository root, so .streamlit/ too
    # DEC-85: compose does not start the Streamlit app any more (the web UI is the dashboard of the images); the Streamlit app and its theme file stay in the image and in the repository (the engineering view)
    assert "streamlit" not in (ROOT / "docker" / "compose.yaml").read_text(encoding="utf-8").lower().replace("not the streamlit app", "")


# ---------------------------------------------------------------------------------------------- HTML, imports
def test_the_css_is_a_constant_and_the_only_html_on_any_page():
    src = DASH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert "unsafe_allow_html" not in src  # DEC-78: no field of a report is ever put on the page as HTML
    css = [n for n in tree.body if isinstance(n, ast.Assign) and [t.id for t in n.targets if isinstance(t, ast.Name)] == ["CSS"]]
    assert len(css) == 1 and isinstance(css[0].value, ast.Constant) and isinstance(css[0].value.value, str)
    text = css[0].value.value
    assert "url(" not in text and "@import" not in text and "http" not in text  # nothing is fetched from anywhere
    calls = [(f.name, c) for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) for c in ast.walk(f) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "html"]
    assert [name for name, _ in calls] == ["style"]  # one call, in `style`
    arg = calls[0][1].args[0]  # "<style>" + CSS + "</style>"
    assert isinstance(arg, ast.BinOp) and {n.id for n in ast.walk(arg) if isinstance(n, ast.Name)} == {"CSS"}
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr in ("components", "iframe")]


def test_the_dashboard_imports_nothing_that_it_did_not_import_before():
    tree = ast.parse(DASH.read_text(encoding="utf-8"))
    top = set()
    for n in tree.body:
        if isinstance(n, ast.Import):
            top |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            top.add((n.module or "").split(".")[0])
    assert top == DASH_IMPORTS, top
    inner = {a.name.split(".")[0] for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) for n in ast.walk(f) if isinstance(n, ast.Import) for a in n.names}
    assert inner == {"pandas"}, inner  # pandas is a dependency of the service already (serve/ingest.py) and of Streamlit


def test_md_text_shows_text_as_it_is():
    assert dash.md_text("engine seal/tube/bolt loose or damage") == "engine seal/tube/bolt loose or damage"
    assert dash.md_text("a_b *c* [d](e) #f") == "a\\_b \\*c\\* \\[d\\]\\(e\\) \\#f"
    assert dash.md_text("") == "" and dash.md_text("$x$ <b>") == "\\$x\\$ \\<b\\>"


# ---------------------------------------------------------------------------------------------- how a table writes its cells
def test_a_status_has_the_shape_of_the_chart_and_a_tint_of_its_colour():
    assert [dash.MARK[s] for s in dd.STATUSES] == ["●", "■", "◆"]  # circle, square, diamond: the shapes of dd.STATUS_SHAPES
    assert len(set(dash.MARK.values())) == 3 and set(dash.TINT) == set(dd.STATUSES) == set(dash.MARK)
    for s in dd.STATUSES:
        assert dash._cell(s) == f"{dash.MARK[s]} {s}" and dash.TINT[s] in dash._tint(s)
    assert dash._tint("no report yet") == "" and dash._tint(3) == "" and dash._cell("no report yet") == "no report yet"


def test_cells_are_written_without_padding_zeros_and_missing_values_without_the_word_none():
    assert dash._cell(0.4679) == "0.4679" and dash._cell(0.001953125) == "0.001953125" and dash._cell(1251.4) == "1251.4" and dash._cell(7) == "7"
    assert dash._text(None) == dash.MISSING == "—" and dash._text(float("nan")) == "—"
    assert dash._text(True) == "yes" and dash._text(False) == "no" and dash._text(0.5) == "0.5" and dash._text(3) == "3" and dash._text("VALIDATED") == "VALIDATED"


def test_a_column_with_a_missing_value_or_a_bool_is_text_and_the_others_keep_their_data():
    rows = [{"A": 1, "S": "VALIDATED", "F": True, "N": 0.5, "K": "x"}, {"A": 2, "S": "INCONCLUSIVE", "F": None, "N": None, "K": "y"}]
    sty = dash.shown(rows)
    d = sty.data
    assert d["A"].tolist() == [1, 2] and d["S"].tolist() == ["VALIDATED", "INCONCLUSIVE"] and d["K"].tolist() == ["x", "y"]  # untouched: a test reads these
    assert d["F"].tolist() == ["yes", "—"] and d["N"].tolist() == ["0.5", "—"]
    html = sty.to_html()
    assert f"{dash.MARK['VALIDATED']} VALIDATED" in html and dash.TINT["VALIDATED"] in html and dash.TINT["INCONCLUSIVE"] in html
    assert "None" not in html and "nan" not in html.lower().replace("nan>", "")
    assert rows[0]["F"] is True and rows[1]["N"] is None  # the rows that were passed in are not changed


def test_an_empty_table_and_a_table_without_jinja2():
    assert dash.shown([]) == []
    mp = pytest.MonkeyPatch()
    try:
        def no_jinja2(self):
            raise ImportError("jinja2")

        mp.setattr(pd.DataFrame, "style", property(no_jinja2))
        plain = dash.shown([{"A": 1, "F": True}])
        assert isinstance(plain, pd.DataFrame) and plain["F"].tolist() == ["yes"]  # drawn without the styling, not with an exception
    finally:
        mp.undo()


# ---------------------------------------------------------------------------------------------- the charts
def test_every_chart_has_the_shared_look_and_a_legend_above_the_plot():
    assert dd.VEGA_CONFIG["legend"]["orient"] == "top" and dd.VEGA_CONFIG["view"]["stroke"] is None
    json.dumps(dd.VEGA_CONFIG, allow_nan=False)  # plain JSON
    rows = [{"n": 1, "flight_id": "f1", "score": 0.5, "status": "VALIDATED", "flag": False, "n_issue_classes": 0}]
    att = [{"group": g, "share": s} for g, s in zip(dd.GROUPS, (0.5, 0.3, 0.2))]
    sensor = dd.sensor_spec("OilT", [{"t": 0.0, "value": 1.0, "seg": 0}], [{"phase": "taxi", "start_s": 0.0, "end_s": 10.0}], 10.0, True)
    for spec in (dd.timeline_spec(rows), dd.attribution_spec(att), sensor):
        assert spec["config"] is dd.VEGA_CONFIG and spec["width"] == "container"
    a = dd.attribution_spec(att)
    assert a["height"] >= 150 and a["encoding"]["y"]["title"] is None  # three bars and their labels fit; the heading above the chart names the groups


# ---------------------------------------------------------------------------------------------- the pages
def test_the_fleet_page_has_no_word_none_and_no_checkbox(app, world):
    at = go(app.run(), "Fleet")
    f = frame(at, "Aircraft")
    assert f["Flag raised"].tolist()[2] == "—" and set(f["Flag raised"]) <= {"yes", "no", "—"}
    assert f.loc[2, ["Latest score", "Last flight", "Last report at", "Stream running", "Model"]].tolist() == ["—"] * 5
    assert f["Status"].tolist()[:2] == [world["reports"]["fl1"]["validity_status"], world["reports"]["fl2"]["validity_status"]]  # the data of a status column are the statuses
    assert any(m.label == "VALIDATED" for m in at.metric) and len(at.metric) == 5


def test_the_aircraft_page_keeps_its_sections_and_shows_the_issue_class_set_as_text(app, world):
    at = go(app.run(), "Aircraft")
    assert [h.value for h in at.subheader] == ["Score across flights", "One flight", "Sensors with the flight phases"]
    labels = [m.label for m in at.metric]
    assert labels[:6] == [r[0] for r in dd.state_rows({"n_flights": 0, "live": None, "n_embeddings": 0, "embed_fifo": 50, "n_maintenance": 0})]
    assert labels[6:] == ["Score", "Flag raised", "Validity status"]  # three cards; the issue-class set is text below them
    rep = world["reports"]["fl1"]
    expected = "**Issue-class set**  \n" + (dash.md_text(", ".join(rep["issue_class_set"])) or "none")
    assert expected in [m.value for m in at.markdown]


def test_the_sidebar_keeps_the_health_line_and_folds_the_paths_into_one_expander(app, world):
    at = app.run()
    assert any(c.value.startswith("API: ok; model ") for c in at.sidebar.caption)
    ex = [e for e in at.sidebar.expander if e.label == "Connection"]
    assert len(ex) == 1 and any("Data: the API at http://testserver" in c.value for c in ex[0].caption)


def test_the_theme_does_not_change_what_a_page_is_made_of(app, world):
    for page, header in (("Fleet", "Fleet"), ("Aircraft", "Aircraft"), ("Audit", "Audit")):
        at = go(app.run(), page)
        assert [h.value for h in at.header] == [header] and not at.exception and not at.error
