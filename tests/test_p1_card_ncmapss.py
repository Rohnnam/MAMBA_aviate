"""G1.5 and unit tests of scripts/make_data_card_ncmapss.py (PLAN P1.19, N-CMAPSS half).

G1.5: docs/data_card_ncmapss.md gives the primary subset, the varying theta components, and the TRAIN, VAL, and EVAL units.

The first group of tests builds small synthetic N-CMAPSS files and runs the real scripts on them:
scripts/inspect_ncmapss.py (P1.6), scripts/table_p1b.py (P1.15), and scripts/make_splits_ncmapss.py (P1.16, P1.17).
Then it builds the card. Every number in the card is compared with a number that the test computes from the HDF5 arrays with
pandas, not from the JSON files. (The synthetic files come from tests/test_p1_table_p1b.py.)
The second group changes the JSON files and checks that the card script stops when the three files do not belong together.
The last group reads the real files. It is skipped when they are absent.
"""

import copy
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
CONSTANTS = ROOT / "configs" / "plan_constants.yaml"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


card = load("make_data_card_ncmapss", ROOT / "scripts" / "make_data_card_ncmapss.py")
ms = load("make_splits_ncmapss", ROOT / "scripts" / "make_splits_ncmapss.py")
tpt = load("tpt_for_card", ROOT / "tests" / "test_p1_table_p1b.py")  # build_release, run, with_constants, NAMES, T_VAR, DEV, TEST

REAL_INSPECT = ROOT / "docs" / "inspect_ncmapss.json"
REAL_TABLE = ROOT / "docs" / "table_p1b.json"
REAL_SPLITS = ROOT / "data" / "splits" / "ncmapss_splits.json"
REAL_CARD = ROOT / "docs" / "data_card_ncmapss.md"

DEV6 = {1: (12, 1), 2: (12, 2), 3: (12, 3), 4: (12, 1), 5: (12, 2), 6: (12, 3)}  # unit -> (cycles, Fc)


# ------------------------------------------------------------------ helpers


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1) + "\n")


def make_world(tmp_path, kinds, monkeypatch=None, order=None):
    """Synthetic release -> P1.6 JSON -> P1.15 JSON -> P1.16/P1.17 JSON, all made by the real scripts."""
    rel = tpt.build_release(tmp_path, kinds)
    if order is not None:
        tpt.with_constants(monkeypatch, SUBSET_ORDER=order)
    assert tpt.run(rel) == 0
    splits = tmp_path / "out" / "ncmapss_splits.json"
    assert ms.main(["run", "--table", str(rel["out"]), "--inspect", str(rel["p16"]), "--constants", str(CONSTANTS), "--out", str(splits)]) == 0
    return {"rel": rel, "dir": tmp_path, "insp": rel["p16"], "table": rel["out"], "splits": splits}


def run_card(w, out, *extra):
    return card.main(["--inspect", str(w["insp"]), "--table", str(w["table"]), "--splits", str(w["splits"]), "--out", str(out), *extra])


def card_text(w, tmp_path, name="card.md"):
    out = tmp_path / name
    assert run_card(w, out) == 0
    return out.read_text()


def clone(w, tmp_path, mutate=None, rehash=True):
    """Copy the three JSON files with a change. rehash=True keeps the source checksums of the later files right."""
    i, t, s = (read_json(w[k]) for k in ("insp", "table", "splits"))
    if mutate:
        mutate(i, t, s)
    d = tmp_path / "m"
    d.mkdir(exist_ok=True)
    p = {"insp": d / "inspect_ncmapss.json", "table": d / "table_p1b.json", "splits": d / "ncmapss_splits.json"}
    write_json(p["insp"], i)
    if rehash:
        t["source"]["inspect_json_sha256"] = sha(p["insp"])
    write_json(p["table"], t)
    if rehash:
        s["source"]["inspect_json_sha256"] = sha(p["insp"])
        s["source"]["table_p1b_json_sha256"] = sha(p["table"])
    write_json(p["splits"], s)
    return {**w, **p}


def expect_stop(w, tmp_path, capsys, fragment):
    out = tmp_path / "stopped.md"
    capsys.readouterr()
    with pytest.raises(SystemExit) as e:
        run_card(w, out)
    err = capsys.readouterr().err
    assert e.value.code == 1 and err.startswith("STOP: ") and fragment in err, err
    assert not out.exists()


# ---- reading the markdown


def split_row(line):
    cells = re.split(r"(?<!\\)\|", line.strip())[1:-1]
    return [c.strip().replace("\\|", "|") for c in cells]


def tables(text):
    """[(heading line, header cells, rows)] for each markdown table."""
    out, heading, lines, i = [], "", text.splitlines(), 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("#"):
            heading = ln
        if ln.startswith("|") and i + 1 < len(lines) and re.fullmatch(r"\|(---\|)+", lines[i + 1]):
            rows, j = [], i + 2
            while j < len(lines) and lines[j].startswith("|"):
                rows.append(split_row(lines[j]))
                j += 1
            out.append((heading, split_row(ln), rows))
            i = j
            continue
        i += 1
    return out


def tab(text, heading_prefix, k=0):
    hit = [t for t in tables(text) if t[0].startswith(heading_prefix)]
    return hit[k][1], hit[k][2]


def summary(text):
    return {r[0]: r[1] for r in tab(text, "## 0.")[1]}


def ints_in(s):
    return [int(x) for x in re.findall(r"-?\d+", s)]


def names_in(s):
    return re.findall(r"`([^`]+)`", s)


# ---- independent truth from the HDF5 arrays


def truth(w, subset="DS02"):
    path = w["rel"]["src"] / tpt.NAMES[subset]
    with h5py.File(path, "r") as f:
        a_dev, a_test, t_dev = f["A_dev"][:], f["A_test"][:], f["T_dev"][:]

    def per_unit(a):
        df = pd.DataFrame({"unit": a[:, 0].astype(int), "cycle": a[:, 1].astype(int), "fc": a[:, 2].astype(int)})
        return {int(u): {"cycles": int(x.cycle.nunique()), "rows": int(len(x)), "fc": sorted(int(v) for v in x.fc.unique())} for u, x in df.groupby("unit")}

    df = pd.DataFrame(t_dev, columns=tpt.T_VAR)
    df["unit"], df["cycle"] = a_dev[:, 0].astype(int), a_dev[:, 1].astype(int)
    g = df.groupby(["unit", "cycle"])
    cyc = g[tpt.T_VAR].mean()
    return {
        "path": path, "dev": per_unit(a_dev), "test": per_unit(a_test), "n_dev_rows": len(a_dev), "n_test_rows": len(a_test),
        "cyc": cyc, "var": cyc.var(ddof=0), "max_dev": (df[tpt.T_VAR] - g[tpt.T_VAR].transform("mean")).abs().max(),
    }  # fmt: skip


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    """DS02 (one trend component, one noise component) is selected. DS03 follows in SUBSET_ORDER and is not read. 4 dev units, 2 EVAL units."""
    return make_world(tmp_path_factory.mktemp("base"), {"DS02": "mixed", "DS03": "noise"})


@pytest.fixture(scope="module")
def base_card(base, tmp_path_factory):
    return card_text(base, tmp_path_factory.mktemp("basecard"))


# ------------------------------------------------------------------ G1.5


def check_g15(text, w, subset="DS02"):
    """The five items of G1.5, compared with the arrays of the HDF5 file."""
    t, sp = truth(w, subset), read_json(w["splits"])
    s = summary(text)
    assert sp["subset"] == subset
    assert s["Primary subset"] == f"**{subset}**"
    varying = [c for c in tpt.T_VAR if t["var"][c] > 1e-8]
    assert varying, "the synthetic subset must have varying components"
    assert names_in(s["Varying θ components"]) == varying
    train, val, ev = ints_in(s["TRAIN units"]), ints_in(s["VAL units"]), ints_in(s["EVAL units (the official test units)"])
    assert sorted(train + val) == sorted(t["dev"]) and not set(train) & set(val)
    assert ev == sorted(t["test"]) and not set(ev) & set(t["dev"])
    assert len(val) == (2 if len(t["dev"]) >= 6 else 1)
    assert (train, val, ev) == (sp["train_units"], sp["val_units"], sp["eval_units"])


def test_g15_four_dev_units(base, base_card):
    assert len(truth(base)["dev"]) == 4
    check_g15(base_card, base)


def test_g15_six_dev_units(tmp_path, monkeypatch):
    monkeypatch.setattr(tpt, "DEV", DEV6)
    w = make_world(tmp_path, {"DS02": "mixed"})
    check_g15(card_text(w, tmp_path), w)


def test_g15_when_the_second_subset_is_the_primary_one(tmp_path):
    w = make_world(tmp_path, {"DS02": "none", "DS03": "mixed"})  # DS02 has no varying component, so the walk goes on to DS03
    text = card_text(w, tmp_path)
    check_g15(text, w, "DS03")
    _, rows = tab(text, "## 6.")
    assert [(r[0], r[8]) for r in rows] == [("DS02", "read, does not agree"), ("DS03", "read, agrees")]
    assert "Not read (they come after the selected subset in SUBSET_ORDER): DS01, DS04, DS05, DS06, DS07, DS08." in text
    assert f"`data_set/{tpt.NAMES['DS03']}`" in summary(text)["File"]


def test_the_card_has_a_section_for_each_g15_item(base_card):
    heads = [ln for ln in base_card.splitlines() if ln.startswith("## ")]
    assert [h.split(" ")[1] for h in heads] == ["0.", "1.", "2.", "3.", "4.", "5.", "6.", "7."]


# ------------------------------------------------------------------ the numbers against pandas


def test_the_units_table_matches_the_arrays(base, base_card):
    t, sp = truth(base), read_json(base["splits"])
    head, rows = tab(base_card, "## 4.", 0)
    assert head == ["Unit", "Part", "Fc values", "Cycles", "Rows", "Cycles numbered 1..n"]
    part_of = {**{u: "TRAIN" for u in sp["train_units"]}, **{u: "VAL" for u in sp["val_units"]}, **{u: "EVAL" for u in sp["eval_units"]}}
    got = {int(r[0]): r for r in rows}
    assert sorted(got) == sorted(part_of) and len(rows) == len(part_of)
    for u, r in got.items():
        src = t["dev"].get(u) or t["test"][u]
        assert r[1] == part_of[u]
        assert ints_in(r[2]) == src["fc"] and int(r[3]) == src["cycles"] and int(r[4]) == src["rows"] and r[5] == "true"


def test_the_totals_by_part_match_the_arrays(base, base_card):
    t, sp = truth(base), read_json(base["splits"])
    _, rows = tab(base_card, "### By part")
    by = {r[0]: r for r in rows}
    for part, units in (("TRAIN", sp["train_units"]), ("VAL", sp["val_units"]), ("EVAL", sp["eval_units"])):
        src = [t["dev"].get(u) or t["test"][u] for u in units]
        assert int(by[part][1]) == len(units)
        assert int(by[part][2]) == sum(x["cycles"] for x in src) and int(by[part][3]) == sum(x["rows"] for x in src)
        assert ints_in(by[part][4]) == sorted({v for x in src for v in x["fc"]})
    s = summary(base_card)
    assert s["Cycles"] == "TRAIN {}, VAL {}, EVAL {}".format(*(by[p][2] for p in ("TRAIN", "VAL", "EVAL")))
    assert s["Rows in the file"] == f"A_dev {t['n_dev_rows']}, A_test {t['n_test_rows']}"


def test_the_file_row_has_the_size_and_checksum_of_the_file(base, base_card):
    t, s = truth(base), summary(base_card)
    assert s["File"] == f"`data_set/{t['path'].name}` ({t['path'].stat().st_size} bytes)"
    assert s["File SHA-256"] == f"`{sha(t['path'])}`"


def test_the_theta_table_matches_pandas(base, base_card):
    t = truth(base)
    head, rows = tab(base_card, "## 2.")
    assert head == ["Component", "Mean", "Min", "Max", "Max |θ − cycle mean|", "Var(θ)", "Varies", "Var(θ̃)", "Ratio", "Ratio ≥ 0.05"]
    assert [r[0].strip("`") for r in rows] == tpt.T_VAR
    for r in rows:
        c = r[0].strip("`")
        cyc = t["cyc"][c]
        assert float(r[1]) == pytest.approx(cyc.mean(), rel=1e-5, abs=1e-12)
        assert float(r[2]) == pytest.approx(cyc.min(), rel=1e-5, abs=1e-12)
        assert float(r[3]) == pytest.approx(cyc.max(), rel=1e-5, abs=1e-12)
        assert float(r[4]) == pytest.approx(t["max_dev"][c], abs=1e-12)
        assert float(r[5]) == pytest.approx(t["var"][c], rel=1e-5, abs=1e-30)
        assert r[6] == ("yes" if t["var"][c] > 1e-8 else "no")


def test_the_ratio_cells_match_the_p1_15_json(base, base_card):
    comps = read_json(base["table"])["subsets"][0]["components"]
    _, rows = tab(base_card, "## 2.")
    assert len(rows) == len(comps) == 10
    seen = 0
    for r, c in zip(rows, comps):
        if c["varying"]:
            seen += 1
            assert float(r[8]) == pytest.approx(c["ratio"], rel=1e-3) and r[9] == ("yes" if c["ratio"] >= 0.05 else "no")
            assert float(r[7]) == pytest.approx(c["variance_theta_tilde"], rel=1e-5)
        else:
            assert r[7:] == ["n/a", "n/a", "n/a"]
    assert seen == 2
    walk = tab(base_card, "### The walk")[1]
    assert len(walk) == 1 and walk[0][0] == "DS02" and walk[0][1] == "2" and walk[0][3] == "yes"
    assert walk[0][2] == ", ".join(f"{c['name']} {c['ratio']:.4g}" for c in comps if c["varying"])


def test_one_component_agrees_and_one_does_not(base_card):
    s = summary(base_card)
    assert s["Selected by"] == "Table P1-B step 3. Ratios ≥ 0.05: `fan_flow_mod`"
    assert s["Varying θ components"] == "2 of 10: `fan_eff_mod`, `fan_flow_mod`"
    assert names_in(s["Constant θ components"]) == [c for c in tpt.T_VAR if c not in ("fan_eff_mod", "fan_flow_mod")]


def test_the_variable_names_match_the_hdf5_file(base, base_card):
    with h5py.File(truth(base)["path"], "r") as f:
        want = {g: [x.decode() for x in f[f"{g}_var"][:]] for g in ("W", "X_s", "X_v", "T", "A")}
        shapes = {k: list(f[k].shape) for k in f.keys()}
    _, rows = tab(base_card, "## 3.", 0)
    assert [r[0] for r in rows] == ["W", "X_s", "X_v", "T", "A"]
    got = {r[0]: r for r in rows}
    for g, names in want.items():
        assert int(got[g][1]) == len(names) and names_in(got[g][2]) == names
    _, arr = tab(base_card, "### Arrays in the file")
    assert {r[0].strip("`"): ints_in(r[1]) for r in arr} == shapes


def test_a_dtype_with_a_pipe_does_not_break_the_table(base_card):
    assert "| `A_var` | [4] | \\|S5 |" in base_card
    _, rows = tab(base_card, "### Arrays in the file")
    assert [r for r in rows if r[0] == "`A_var`"][0][2] == "|S5"


def test_every_table_row_has_as_many_cells_as_its_header(base_card):
    ts = tables(base_card)
    assert len(ts) >= 8
    for heading, head, rows in ts:
        assert rows, heading
        assert all(len(r) == len(head) for r in rows), heading


# ------------------------------------------------------------------ Fc of the EVAL units


def eval_gap_from_arrays(t):
    dev_fc = {v for u in t["dev"].values() for v in u["fc"]}
    n_all = sum(u["cycles"] for u in t["test"].values())
    n_miss = sum(u["cycles"] for u in t["test"].values() if any(v not in dev_fc for v in u["fc"]))
    return n_miss, n_all


def test_no_fc_gap(base, base_card):
    t = truth(base)
    assert eval_gap_from_arrays(t)[0] == 0
    assert "Every Fc value of the EVAL units is also an Fc value of the dev units." in base_card
    assert "belong to a unit with an Fc" not in base_card and "counted completely" not in base_card
    _, rows = tab(base_card, "### Fc of the EVAL units")
    assert all(r[2] == "yes" for r in rows)


def test_fc_gap_count_agrees_with_the_arrays_and_with_the_p1_15_note(tmp_path, monkeypatch):
    monkeypatch.setattr(tpt, "TEST", {11: (5, 3), 14: (4, 4)})  # unit 14 has an Fc that no dev unit has
    w = make_world(tmp_path, {"DS02": "mixed"})
    text = card_text(w, tmp_path)
    t = truth(w)
    n_miss, n_all = eval_gap_from_arrays(t)
    assert (n_miss, n_all) == (4, 9)
    assert f"{n_miss} of {n_all} EVAL cycles belong to a unit with an Fc that is not in the dev units (Fc 4)." in text
    _, rows = tab(text, "### Fc of the EVAL units")
    assert {r[0]: r[2] for r in rows} == {"11": "yes", "14": "no"}
    # the same figures as the note that table_p1b.py wrote into the decision record
    p16 = next(s for s in read_json(w["insp"])["subsets"] if s["subset"] == "DS02")
    note = tpt.tb.fc_note(p16, [1, 2, 3])
    assert f"{n_miss} of {n_all} EVAL cycles" in note
    assert "multiple" not in text and "counted completely" not in text


def test_a_unit_with_several_fc_values_is_counted_completely(base, tmp_path):
    def mutate(i, t, s):
        for u in next(x for x in i["subsets"] if x["subset"] == "DS02")["units"]:
            if u["unit"] == 11:
                u["fc_values"] = [3, 4]
        next(u for u in s["units"] if u["unit"] == 11)["fc_values"] = [3, 4]

    w = clone(base, tmp_path, mutate)
    text = card_text(w, tmp_path)
    n11 = truth(base)["test"][11]["cycles"]
    assert f"{n11} of {n11 + truth(base)['test'][14]['cycles']} EVAL cycles belong to a unit with an Fc" in text
    assert "A unit with several Fc values is counted completely when one of them is missing." in text
    _, rows = tab(text, "### Fc of the EVAL units")
    assert {r[0]: (r[1], r[2]) for r in rows} == {"11": ("[3, 4]", "no"), "14": ("[1]", "yes")}


def test_a_dev_unit_with_several_fc_values_does_not_add_the_note(base, tmp_path):
    def mutate(i, t, s):
        next(u for u in sub(i)["units"] if u["unit"] == 1)["fc_values"] = [1, 2]
        next(u for u in s["units"] if u["unit"] == 1)["fc_values"] = [1, 2]

    text = card_text(clone(base, tmp_path, mutate), tmp_path)
    assert "counted completely" not in text
    _, rows = tab(text, "## 4.", 0)
    assert [r[2] for r in rows if r[0] == "1"] == ["[1, 2]"]


# ------------------------------------------------------------------ the selection rule


def test_step_3_text_and_the_files_that_were_not_read(base, base_card):
    t = read_json(base["table"])
    assert t["rule"] == "step 3" and t["not_evaluated"][0] == "DS03"
    assert f"Not read (they come after the selected subset in SUBSET_ORDER): {', '.join(t['not_evaluated'])}." in base_card
    assert "Selected: **DS02**, step 3." in base_card
    assert f"Table P1-B did not read {', '.join(t['not_evaluated'])}." in base_card
    _, rows = tab(base_card, "## 6.")
    assert [(r[0], r[8]) for r in rows] == [("DS02", "read, agrees"), ("DS03", "not read")]


def test_step_4_names_the_low_variance(tmp_path, monkeypatch):
    w = make_world(tmp_path, {"DS02": "trend"}, monkeypatch, order=["DS02"])  # the ratio of a trend is about 0, so no subset agrees
    t = read_json(w["table"])
    assert t["rule"] == "step 4" and t["note"]
    text = card_text(w, tmp_path)
    s = summary(text)
    assert s["Selected by"] == "Table P1-B step 4 (low θ̃ variance). Ratios ≥ 0.05: none"
    assert f"Selected: **DS02**, step 4. {t['note']}" in text
    _, rows = tab(text, "## 6.")
    assert rows[0][8] == "read, does not agree"
    walk = tab(text, "### The walk")[1]
    assert walk[0][0] == "DS02" and walk[0][3] == "no"
    assert "Not read (they come after the selected subset in SUBSET_ORDER): none." in text


def test_no_varying_component_at_all(tmp_path, monkeypatch):
    w = make_world(tmp_path, {"DS02": "none"}, monkeypatch, order=["DS02"])
    text = card_text(w, tmp_path)
    s = summary(text)
    assert s["Varying θ components"] == "0 of 10: none"
    assert names_in(s["Constant θ components"]) == tpt.T_VAR
    _, rows = tab(text, "## 2.")
    assert all(r[6] == "no" and r[7:] == ["n/a", "n/a", "n/a"] for r in rows)
    assert tab(text, "### The walk")[1][0][2] == "none"


def test_the_last_entry_of_the_order_leaves_nothing_unread(tmp_path, monkeypatch):
    w = make_world(tmp_path, {"DS02": "mixed"}, monkeypatch, order=["DS02"])
    text = card_text(w, tmp_path)
    assert "Not read (they come after the selected subset in SUBSET_ORDER): none." in text
    assert "Table P1-B did not read" not in text


def test_constants_method_and_residualizer_lines(base, base_card):
    flat = {k: v for sec in yaml.safe_load(CONSTANTS.read_text()).values() for k, v in sec.items()}
    line = next(ln for ln in base_card.splitlines() if ln.startswith("Constants: "))
    assert f"THETA_VAR_MIN {flat['THETA_VAR_MIN']}," in line and f"THETA_VAR_RATIO_MIN {flat['THETA_VAR_RATIO_MIN']}," in line
    assert "SUBSET_ORDER [" + ", ".join(flat["SUBSET_ORDER"]) + "]," in line
    assert "W_SUMMARIES [" + ", ".join(flat["W_SUMMARIES"]) + "]," in line and line.endswith(f"SPLINE_KNOTS {flat['SPLINE_KNOTS']}.")
    assert f"Method (from `docs/table_p1b.json`): {read_json(base['table'])['method']}" in base_card
    assert f"Residualizer: `audit/residualize.py`, SHA-256 `{sha(ROOT / 'audit' / 'residualize.py')[:16]}` (first 16)." in base_card


def test_dev_cycles_and_residualizer_rows(base, base_card):
    n = len(truth(base)["cyc"])
    assert f"Dev cycles: {n}. Residualizer fit rows: {n}, design columns: 13." in base_card  # 1 + 4 spline + 2 Fc + 6 W
    assert "population variance (ddof 0)" in base_card and "above THETA_VAR_MIN (1e-08)" in base_card


def test_the_val_section(base, base_card):
    seed = yaml.safe_load(CONSTANTS.read_text())["general"]["SEED_DEV"]
    sp, t = read_json(base["splits"]), truth(base)
    _, rows = tab(base_card, "## 5.")
    got = {r[0]: r[1] for r in rows}
    assert got["Seed"] == str(seed)
    assert got["Rule"] == "PLAN P1.16: 2 dev units, seed 0. 1 unit if the subset has fewer than 6 dev units"
    assert got["numpy version"] == np.__version__
    assert got["Dev units"] == f"{len(t['dev'])} [{', '.join(str(u) for u in sorted(t['dev']))}]"
    assert got["VAL units"] == f"1 [{sp['val_units'][0]}]"
    assert ints_in(got["TRAIN units"]) == sp["train_units"] and ints_in(got["EVAL units"]) == sp["eval_units"]
    assert got["Method"] == sp["selection"]["method"]
    assert f"(SHA-256 `{sha(base['splits'])[:16]}`, first 16)" in base_card
    s = summary(base_card)
    assert s["VAL selection"] == f"{got['Rule']}. 1 of 4 dev units"
    assert s["Dev units"] == got["Dev units"]
    assert "The draw uses the dev unit IDs only. The EVAL units play no part in it (PLAN R15)." in base_card


def test_the_all_files_table_matches_the_arrays(base, base_card):
    _, rows = tab(base_card, "## 6.")
    assert len(rows) == 2
    for r in rows:
        t = truth(base, r[0])
        assert r[1] == f"`data_set/{t['path'].name}`" and int(r[2]) == t["path"].stat().st_size
        assert ints_in(r[3]) == sorted(t["dev"]) and ints_in(r[4]) == sorted(t["test"])
        assert ints_in(r[5]) == sorted({v for u in t["dev"].values() for v in u["fc"]})
        assert ints_in(r[6]) == sorted({v for u in t["test"].values() for v in u["fc"]})
        varying = [c for c in tpt.T_VAR if t["var"][c] > 1e-8]
        assert r[7] == f"{len(varying)}: {', '.join(varying)}"


def test_the_limits_section(base_card):
    sec = base_card.split("## 7. What the JSON files do not contain")[1]
    bullets = [ln for ln in sec.splitlines() if ln.startswith("- ")]
    assert bullets[0].startswith("- The JSON files have the names of the variables, not their units.")
    assert bullets[1].startswith("- The JSON files do not describe Y, the health state `hs`, or the sampling rate.")
    assert bullets[2] == "- The ratios of section 2 are in-sample values. There is no out-of-sample ratio."
    assert len(bullets) == 4 and bullets[3].startswith("- Table P1-B did not read DS03")


def test_units_without_a_row_count(base, tmp_path):
    def mutate(i, t, s):
        for u in sub(i)["units"]:
            del u["n_rows"]

    text = card_text(clone(base, tmp_path, mutate), tmp_path)
    _, rows = tab(text, "## 4.", 0)
    assert all(r[4] == "n/a" for r in rows)
    _, by = tab(text, "### By part")
    assert all(r[3] == "n/a" for r in by)
    assert "- The JSON has no row count for some units." in text


def test_one_unit_without_a_row_count_only_spoils_its_own_part(base, tmp_path):
    t = truth(base)

    def mutate(i, tt, s):
        del next(u for u in sub(i)["units"] if u["unit"] == 1)["n_rows"]  # unit 1 is a TRAIN unit

    text = card_text(clone(base, tmp_path, mutate), tmp_path)
    _, rows = tab(text, "## 4.", 0)
    got_rows = {r[0]: r[4] for r in rows}
    assert got_rows["1"] == "n/a" and got_rows["2"] == str(t["dev"][2]["rows"])
    _, by = tab(text, "### By part")
    got = {r[0]: r[3] for r in by}
    assert got["TRAIN"] == "n/a" and got["VAL"] == str(t["dev"][4]["rows"]) and got["EVAL"] == str(sum(u["rows"] for u in t["test"].values()))
    assert "- The JSON has no row count for some units." in text


def test_a_val_unit_with_its_own_fc_counts_as_a_dev_unit(tmp_path, monkeypatch):
    monkeypatch.setattr(tpt, "DEV", {1: (12, 1), 2: (12, 2), 3: (12, 3), 4: (12, 5)})  # unit 4 is the only unit with Fc 5
    monkeypatch.setattr(tpt, "TEST", {11: (5, 5), 14: (4, 1)})
    w = make_world(tmp_path, {"DS02": "mixed"})
    sp = read_json(w["splits"])
    assert sp["val_units"] == [4]  # the seed-0 draw for 4 dev units (tests/test_p1_splits_ncmapss.py)
    text = card_text(w, tmp_path)
    assert summary(text)["Fc values"] == "dev units [1, 2, 3, 5], EVAL units [1, 5]"
    assert "Every Fc value of the EVAL units is also an Fc value of the dev units." in text
    _, by = tab(text, "### By part")
    assert {r[0]: r[4] for r in by} == {"TRAIN": "[1, 2, 3]", "VAL": "[5]", "EVAL": "[1, 5]"}


# ------------------------------------------------------------------ files that could not be read


ERROR_ENTRY = {
    "subset": "DS08d", "file": "data_set/N-CMAPSS_DS08d-010.h5", "sha256": "4" * 64, "bytes": 2885034848,
    "error": {"kind": "hdf5_open_failed", "hdf5_message": "Unable to synchronously open file (truncated file)", "file_bytes": 2885034848,
              "superblock_stored_eof": 2885034880, "missing_bytes": 32, "padded_open": "failed: RuntimeError"},
}  # fmt: skip


def test_a_file_with_an_error_entry_is_listed_and_does_not_change_the_primary_subset(base, base_card, tmp_path):
    w = clone(base, tmp_path, lambda i, t, s: i["subsets"].append(copy.deepcopy(ERROR_ENTRY)))
    text = card_text(w, tmp_path)
    assert summary(text) == summary(base_card)
    _, rows = tab(text, "## 6.")
    last = rows[-1]
    assert last[0] == "DS08d" and last[2] == "2885034848" and last[3:7] == ["n/a"] * 4
    assert last[7] == "error: hdf5_open_failed" and last[8] == "not read"
    assert "### Files that could not be read" in text
    assert "**DS08d** `data_set/N-CMAPSS_DS08d-010.h5`, SHA-256 `" + "4" * 64 + "`." in text
    for k, v in ERROR_ENTRY["error"].items():
        assert f"- {k}: {v}" in text
    assert "No variable, unit, or θ value is available for DS08d (section 6)." in text


def test_no_error_entry_no_error_section(base_card):
    assert "could not be read" not in base_card and "No variable, unit, or" not in base_card


# ------------------------------------------------------------------ the card as a file


def test_the_card_is_the_same_each_time_and_has_no_date_or_path(base, base_card, tmp_path):
    again = card_text(base, tmp_path)
    assert again == base_card
    assert not re.search(r"\d{4}-\d{2}-\d{2}", base_card)
    assert str(base["dir"]) not in base_card and "/tmp" not in base_card
    assert base_card.endswith("\n") and not base_card.endswith("\n\n")


def test_the_input_digests_are_the_checksums_of_the_three_files(base, base_card):
    _, rows = tab(base_card, "# Data card")
    assert rows == [
        ["`docs/inspect_ncmapss.json`", sha(base["insp"])[:16]],
        ["`docs/table_p1b.json`", sha(base["table"])[:16]],
        ["`data/splits/ncmapss_splits.json`", sha(base["splits"])[:16]],
    ]


def test_an_existing_different_card_is_not_overwritten(base, base_card, tmp_path, capsys):
    out = tmp_path / "card.md"
    out.write_text("old card\n")
    capsys.readouterr()
    with pytest.raises(SystemExit) as e:
        run_card(base, out)
    assert e.value.code == 1 and "exists and differs" in capsys.readouterr().err
    assert out.read_text() == "old card\n"
    assert run_card(base, out, "--force") == 0 and out.read_text() == base_card
    capsys.readouterr()
    assert run_card(base, out) == 0
    assert "unchanged" in capsys.readouterr().out


def test_an_empty_existing_file_is_replaced_without_force(base, base_card, tmp_path):
    out = tmp_path / "card.md"
    out.write_text("")
    assert run_card(base, out) == 0 and out.read_text() == base_card


def test_check_mode(base, base_card, tmp_path, capsys):
    out = tmp_path / "card.md"
    assert run_card(base, out, "--check") == 1 and not out.exists()  # missing card
    out.write_text(base_card)
    capsys.readouterr()
    assert run_card(base, out, "--check") == 0 and "matches" in capsys.readouterr().out
    out.write_text(base_card + "x\n")
    assert run_card(base, out, "--check") == 1 and "differs" in capsys.readouterr().err
    assert out.read_text() == base_card + "x\n"  # --check never writes


def test_a_missing_input_stops(base, tmp_path, capsys):
    w = {**base, "table": tmp_path / "nothing.json"}
    capsys.readouterr()
    with pytest.raises(SystemExit):
        run_card(w, tmp_path / "card.md")
    err = capsys.readouterr().err
    assert err.startswith("STOP: ") and err.rstrip().endswith("nothing.json not found")


# ------------------------------------------------------------------ the three files must belong together


def test_control_a_clone_without_a_change_gives_the_same_card(base, base_card, tmp_path):
    w = clone(base, tmp_path)
    text = card_text(w, tmp_path)
    assert text.split("## 0. Summary")[1] == base_card.split("## 0. Summary")[1]


def sub(i, name="DS02"):
    return next(x for x in i["subsets"] if x["subset"] == name)


CASES = {
    "inspect schema": (lambda i, t, s: i.update(schema="inspect_ncmapss/2"), "the inspect file has schema"),
    "table schema": (lambda i, t, s: t.update(schema="table_p1b/2"), "the table file has schema"),
    "splits schema": (lambda i, t, s: s.update(schema="ncmapss_splits/2"), "the splits file has schema"),
    "other subset in splits": (lambda i, t, s: s.update(subset="DS03"), "the primary subset is DS02 in docs/table_p1b.json and DS03"),
    "subset not in the table": (lambda i, t, s: t.update(subsets=[]), "DS02 is not in both"),
    "error entry for the primary subset": (lambda i, t, s: sub(i).update(error={"kind": "x"}), "DS02 has an error entry"),
    "file name": (lambda i, t, s: s.update(file="other.h5"), "the file name of the primary subset differs"),
    "file name in the table": (lambda i, t, s: t["subsets"][0].update(file="other.h5"), "the file name of the primary subset differs"),
    "file checksum": (lambda i, t, s: s.update(sha256="0" * 64), "the file checksum of the primary subset differs"),
    "file checksum in the table": (lambda i, t, s: t["subsets"][0].update(sha256="0" * 64), "the file checksum of the primary subset differs"),
    "dev units in the splits": (lambda i, t, s: s.update(dev_units=[1, 2, 3]), "the dev units differ"),
    "dev units in the table": (lambda i, t, s: t["subsets"][0].update(dev_units=[1, 2, 3]), "the dev units differ"),
    "dev units in the inspect file": (lambda i, t, s: sub(i).update(dev_units=[1, 2, 3]), "the dev units differ"),
    "EVAL units": (lambda i, t, s: s.update(eval_units=[11]), "the EVAL units are not the test units"),
    "a unit missing from the inspect file": (lambda i, t, s: sub(i).update(units=[u for u in sub(i)["units"] if u["unit"] != 1]), "unit 1: Fc values or cycle count differ"),
    "a unit missing from the unit table": (lambda i, t, s: s["units"].pop(), "does not list each TRAIN, VAL, and EVAL unit once"),
    "a unit twice in the unit table": (lambda i, t, s: s["units"].append(copy.deepcopy(s["units"][0])), "does not list each TRAIN, VAL, and EVAL unit once"),
    "part of a unit": (lambda i, t, s: s["units"][0].update(part="eval"), "unit 1 is in the train list and has part eval"),
    "Fc of a unit": (lambda i, t, s: s["units"][0].update(fc_values=[9]), "unit 1: Fc values or cycle count differ"),
    "cycles of a unit": (lambda i, t, s: s["units"][0].update(n_cycles=99), "unit 1: Fc values or cycle count differ"),
    "theta name in the inspect components": (lambda i, t, s: sub(i)["theta_over_dev_cycles"]["components"][0].update(name="x"), "the theta component names differ"),
    "theta names in the inspect variables": (lambda i, t, s: sub(i)["var_names"]["T"].__setitem__(0, "x"), "the theta component names differ"),
    "theta name in the table": (lambda i, t, s: t["subsets"][0]["components"][0].update(name="x"), "the theta component names differ"),
    "varying flag": (lambda i, t, s: t["subsets"][0]["components"][0].update(varying=False), "fan_eff_mod: varying in one file and not in the other"),
    "variance": (lambda i, t, s: t["subsets"][0]["components"][0].update(variance_theta=t["subsets"][0]["components"][0]["variance_theta"] * 1.001),
                 "fan_eff_mod: Var(theta) is"),
    "varying list": (lambda i, t, s: t["subsets"][0].update(varying_components=[]), "the varying components differ"),
    "dev cycles": (lambda i, t, s: t["subsets"][0].update(n_dev_cycles=1), "the number of dev cycles differs"),
}  # fmt: skip


@pytest.mark.parametrize("name", list(CASES))
def test_files_that_do_not_belong_together_stop_the_script(base, tmp_path, capsys, name):
    mutate, fragment = CASES[name]
    w = clone(base, tmp_path, mutate)
    expect_stop(w, tmp_path, capsys, fragment)


def test_a_variance_difference_inside_the_tolerance_passes(base, tmp_path):
    def mutate(i, t, s):
        c = t["subsets"][0]["components"][0]
        c["variance_theta"] *= 1 + 1e-9

    assert run_card(clone(base, tmp_path, mutate), tmp_path / "card.md") == 0


def test_the_inspect_file_changed_after_the_table_was_made(base, tmp_path, capsys):
    w = clone(base, tmp_path, lambda i, t, s: i.update(note="changed"), rehash=False)
    expect_stop(w, tmp_path, capsys, "docs/table_p1b.json was made from another docs/inspect_ncmapss.json")


def test_the_inspect_file_changed_after_the_splits_were_made(base, tmp_path, capsys):
    def mutate(i, t, s):
        i["note"] = "changed"

    w = clone(base, tmp_path, mutate)  # rehash=True repairs both source hashes ...
    t = read_json(w["table"])
    s = read_json(w["splits"])
    s["source"]["inspect_json_sha256"] = "0" * 64  # ... then the splits file names another inspect file
    write_json(w["splits"], s)
    assert t["source"]["inspect_json_sha256"] == sha(w["insp"])
    expect_stop(w, tmp_path, capsys, "the splits file was made from another docs/inspect_ncmapss.json")


def test_the_table_changed_after_the_splits_were_made(base, tmp_path, capsys):
    w = clone(base, tmp_path, lambda i, t, s: t.update(note="changed"), rehash=True)
    s = read_json(w["splits"])
    s["source"]["table_p1b_json_sha256"] = "0" * 64
    write_json(w["splits"], s)
    expect_stop(w, tmp_path, capsys, "the splits file was made from another docs/table_p1b.json")


# ------------------------------------------------------------------ the real files (skipped when absent)

REAL = REAL_INSPECT.is_file() and REAL_TABLE.is_file() and REAL_SPLITS.is_file()


@pytest.mark.skipif(not (REAL and REAL_CARD.is_file()), reason="the real JSON files or the real card are absent")
def test_the_real_card_is_the_regenerated_card():
    assert card.main(["--check"]) == 0


@pytest.mark.skipif(not (REAL and REAL_CARD.is_file()), reason="the real JSON files or the real card are absent")
def test_g15_on_the_real_card():
    text, table, sp = REAL_CARD.read_text(), read_json(REAL_TABLE), read_json(REAL_SPLITS)
    s = summary(text)
    assert s["Primary subset"] == f"**{table['selected']}**"
    sel = next(x for x in table["subsets"] if x["subset"] == table["selected"])
    assert names_in(s["Varying θ components"]) == sel["varying_components"]
    assert ints_in(s["TRAIN units"]) == sp["train_units"]
    assert ints_in(s["VAL units"]) == sp["val_units"]
    assert ints_in(s["EVAL units (the official test units)"]) == sp["eval_units"]
    assert sp["val_units"] and set(sp["train_units"]) | set(sp["val_units"]) == set(sp["dev_units"])
