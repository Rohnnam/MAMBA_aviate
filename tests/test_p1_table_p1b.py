"""Tests of scripts/table_p1b.py (PLAN P1.15, Table P1-B) on small synthetic N-CMAPSS files.

Each synthetic subset has a known kind of theta:
  trend  theta is a function of the cycle number only      -> the residualizer removes it, ratio about 0
  w      theta is a function of the W summaries            -> ratio about 0
  fc     theta is a function of Fc                         -> ratio about 0
  noise  theta is independent noise from cycle to cycle    -> ratio about 0.7
  none   theta is zero                                     -> no varying component
  mixed  one component is a trend, one is noise            -> one component agrees, one does not
Every number in the JSON is compared with an independent pandas calculation.
"""

import importlib.util
import json
import math
import sys
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cks = load("ncmapss_checksums")
ins = load("inspect_ncmapss")
tb = load("table_p1b")
from audit.residualize import Residualizer, variance_ratio  # noqa: E402

T_VAR = ["fan_eff_mod", "fan_flow_mod", "LPC_eff_mod", "LPC_flow_mod", "HPC_eff_mod", "HPC_flow_mod",
         "HPT_eff_mod", "HPT_flow_mod", "LPT_eff_mod", "LPT_flow_mod"]  # fmt: skip
W_VAR = ["alt", "Mach", "TRA", "T2"]
XS_VAR = ["T24", "T30", "T48", "T50", "P15", "P2", "P21", "P24", "Ps30", "P40", "P50", "Nf", "Nc", "Wf"]
XV_VAR = ["T40", "P30", "P45", "W21", "W22", "W25", "W31", "W32", "W48", "W50", "SmFan", "SmLPC", "SmHPC", "phi"]
NAMES = {"DS02": "N-CMAPSS_DS02-006.h5", "DS03": "N-CMAPSS_DS03-012.h5", "DS01": "N-CMAPSS_DS01-005.h5", "DS04": "N-CMAPSS_DS04.h5",
         "DS05": "N-CMAPSS_DS05.h5", "DS06": "N-CMAPSS_DS06.h5", "DS07": "N-CMAPSS_DS07.h5", "DS08a": "N-CMAPSS_DS08a-009.h5"}  # fmt: skip
DEV = {1: (12, 1), 2: (12, 2), 3: (12, 3), 4: (12, 1)}  # unit -> (cycles, Fc)
TEST = {11: (5, 3), 14: (4, 1)}


def theta_of(kind, c, fc, w, rng):
    th = np.zeros(10)
    if kind == "trend":
        th[0], th[1] = -0.002 * c, -0.001 * c
    elif kind == "noise":
        th[0], th[1] = rng.normal(0, 1e-3, size=2)
        th[2] = rng.normal(0, 1e-5)  # variance about 1e-10: above 0 and below THETA_VAR_MIN, so this component does not vary
    elif kind == "w":
        th[0], th[1] = 1e-5 * w[:, 0].mean(), 1e-4 * w[:, 3].max()
    elif kind == "fc":
        th[0] = 0.01 * fc
    elif kind == "mixed":
        th[0], th[1] = -0.002 * c, rng.normal(0, 1e-3)
    elif kind == "none":
        pass
    else:
        raise AssertionError(kind)
    return th


def make_subset(path, kind, seed, fc_flip=False):
    rng = np.random.default_rng(seed)
    a_dev, w_dev, t_dev = [], [], []
    for u, (n_cyc, fc) in DEV.items():
        for c in range(1, n_cyc + 1):
            m = int(rng.integers(3, 6))
            w = rng.normal(size=(m, 4)) * [1000.0, 0.1, 5.0, 20.0] + [10000.0, 0.6, 50.0, 500.0]
            th = theta_of(kind, c, fc, w, rng)
            a_dev.append(np.column_stack([np.full(m, u), np.full(m, c), np.full(m, fc), np.ones(m)]))
            w_dev.append(w)
            t_dev.append(np.tile(th, (m, 1)))
    a_dev, w_dev, t_dev = np.vstack(a_dev), np.vstack(w_dev), np.vstack(t_dev)
    if fc_flip:
        a_dev[1, 2] = 99  # one row of the first cycle has another Fc
    a_test = []
    for u, (n_cyc, fc) in TEST.items():
        for c in range(1, n_cyc + 1):
            m = int(rng.integers(3, 6))
            a_test.append(np.column_stack([np.full(m, u), np.full(m, c), np.full(m, fc), np.ones(m)]))
    a_test = np.vstack(a_test)
    with h5py.File(path, "w") as f:
        f.create_dataset("A_dev", data=a_dev)
        f.create_dataset("A_test", data=a_test)
        f.create_dataset("A_var", data=np.array([b"unit", b"cycle", b"Fc", b"hs"]))
        f.create_dataset("T_dev", data=t_dev)
        f.create_dataset("T_test", data=rng.normal(size=(len(a_test), 10)))
        f.create_dataset("T_var", data=np.array([v.encode() for v in T_VAR]))
        f.create_dataset("W_dev", data=w_dev)
        f.create_dataset("W_test", data=rng.normal(size=(len(a_test), 4)))
        f.create_dataset("W_var", data=np.array([v.encode() for v in W_VAR]))
        f.create_dataset("X_s_dev", data=rng.normal(size=(len(a_dev), 14)))
        f.create_dataset("X_s_test", data=rng.normal(size=(len(a_test), 14)))
        f.create_dataset("X_s_var", data=np.array([v.encode() for v in XS_VAR]))
        f.create_dataset("X_v_dev", data=rng.normal(size=(len(a_dev), 14)))
        f.create_dataset("X_v_test", data=rng.normal(size=(len(a_test), 14)))
        f.create_dataset("X_v_var", data=np.array([v.encode() for v in XV_VAR]))
        f.create_dataset("Y_dev", data=rng.integers(0, 80, size=(len(a_dev), 1)))
        f.create_dataset("Y_test", data=rng.integers(0, 80, size=(len(a_test), 1)))
    return a_dev, w_dev, t_dev


def build_release(tmp_path, kinds, fc_flip=()):
    """A zip with one synthetic file for each subset in kinds, its checksum list, and the P1.6 JSON made by scripts/inspect_ncmapss.py."""
    src = tmp_path / "src" / "data_set"
    src.mkdir(parents=True)
    data = {}
    for i, (s, kind) in enumerate(kinds.items()):
        data[s] = make_subset(src / NAMES[s], kind, seed=20 + i, fc_flip=s in fc_flip)
    z = tmp_path / "data_set.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(zipfile.ZipInfo("data_set/"), b"")
        for s in kinds:
            zf.write(src / NAMES[s], f"data_set/{NAMES[s]}")
        zf.writestr("data_set/Run_to_Failure.pdf", b"%PDF")
    lst = tmp_path / "ncmapss.sha256"
    assert cks.main(["write", "--zip", str(z), "--out", str(lst)]) == 0
    p16 = tmp_path / "inspect_ncmapss.json"
    assert ins.main(["--zip", str(z), "--list", str(lst), "--raw-dir", str(tmp_path / "raw_p16"), "--out", str(p16), "--drop-extracted"]) == 0
    raw = tmp_path / "raw"
    raw.mkdir()
    return {"zip": z, "list": lst, "p16": p16, "raw": raw, "out": tmp_path / "out" / "table_p1b.json", "data": data, "src": src}


def run(rel, *extra):
    argv = ["run", "--zip", str(rel["zip"]), "--list", str(rel["list"]), "--raw-dir", str(rel["raw"]), "--inspect", str(rel["p16"]), "--out", str(rel["out"])]
    return tb.main(argv + list(extra))


def result(rel):
    return json.loads(rel["out"].read_text())


def entry(rel, name):
    return next(s for s in result(rel)["subsets"] if s["subset"] == name)


def ratios(rel, name):
    return {c["name"]: c["ratio"] for c in entry(rel, name)["components"] if c["varying"]}


def with_constants(monkeypatch, **changes):
    base = tb.constants()
    base.update(changes)
    monkeypatch.setattr(tb, "constants", lambda: base)


# ------------------------------------------------------------------ one row per cycle: independent pandas calculation


def pandas_cycle_table(data):
    a, w, t = data
    df = pd.DataFrame({"unit": a[:, 0].astype(int), "cycle": a[:, 1].astype(int), "fc": a[:, 2].astype(int),
                       "alt": w[:, 0], "mach": w[:, 1], "tra": w[:, 2], "t2": w[:, 3]})  # fmt: skip
    for j in range(10):
        df[f"th{j}"] = t[:, j]
    g = df.groupby(["unit", "cycle"], sort=True)
    out = pd.DataFrame({"fc": g["fc"].first(), "alt_mean": g["alt"].mean(), "alt_max": g["alt"].max(), "mach_mean": g["mach"].mean(),
                        "tra_mean": g["tra"].mean(), "t2_mean": g["t2"].mean(), "t2_max": g["t2"].max()})  # fmt: skip
    for j in range(10):
        out[f"th{j}"] = g[f"th{j}"].mean()
    return out.reset_index()


def test_the_cycle_table_matches_pandas(tmp_path):
    rel = build_release(tmp_path, {"DS02": "w"})
    names, a, t, w = tb.read_dev(rel["src"] / NAMES["DS02"])
    spec = tb.summary_spec(tb.constants()["W_SUMMARIES"], names["W"])
    tab = tb.cycle_table(a, t, w, spec)
    ref = pandas_cycle_table(rel["data"]["DS02"])
    assert list(tab["unit"]) == list(ref["unit"]) and list(tab["c"]) == list(ref["cycle"].astype(float))
    assert list(tab["fc"]) == list(ref["fc"])
    for k, s in enumerate(tb.constants()["W_SUMMARIES"]):
        np.testing.assert_allclose(tab["wsum"][:, k], ref[s].to_numpy(), rtol=1e-12)
    for j in range(10):
        np.testing.assert_allclose(tab["theta"][:, j], ref[f"th{j}"].to_numpy(), rtol=1e-12, atol=1e-15)


def test_the_ratio_equals_a_direct_residualizer_call_on_the_pandas_table(tmp_path):
    rel = build_release(tmp_path, {"DS02": "mixed"})
    assert run(rel) == 0
    ref = pandas_cycle_table(rel["data"]["DS02"])
    th = ref[["th0", "th1"]].to_numpy()
    wsum = ref[tb.constants()["W_SUMMARIES"]].to_numpy()
    rz = Residualizer().fit(th, ref["cycle"].to_numpy(float), ref["fc"].to_numpy(), wsum, ref["unit"].to_numpy(), sorted(set(ref["unit"])))
    expect = variance_ratio(th, rz.residual(th, ref["cycle"].to_numpy(float), ref["fc"].to_numpy(), wsum))
    got = ratios(rel, "DS02")
    assert list(got) == ["fan_eff_mod", "fan_flow_mod"]
    np.testing.assert_allclose([got["fan_eff_mod"], got["fan_flow_mod"]], expect, rtol=1e-9, atol=1e-20)  # the trend component is rounding noise, about 1e-30


def test_a_component_with_a_variance_below_the_limit_does_not_vary(tmp_path):
    rel = build_release(tmp_path, {"DS02": "noise"})
    assert run(rel) == 0
    c = entry(rel, "DS02")["components"][2]
    assert 0 < c["variance_theta"] < 1e-8 and c["varying"] is False and c["ratio"] is None
    assert entry(rel, "DS02")["varying_components"] == ["fan_eff_mod", "fan_flow_mod"]


def test_variances_in_the_json_are_the_population_variance_of_the_cycle_means(tmp_path):
    rel = build_release(tmp_path, {"DS02": "noise"})
    assert run(rel) == 0
    ref = pandas_cycle_table(rel["data"]["DS02"])
    for j in (0, 1):
        c = entry(rel, "DS02")["components"][j]
        assert c["variance_theta"] == pytest.approx(ref[f"th{j}"].to_numpy().var(), rel=1e-12)
        assert c["variance_theta_tilde"] == pytest.approx(c["ratio"] * c["variance_theta"], rel=1e-12)


@pytest.mark.parametrize("kind, low, high", [("trend", 0, 1e-8), ("w", 0, 1e-8), ("fc", 0, 1e-8), ("noise", 0.4, 0.95)])
def test_ratio_of_each_kind_of_theta(tmp_path, monkeypatch, kind, low, high):
    rel = build_release(tmp_path, {"DS02": kind})
    with_constants(monkeypatch, SUBSET_ORDER=["DS02"])  # a subset that does not agree sends the walk on. This zip has only DS02
    assert run(rel) == 0
    r = ratios(rel, "DS02")
    assert r and all(low <= v <= high for v in r.values()), r


def test_a_subset_with_no_varying_component_does_not_agree(tmp_path):
    rel = build_release(tmp_path, {"DS02": "none", "DS03": "noise"})
    assert run(rel) == 0
    e = entry(rel, "DS02")
    assert e["varying_components"] == [] and e["agrees"] is False and all(c["ratio"] is None for c in e["components"])
    assert result(rel)["selected"] == "DS03"


# ------------------------------------------------------------------ the walk (Table P1-B steps 3 and 4)


def test_the_first_subset_that_agrees_is_selected_and_the_later_ones_are_not_read(tmp_path):
    rel = build_release(tmp_path, {"DS02": "trend", "DS03": "w", "DS01": "noise", "DS04": "noise", "DS05": "noise"})
    assert run(rel) == 0
    r = result(rel)
    assert [s["subset"] for s in r["subsets"]] == ["DS02", "DS03", "DS01"]
    assert [s["agrees"] for s in r["subsets"]] == [False, False, True]
    assert r["selected"] == "DS01" and r["rule"] == "step 3" and r["note"] == ""
    assert r["not_evaluated"] == ["DS04", "DS05", "DS06", "DS07", "DS08"]
    unpacked = sorted(p.name for p in (rel["raw"] / "data_set").iterdir())
    assert unpacked == sorted([NAMES["DS02"], NAMES["DS03"], NAMES["DS01"]])  # DS04 and DS05 were never unpacked


def test_a_subset_of_the_order_that_is_not_in_the_release_stops(tmp_path, capsys):
    rel = build_release(tmp_path, {"DS01": "noise", "DS03": "noise"})  # SUBSET_ORDER starts with DS02. The walk does not skip it
    with pytest.raises(SystemExit):
        run(rel)
    assert "DS02 is not in" in capsys.readouterr().err
    assert not rel["out"].exists()


def test_the_first_agreeing_subset_wins_even_if_later_ones_agree_too(tmp_path):
    rel = build_release(tmp_path, {"DS02": "noise", "DS03": "noise"})
    assert run(rel) == 0
    assert result(rel)["selected"] == "DS02" and [s["subset"] for s in result(rel)["subsets"]] == ["DS02"]
    assert not (rel["raw"] / "data_set" / NAMES["DS03"]).exists()


def test_one_agreeing_component_is_enough(tmp_path):
    rel = build_release(tmp_path, {"DS02": "mixed"})
    assert run(rel) == 0
    r = ratios(rel, "DS02")
    assert r["fan_eff_mod"] < 1e-8 < 0.4 < r["fan_flow_mod"]
    assert result(rel)["selected"] == "DS02"


def test_step_4_selects_ds02_and_records_low_theta_tilde_variance(tmp_path, monkeypatch):
    rel = build_release(tmp_path, {"DS02": "trend", "DS03": "w"})
    with_constants(monkeypatch, SUBSET_ORDER=["DS02", "DS03"])
    assert run(rel) == 0
    r = result(rel)
    assert r["selected"] == "DS02" and r["rule"] == "step 4" and r["note"] == "low theta_tilde variance"
    assert [s["subset"] for s in r["subsets"]] == ["DS02", "DS03"] and r["not_evaluated"] == []


def test_step_4_selects_ds02_when_a_later_subset_is_the_last_one_read(tmp_path, monkeypatch):
    rel = build_release(tmp_path, {"DS03": "trend", "DS02": "fc"})
    with_constants(monkeypatch, SUBSET_ORDER=["DS03", "DS02"])  # the fallback is DS02 even when DS03 comes first
    assert run(rel) == 0
    assert result(rel)["selected"] == "DS02" and result(rel)["rule"] == "step 4"


def test_the_ds08_entry_stops_the_run_and_writes_nothing(tmp_path, capsys):
    kinds = {s: "trend" for s in ("DS02", "DS03", "DS01", "DS04", "DS05", "DS06", "DS07")}
    kinds["DS08a"] = "noise"
    rel = build_release(tmp_path, kinds)
    with pytest.raises(SystemExit):
        run(rel, "--drop-extracted")
    err = capsys.readouterr().err
    assert "reached the DS08 entry" in err and "Ask the user" in err
    assert not rel["out"].exists()


def test_the_ratio_limit_is_inclusive(tmp_path, monkeypatch):
    rel = build_release(tmp_path, {"DS02": "noise"})
    with_constants(monkeypatch, SUBSET_ORDER=["DS02"])
    assert run(rel) == 0
    r = max(ratios(rel, "DS02").values())
    with_constants(monkeypatch, SUBSET_ORDER=["DS02"], THETA_VAR_RATIO_MIN=r)
    assert run(rel) == 0 and result(rel)["rule"] == "step 3"
    with_constants(monkeypatch, SUBSET_ORDER=["DS02"], THETA_VAR_RATIO_MIN=math.nextafter(r, 1.0))
    assert run(rel) == 0 and result(rel)["rule"] == "step 4"


def test_a_variance_limit_that_differs_from_the_p16_json_stops(tmp_path, monkeypatch, capsys):
    rel = build_release(tmp_path, {"DS02": "noise"})
    with_constants(monkeypatch, SUBSET_ORDER=["DS02"], THETA_VAR_MIN=1e-3)
    with pytest.raises(SystemExit):
        run(rel)
    assert "THETA_VAR_MIN in the P1.6 JSON differs" in capsys.readouterr().err


# ------------------------------------------------------------------ what the script reads and what it keeps


def test_the_script_reads_only_dev_arrays_and_variable_names(tmp_path, monkeypatch):
    rel = build_release(tmp_path, {"DS02": "noise"})
    seen = set()
    orig = h5py.Dataset.__getitem__

    def spy(self, args, new_dtype=None):
        seen.add(self.name)
        return orig(self, args) if new_dtype is None else orig(self, args, new_dtype)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", spy)
    assert run(rel) == 0
    assert seen == {"/A_dev", "/W_dev", "/T_dev", "/A_var", "/W_var", "/T_var"}, seen


def test_the_json_is_strict_and_the_same_on_a_second_run(tmp_path):
    rel = build_release(tmp_path, {"DS02": "mixed"})
    assert run(rel) == 0
    first = rel["out"].read_bytes()
    json.loads(first, parse_constant=lambda c: pytest.fail(f"non-strict JSON constant {c}"))
    assert run(rel) == 0
    assert rel["out"].read_bytes() == first


def test_the_json_records_the_inputs(tmp_path):
    rel = build_release(tmp_path, {"DS02": "mixed"})
    assert run(rel) == 0
    r = result(rel)
    import hashlib

    assert r["residualizer"]["sha256"] == hashlib.sha256((ROOT / "audit" / "residualize.py").read_bytes()).hexdigest()
    assert r["source"]["inspect_json_sha256"] == hashlib.sha256(rel["p16"].read_bytes()).hexdigest()
    assert r["source"]["checksum_list_sha256"] == hashlib.sha256(rel["list"].read_bytes()).hexdigest()
    assert r["constants"]["SUBSET_ORDER"][0] == "DS02" and r["task"] == "P1.15"
    e = entry(rel, "DS02")
    assert e["dev_units"] == [1, 2, 3, 4] and e["dev_fc_values"] == [1, 2, 3] and e["n_dev_cycles"] == 48
    assert e["n_design_columns"] == 1 + 4 + 2 + 6 and e["n_fit_rows"] == 48
    assert e["sha256"] == cks.read_list(rel["list"])["data_set/" + NAMES["DS02"]]


def test_drop_extracted_removes_only_what_this_run_unpacked(tmp_path):
    rel = build_release(tmp_path, {"DS02": "trend", "DS03": "noise"})
    assert cks.main(["extract", "--zip", str(rel["zip"]), "--list", str(rel["list"]), "--dir", str(rel["raw"]), "data_set/" + NAMES["DS02"]]) == 0
    assert run(rel, "--drop-extracted") == 0
    assert (rel["raw"] / "data_set" / NAMES["DS02"]).exists()
    assert not (rel["raw"] / "data_set" / NAMES["DS03"]).exists()


def test_without_the_flag_the_unpacked_files_stay(tmp_path):
    rel = build_release(tmp_path, {"DS02": "trend", "DS03": "noise"})
    assert run(rel) == 0
    assert (rel["raw"] / "data_set" / NAMES["DS03"]).exists()


def test_the_file_is_removed_even_when_the_read_stops_the_run(tmp_path):
    rel = build_release(tmp_path, {"DS02": "noise"}, fc_flip=("DS02",))
    with pytest.raises(SystemExit):
        run(rel, "--drop-extracted")
    assert not (rel["raw"] / "data_set" / NAMES["DS02"]).exists()


def test_a_file_that_differs_from_the_list_stops_the_run(tmp_path, capsys):
    rel = build_release(tmp_path, {"DS02": "noise"})
    d = rel["raw"] / "data_set"
    d.mkdir()
    (d / NAMES["DS02"]).write_bytes(b"not the right file")
    capsys.readouterr()  # drop the output of build_release (it ran scripts/inspect_ncmapss.py)
    with pytest.raises(SystemExit):
        run(rel, "--drop-extracted")
    seen = capsys.readouterr()
    assert "differs from" in seen.err and "It was not touched." in seen.err  # the temp path holds the test name, so test more than one word
    assert "reading" not in seen.out
    assert (d / NAMES["DS02"]).read_bytes() == b"not the right file"
    assert not rel["out"].exists()


def test_a_missing_file_without_a_zip_stops_the_run(tmp_path, capsys):
    rel = build_release(tmp_path, {"DS02": "noise"})
    with pytest.raises(SystemExit):
        tb.main(["run", "--list", str(rel["list"]), "--raw-dir", str(rel["raw"]), "--inspect", str(rel["p16"]), "--out", str(rel["out"])])
    assert "--zip was not given" in capsys.readouterr().err


# ------------------------------------------------------------------ stops


def test_fc_that_changes_inside_a_cycle_stops(tmp_path, capsys):
    rel = build_release(tmp_path, {"DS02": "noise"}, fc_flip=("DS02",))
    with pytest.raises(SystemExit):
        run(rel)
    assert "Fc changes inside a cycle" in capsys.readouterr().err


def test_a_variance_that_differs_from_the_p16_json_stops_and_names_the_component(tmp_path, capsys):
    rel = build_release(tmp_path, {"DS02": "noise"})
    j = json.loads(rel["p16"].read_text())
    j["subsets"][0]["theta_over_dev_cycles"]["components"][1]["variance"] *= 1.01
    rel["p16"].write_text(json.dumps(j))
    with pytest.raises(SystemExit):
        run(rel)
    err = capsys.readouterr().err
    assert "variance of fan_flow_mod" in err and "P1.6 JSON" in err


def test_a_different_varying_list_in_the_p16_json_stops(tmp_path, capsys):
    rel = build_release(tmp_path, {"DS02": "noise"})
    j = json.loads(rel["p16"].read_text())
    j["subsets"][0]["varying_components"] = ["fan_eff_mod"]
    rel["p16"].write_text(json.dumps(j))
    with pytest.raises(SystemExit):
        run(rel)
    assert "varying components differ" in capsys.readouterr().err


def test_a_different_cycle_count_in_the_p16_json_stops(tmp_path, capsys):
    rel = build_release(tmp_path, {"DS02": "noise"})
    j = json.loads(rel["p16"].read_text())
    j["subsets"][0]["n_dev_cycles"] += 1
    rel["p16"].write_text(json.dumps(j))
    with pytest.raises(SystemExit):
        run(rel)
    assert "dev cycles here" in capsys.readouterr().err


def test_different_dev_units_in_the_p16_json_stop(tmp_path, capsys):
    rel = build_release(tmp_path, {"DS02": "noise"})
    j = json.loads(rel["p16"].read_text())
    j["subsets"][0]["dev_units"] = [1, 2, 3, 5]
    rel["p16"].write_text(json.dumps(j))
    with pytest.raises(SystemExit):
        run(rel)
    assert "dev units differ" in capsys.readouterr().err


@pytest.mark.parametrize("key, names", [("T", ["x"] + T_VAR[1:]), ("W", ["alt", "Mach", "TRA", "T3"])])
def test_different_variable_names_in_the_p16_json_stop(tmp_path, capsys, key, names):
    rel = build_release(tmp_path, {"DS02": "noise"})
    j = json.loads(rel["p16"].read_text())
    j["subsets"][0]["var_names"][key] = names
    rel["p16"].write_text(json.dumps(j))
    with pytest.raises(SystemExit):
        run(rel)
    assert "variable names differ" in capsys.readouterr().err


def test_an_error_entry_in_the_p16_json_stops(tmp_path, capsys):
    rel = build_release(tmp_path, {"DS02": "noise"})
    j = json.loads(rel["p16"].read_text())
    j["subsets"][0] = {"subset": "DS02", "file": j["subsets"][0]["file"], "sha256": "0" * 64, "bytes": 1, "error": {"kind": "x"}}
    rel["p16"].write_text(json.dumps(j))
    with pytest.raises(SystemExit):
        run(rel)
    assert "error entry" in capsys.readouterr().err


def test_a_w_summary_that_does_not_match_the_w_names_stops(capsys):
    with pytest.raises(SystemExit):
        tb.summary_spec(["alt_mean", "foo_max"], W_VAR)
    assert "foo_max" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        tb.summary_spec(["alt_median"], W_VAR)


def test_w_summary_names_are_matched_in_lower_case():
    assert tb.summary_spec(["mach_mean", "t2_max", "tra_mean"], W_VAR) == [("mach_mean", 1, "mean"), ("t2_max", 3, "max"), ("tra_mean", 2, "mean")]


def test_a_nan_in_w_stops(tmp_path, capsys):
    rel = build_release(tmp_path, {"DS02": "noise"})
    with h5py.File(rel["src"] / NAMES["DS02"], "r+") as f:
        w = f["W_dev"][()]
        w[0, 0] = np.nan
        f["W_dev"][...] = w
    with pytest.raises(SystemExit):
        tb.read_dev(rel["src"] / NAMES["DS02"])
    assert "not finite" in capsys.readouterr().err


def test_a_w_dev_with_the_wrong_number_of_rows_stops(tmp_path, capsys):
    rel = build_release(tmp_path, {"DS02": "noise"})
    p = rel["src"] / NAMES["DS02"]
    with h5py.File(p, "r+") as f:
        w = f["W_dev"][()][:-1]
        del f["W_dev"]
        f.create_dataset("W_dev", data=w)
    with pytest.raises(SystemExit):
        tb.read_dev(p)
    assert "W_dev has shape" in capsys.readouterr().err


def test_a_changed_a_var_stops(tmp_path, capsys):
    rel = build_release(tmp_path, {"DS02": "noise"})
    p = rel["src"] / NAMES["DS02"]
    with h5py.File(p, "r+") as f:
        del f["A_var"]
        f.create_dataset("A_var", data=np.array([b"unit", b"cycle", b"hs", b"Fc"]))
    with pytest.raises(SystemExit):
        tb.read_dev(p)
    assert "A_var" in capsys.readouterr().err


def test_a_file_that_hdf5_cannot_open_stops(tmp_path, capsys):
    p = tmp_path / "x.h5"
    p.write_bytes(b"not hdf5")
    with pytest.raises(SystemExit):
        tb.read_dev(p)
    assert "HDF5 cannot open" in capsys.readouterr().err


def test_usage_error_without_a_command(capsys):
    with pytest.raises(SystemExit):
        tb.main([])
    assert "usage" in capsys.readouterr().err


# ------------------------------------------------------------------ the decision record


def p16_entry(subset, dev, test):
    """dev, test: {unit: (n_cycles, [Fc values])}"""
    units = [{"unit": u, "split": "dev", "fc_values": f, "n_cycles": n} for u, (n, f) in dev.items()]
    units += [{"unit": u, "split": "test", "fc_values": f, "n_cycles": n} for u, (n, f) in test.items()]
    return {"subset": subset, "units": units}


def comp(name, ratio, varying=True):
    return {"name": name, "variance_theta": 1e-5 if varying else 0.0, "varying": varying, "variance_theta_tilde": None if ratio is None else ratio * 1e-5,
            "ratio": ratio, "agrees": None if ratio is None else ratio >= 0.05}  # fmt: skip


def table_with(selected, rule, subsets, not_evaluated=()):
    return {"constants": {"THETA_VAR_MIN": 1e-8, "THETA_VAR_RATIO_MIN": 0.05, "SUBSET_ORDER": ["DS02", "DS03", "DS01", "DS04", "DS05", "DS06", "DS07", "DS08"]},
            "subsets": subsets, "selected": selected, "rule": rule, "note": "" if rule == "step 3" else "low theta_tilde variance",
            "not_evaluated": list(not_evaluated)}  # fmt: skip


def sub(name, ratios, n=100):
    comps = [comp(f"c{i}", r) for i, r in enumerate(ratios)]
    return {"subset": name, "n_dev_cycles": n, "components": comps, "varying_components": [c["name"] for c in comps],
            "agrees": any(r >= 0.05 for r in ratios)}  # fmt: skip


P16_DS02 = {"subsets": [p16_entry("DS02", {2: (75, [3]), 5: (89, [3])}, {11: (59, [3]), 14: (76, [1]), 15: (67, [2])})]}
P16_DS01 = {"subsets": [p16_entry("DS01", {1: (100, [1]), 2: (75, [3])}, {7: (90, [1]), 8: (89, [2])}),
                        p16_entry("DS02", {2: (75, [3])}, {11: (59, [3])})]}  # fmt: skip


def test_the_decision_record_for_step_3_with_ds02():
    table = table_with("DS02", "step 3", [sub("DS02", [0.2, 0.012])], not_evaluated=["DS03", "DS01"])
    text = tb.decision_text(table, P16_DS02, 8, "abc1234")
    assert text.startswith("\n## DEC-08\nPhase/task: P1.15\nRule: Table P1-B\nInputs: ")
    assert "THETA_VAR_RATIO_MIN 0.05" in text and "DS02 has 2 varying components and 100 dev cycles. Ratios: c0 0.2, c1 0.012. At least one ratio is >= the limit." in text
    assert "Result: Primary N-CMAPSS subset: DS02 (Table P1-B step 3)." in text
    assert "The subsets after DS02 in SUBSET_ORDER were not read: DS03, DS01." in text
    assert "Script: `scripts/table_p1b.py` and `docs/table_p1b.json` (commit: abc1234)." in text
    assert "Low" not in text


def test_the_decision_record_says_what_the_residualizer_cannot_do_when_fc_is_missing_from_dev():
    table = table_with("DS02", "step 3", [sub("DS02", [0.2])])
    text = tb.decision_text(table, P16_DS02, 8, "abc1234")
    assert "The dev units have Fc values [3]. The EVAL units have Fc values [1, 2, 3]." in text
    assert "143 of 202 EVAL cycles have an Fc that is not in the dev units." in text  # 76 + 67 of 59 + 76 + 67
    assert "stops with an error for such a cycle. This is not decided here." in text


def test_the_decision_record_has_no_fc_sentence_when_dev_covers_the_eval_fc_values():
    p16 = {"subsets": [p16_entry("DS03", {1: (72, [1]), 2: (73, [2]), 6: (63, [3])}, {10: (66, [3]), 12: (93, [1]), 15: (67, [2])})]}
    table = table_with("DS03", "step 3", [sub("DS03", [0.3])])
    text = tb.decision_text(table, p16, 9, "abc1234")
    assert "Fc" not in text.split("Notes:")[1]


def test_the_decision_record_for_a_later_subset_lists_the_earlier_ones_that_failed():
    table = table_with("DS01", "step 3", [sub("DS02", [0.001, 0.0004]), sub("DS03", [0.0]), sub("DS01", [0.4])], not_evaluated=["DS04", "DS05", "DS06", "DS07", "DS08"])
    text = tb.decision_text(table, P16_DS01, 10, "f00d")
    assert "DS02 has 2 varying components and 100 dev cycles. Ratios: c0 0.001, c1 0.0004. No ratio is >= the limit." in text
    assert "DS03 has 1 varying components" in text and "DS01 has 1 varying components" in text
    assert "Result: Primary N-CMAPSS subset: DS01 (Table P1-B step 3)." in text
    assert "were not read: DS04, DS05, DS06, DS07, DS08." in text


def test_the_decision_record_for_a_subset_without_a_varying_component():
    s = {"subset": "DS02", "n_dev_cycles": 7, "components": [comp("c0", None, varying=False)], "varying_components": [], "agrees": False}
    table = table_with("DS03", "step 3", [s, sub("DS03", [0.3])])
    text = tb.decision_text(table, {"subsets": [p16_entry("DS03", {1: (5, [1])}, {2: (4, [1])})]}, 8, "abc")
    assert "DS02 has no varying component. 7 dev cycles." in text


def test_the_decision_record_for_step_4():
    table = table_with("DS02", "step 4", [sub("DS02", [0.01]), sub("DS03", [0.02])])
    text = tb.decision_text(table, P16_DS02, 8, "abc1234")
    assert "Result: Primary N-CMAPSS subset: DS02 (Table P1-B step 4). Low θ̃ variance." in text
    assert "No subset agrees with step 3." in text and "were not read" not in text


def test_the_decision_record_for_the_last_entry():
    table = table_with("DS07", "step 3", [sub("DS07", [0.3])], not_evaluated=[])
    p16 = {"subsets": [p16_entry("DS07", {1: (5, [1])}, {2: (4, [1])})]}
    assert "DS07 is the last entry of SUBSET_ORDER." in tb.decision_text(table, p16, 8, "abc")


def test_the_decide_command_appends_the_next_number_and_refuses_a_second_record(tmp_path, capsys):
    rel = build_release(tmp_path, {"DS02": "noise"})
    assert run(rel) == 0
    dec = tmp_path / "decisions.md"
    dec.write_text("# Decisions\n\n## DEC-06\nPhase/task: P1.3\n\n## DEC-07\nPhase/task: P1.6\n")
    args = ["decide", "--commit", "abc1234", "--table", str(rel["out"]), "--inspect", str(rel["p16"]), "--decisions", str(dec)]
    assert tb.main(args) == 0
    assert capsys.readouterr().out.strip().endswith("DEC-08")
    text = dec.read_text()
    assert text.startswith("# Decisions\n\n## DEC-06\nPhase/task: P1.3\n\n## DEC-07\nPhase/task: P1.6\n\n## DEC-08\nPhase/task: P1.15\n")
    assert "Primary N-CMAPSS subset: DS02 (Table P1-B step 3)." in text
    with pytest.raises(SystemExit):
        tb.main(args)
    assert dec.read_text() == text


def test_the_decide_command_works_on_a_file_without_records(tmp_path):
    rel = build_release(tmp_path, {"DS02": "noise"})
    assert run(rel) == 0
    dec = tmp_path / "decisions.md"
    dec.write_text("# Decisions\n")
    assert tb.main(["decide", "--commit", "x", "--table", str(rel["out"]), "--inspect", str(rel["p16"]), "--decisions", str(dec)]) == 0
    assert "## DEC-01\nPhase/task: P1.15\n" in dec.read_text()


def test_the_decision_record_from_a_real_run_names_dev_and_eval_fc(tmp_path):
    rel = build_release(tmp_path, {"DS02": "noise"})  # dev Fc [1, 2, 3], EVAL Fc [1, 3]: nothing is missing
    assert run(rel) == 0
    dec = tmp_path / "decisions.md"
    dec.write_text("")
    tb.main(["decide", "--commit", "x", "--table", str(rel["out"]), "--inspect", str(rel["p16"]), "--decisions", str(dec)])
    assert "Fc values" not in dec.read_text()
