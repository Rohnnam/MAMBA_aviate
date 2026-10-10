"""Tests of scripts/inspect_ncmapss.py (PLAN P1.6) on small synthetic N-CMAPSS files.

The synthetic files have the layout of the real file N-CMAPSS_DS02-006.h5 (keys, dtypes, variable names, A columns
unit, cycle, Fc, hs). Every number in the JSON is compared with an independent pandas calculation.
"""

import hashlib
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cks = load("ncmapss_checksums")
ins = load("inspect_ncmapss")

T_VAR = ["fan_eff_mod", "fan_flow_mod", "LPC_eff_mod", "LPC_flow_mod", "HPC_eff_mod", "HPC_flow_mod",
         "HPT_eff_mod", "HPT_flow_mod", "LPT_eff_mod", "LPT_flow_mod"]  # fmt: skip
W_VAR = ["alt", "Mach", "TRA", "T2"]
XS_VAR = ["T24", "T30", "T48", "T50", "P15", "P2", "P21", "P24", "Ps30", "P40", "P50", "Nf", "Nc", "Wf"]
XV_VAR = ["T40", "P30", "P45", "W21", "W22", "W25", "W31", "W32", "W48", "W50", "SmFan", "SmLPC", "SmHPC", "phi"]
THETA_VAR_MIN = 1e-8

DEV = {2: (5, 3), 5: (4, 3), 10: (6, 3)}  # unit -> (cycles, Fc)
TEST = {11: (3, 1), 14: (2, 2)}


def a_block(units, rng):
    rows = []
    for u, (n_cyc, fc) in units.items():
        for c in range(1, n_cyc + 1):
            for _ in range(int(rng.integers(3, 7))):
                rows.append([u, c, fc, 1.0])
    return np.array(rows, dtype=float)


def make_h5(path, seed):
    rng = np.random.default_rng(seed)
    a_dev, a_test = a_block(DEV, rng), a_block(TEST, rng)
    # theta: constant within a cycle. Column 0 varies a lot, column 1 is constant, column 2 varies by 1e-5 (variance 1e-10 ...)
    cyc_key = {}
    t_dev = np.zeros((len(a_dev), 10))
    for i, (u, c, _, _) in enumerate(a_dev):
        k = (int(u), int(c))
        if k not in cyc_key:
            cyc_key[k] = np.concatenate([[rng.normal()], [0.5], [1e-5 * rng.normal()], [3e-3 * rng.normal()], rng.normal(size=6)])
        t_dev[i] = cyc_key[k]
    t_dev[0, 3] += 0.25  # one row off its cycle mean, so the deviation entry is not zero
    t_test = rng.normal(size=(len(a_test), 10))
    with h5py.File(path, "w") as f:
        f.create_dataset("A_dev", data=a_dev)
        f.create_dataset("A_test", data=a_test)
        f.create_dataset("A_var", data=np.array([b"unit", b"cycle", b"Fc", b"hs"]))
        f.create_dataset("T_dev", data=t_dev)
        f.create_dataset("T_test", data=t_test)
        f.create_dataset("T_var", data=np.array([v.encode() for v in T_VAR]))
        f.create_dataset("W_dev", data=rng.normal(size=(len(a_dev), 4)))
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
    return a_dev, t_dev


@pytest.fixture
def release(tmp_path):
    """A zip with DS02, DS01, DS08a (names as in the real release), the checksum list, and an empty raw dir."""
    src = tmp_path / "src" / "data_set"
    src.mkdir(parents=True)
    names = {"DS02": "N-CMAPSS_DS02-006.h5", "DS01": "N-CMAPSS_DS01-005.h5", "DS08a": "N-CMAPSS_DS08a-009.h5"}
    data = {}
    for i, (s, n) in enumerate(names.items()):
        data[s] = make_h5(src / n, seed=10 + i)
    z = tmp_path / "data_set.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(zipfile.ZipInfo("data_set/"), b"")
        for n in sorted(names.values(), reverse=True):  # not in sorted order on purpose
            zf.write(src / n, f"data_set/{n}")
        zf.writestr("data_set/Run_to_Failure.pdf", b"%PDF")
    lst = tmp_path / "ncmapss.sha256"
    assert cks.main(["write", "--zip", str(z), "--out", str(lst)]) == 0
    raw = tmp_path / "raw"
    raw.mkdir()
    return {"zip": z, "list": lst, "raw": raw, "out": tmp_path / "out" / "inspect.json", "data": data, "names": names, "src": src}


def run(rel, *extra, subsets=None):
    argv = ["--zip", str(rel["zip"]), "--list", str(rel["list"]), "--raw-dir", str(rel["raw"]), "--out", str(rel["out"])]
    if subsets:
        argv += ["--subsets", subsets]
    return ins.main(argv + list(extra))


def result(rel):
    return json.loads(rel["out"].read_text())


def subset(rel, name):
    return next(s for s in result(rel)["subsets"] if s["subset"] == name)


# ------------------------------------------------------------------ content


def test_run_writes_json_for_all_subsets_in_plan_order(release):
    assert run(release, "--drop-extracted") == 0
    out = result(release)
    assert [s["subset"] for s in out["subsets"]] == ["DS02", "DS01", "DS08a"]  # SUBSET_ORDER: DS02, DS03, DS01, ..., DS08
    assert out["schema"] == "inspect_ncmapss/1" and out["task"] == "P1.6"
    assert out["constants"]["THETA_VAR_MIN"] == THETA_VAR_MIN
    assert out["constants"]["SUBSET_ORDER"][:3] == ["DS02", "DS03", "DS01"]


def test_variable_names_and_shapes_are_as_in_the_file(release):
    run(release, "--drop-extracted")
    s = subset(release, "DS02")
    assert s["var_names"] == {"W": W_VAR, "X_s": XS_VAR, "X_v": XV_VAR, "T": T_VAR, "A": ["unit", "cycle", "Fc", "hs"]}
    a_dev, _ = release["data"]["DS02"]
    assert s["arrays"]["A_dev"] == {"shape": [len(a_dev), 4], "dtype": "float64"}
    assert s["arrays"]["Y_dev"]["dtype"] == "int64"
    assert s["arrays"]["T_var"]["shape"] == [10]


def test_unit_ids_flight_classes_and_cycle_counts(release):
    run(release, "--drop-extracted")
    s = subset(release, "DS02")
    assert s["dev_units"] == [2, 5, 10] and s["test_units"] == [11, 14]
    by_unit = {u["unit"]: u for u in s["units"]}
    for u, (n_cyc, fc) in {**DEV, **TEST}.items():
        assert by_unit[u]["n_cycles"] == n_cyc
        assert by_unit[u]["fc_values"] == [fc]
        assert by_unit[u]["split"] == ("dev" if u in DEV else "test")
        assert by_unit[u]["cycle_min"] == 1 and by_unit[u]["cycle_max"] == n_cyc and by_unit[u]["cycles_are_1_to_n"]
    a_dev, _ = release["data"]["DS02"]
    df = pd.DataFrame(a_dev, columns=["unit", "cycle", "Fc", "hs"])
    for u, n in df.groupby("unit").size().items():
        assert by_unit[int(u)]["n_rows"] == n


def test_theta_variance_over_dev_cycles_matches_pandas(release):
    run(release, "--drop-extracted")
    s = subset(release, "DS02")
    a_dev, t_dev = release["data"]["DS02"]
    df = pd.DataFrame(t_dev, columns=T_VAR)
    df["unit"], df["cycle"] = a_dev[:, 0], a_dev[:, 1]
    per_cycle = df.groupby(["unit", "cycle"])[T_VAR].mean()
    assert s["n_dev_cycles"] == len(per_cycle) == sum(n for n, _ in DEV.values())
    for comp in s["theta_over_dev_cycles"]["components"]:
        col = per_cycle[comp["name"]]
        assert comp["variance"] == pytest.approx(col.var(ddof=0), rel=1e-9, abs=1e-18)
        assert comp["mean"] == pytest.approx(col.mean(), rel=1e-9, abs=1e-15)
        assert comp["min"] == pytest.approx(col.min()) and comp["max"] == pytest.approx(col.max())
        dev = (df[comp["name"]] - df.groupby(["unit", "cycle"])[comp["name"]].transform("mean")).abs().max()
        assert comp["max_abs_deviation_from_cycle_mean"] == pytest.approx(dev, abs=1e-12)


def test_varying_flag_uses_theta_var_min(release):
    run(release, "--drop-extracted")
    comps = {c["name"]: c for c in subset(release, "DS02")["theta_over_dev_cycles"]["components"]}
    assert comps["fan_eff_mod"]["varying"] is True
    assert comps["fan_flow_mod"]["varying"] is False and comps["fan_flow_mod"]["variance"] == 0.0  # constant
    assert comps["LPC_eff_mod"]["variance"] < THETA_VAR_MIN and comps["LPC_eff_mod"]["varying"] is False  # about 1e-10
    assert comps["LPC_flow_mod"]["variance"] > THETA_VAR_MIN and comps["LPC_flow_mod"]["varying"] is True  # about 1e-5
    s = subset(release, "DS02")
    assert s["varying_components"] == [c for c in T_VAR if comps[c]["varying"]]


def test_deviation_inside_a_cycle_is_reported(release):
    run(release, "--drop-extracted")
    comps = {c["name"]: c for c in subset(release, "DS02")["theta_over_dev_cycles"]["components"]}
    assert comps["LPC_flow_mod"]["max_abs_deviation_from_cycle_mean"] > 0.1  # the 0.25 shift of one row
    assert comps["fan_eff_mod"]["max_abs_deviation_from_cycle_mean"] < 1e-12


def test_checksum_and_size_of_the_file_come_from_the_list(release):
    run(release, "--drop-extracted")
    s = subset(release, "DS01")
    assert s["file"] == "data_set/N-CMAPSS_DS01-005.h5"
    assert s["sha256"] == hashlib.sha256((release["src"] / "N-CMAPSS_DS01-005.h5").read_bytes()).hexdigest()
    assert s["bytes"] == (release["src"] / "N-CMAPSS_DS01-005.h5").stat().st_size
    out = result(release)
    assert out["source"]["checksum_list_sha256"] == hashlib.sha256(release["list"].read_bytes()).hexdigest()


def test_the_json_is_strict_and_the_same_on_a_second_run(release):
    run(release, "--drop-extracted")
    first = release["out"].read_text()
    json.loads(first, parse_constant=lambda c: pytest.fail(f"non-finite constant {c} in the JSON"))
    run(release, "--drop-extracted")
    assert release["out"].read_text() == first


# ------------------------------------------------------------------ what the script reads (PLAN R15)


def test_the_script_reads_no_test_theta_and_no_w_x_or_y(release, monkeypatch):
    seen = []
    orig = h5py.Dataset.__getitem__

    def spy(self, args):
        seen.append(self.name)
        return orig(self, args)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", spy)
    run(release, "--drop-extracted", subsets="DS02")
    allowed = {"/A_dev", "/T_dev", "/A_test", "/A_var", "/T_var", "/W_var", "/X_s_var", "/X_v_var"}
    assert set(seen) <= allowed, sorted(set(seen) - allowed)
    assert {"/A_dev", "/T_dev", "/A_test"} <= set(seen)
    for forbidden in ("/T_test", "/Y_test", "/X_s_test", "/X_v_test", "/W_test", "/W_dev", "/X_s_dev", "/X_v_dev", "/Y_dev"):
        assert forbidden not in seen


# ------------------------------------------------------------------ unpacking and removal


def test_drop_extracted_removes_only_what_this_run_unpacked(release):
    pre = release["raw"] / "data_set" / "N-CMAPSS_DS02-006.h5"
    assert cks.main(["extract", "--zip", str(release["zip"]), "--list", str(release["list"]), "--dir", str(release["raw"]),
                     "data_set/N-CMAPSS_DS02-006.h5"]) == 0  # fmt: skip
    assert run(release, "--drop-extracted") == 0
    assert pre.exists()  # was there before
    assert not (release["raw"] / "data_set" / "N-CMAPSS_DS01-005.h5").exists()
    assert not (release["raw"] / "data_set" / "N-CMAPSS_DS08a-009.h5").exists()
    assert release["zip"].exists()


def test_without_the_flag_the_unpacked_files_stay(release):
    assert run(release) == 0
    assert (release["raw"] / "data_set" / "N-CMAPSS_DS01-005.h5").exists()
    assert (release["raw"] / "data_set" / "N-CMAPSS_DS08a-009.h5").exists()


def test_a_file_that_differs_from_the_list_stops_the_run(release, capsys):
    d = release["raw"] / "data_set"
    d.mkdir()
    (d / "N-CMAPSS_DS02-006.h5").write_bytes(b"not the right file")
    with pytest.raises(SystemExit):
        run(release, "--drop-extracted", subsets="DS02")
    seen = capsys.readouterr()
    # not just the word "differs": pytest's temp path is named after this test and contains it
    assert "differs from" in seen.err and "It was not touched." in seen.err
    assert "HDF5 cannot open" not in seen.err  # it stopped on the checksum, before HDF5 saw the file
    assert "reading" not in seen.out
    assert (d / "N-CMAPSS_DS02-006.h5").read_bytes() == b"not the right file"  # not touched
    assert not release["out"].exists()


def test_a_missing_file_without_a_zip_stops_the_run(release, capsys):
    with pytest.raises(SystemExit):
        ins.main(["--list", str(release["list"]), "--raw-dir", str(release["raw"]), "--out", str(release["out"]), "--subsets", "DS02"])
    assert "--zip was not given" in capsys.readouterr().err


def test_a_disk_that_is_too_small_stops_before_anything_is_written(release, monkeypatch, capsys):
    class Usage:
        free = 10

    monkeypatch.setattr(ins.shutil, "disk_usage", lambda _p: Usage)
    with pytest.raises(SystemExit):
        run(release, "--drop-extracted", subsets="DS02")
    assert "Nothing was written" in capsys.readouterr().err
    assert not (release["raw"] / "data_set").exists() or not any((release["raw"] / "data_set").iterdir())


# ------------------------------------------------------------------ subset choice and bad files


def test_subset_filter(release):
    run(release, "--drop-extracted", subsets="DS08a,DS02")
    assert [s["subset"] for s in result(release)["subsets"]] == ["DS02", "DS08a"]


def test_unknown_subset_stops(release, capsys):
    with pytest.raises(SystemExit):
        run(release, subsets="DS99")
    assert "not in the list" in capsys.readouterr().err


def test_subset_names_and_order():
    names = ["data_set/N-CMAPSS_DS08d-010.h5", "data_set/N-CMAPSS_DS01-005.h5", "data_set/N-CMAPSS_DS04.h5",
             "data_set/N-CMAPSS_DS02-006.h5", "data_set/N-CMAPSS_DS08a-009.h5", "data_set/N-CMAPSS_DS03-012.h5",
             "data_set/Run_to_Failure.pdf", "data_set/N-CMAPSS_Example_data_loading_and_exploration.ipynb"]  # fmt: skip
    got = ins.subset_files(dict.fromkeys(names), ["DS02", "DS03", "DS01", "DS04", "DS05", "DS06", "DS07", "DS08"])
    assert list(got) == ["DS02", "DS03", "DS01", "DS04", "DS08a", "DS08d"]
    assert got["DS04"] == "data_set/N-CMAPSS_DS04.h5"


def _rewrite(path, key, mutate):
    with h5py.File(path, "r+") as f:
        data = mutate(f[key][()])
        del f[key]
        f.create_dataset(key, data=data)


def modify_release(release, key, mutate):
    """Change one array inside the zip's DS02 file. Rebuild the zip (DS02 only) and the list."""
    p = release["src"] / "N-CMAPSS_DS02-006.h5"
    _rewrite(p, key, mutate)
    with zipfile.ZipFile(release["zip"], "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(p, "data_set/N-CMAPSS_DS02-006.h5")
    assert cks.main(["write", "--zip", str(release["zip"]), "--out", str(release["list"])]) == 0


def test_a_gap_in_the_cycle_numbers_is_reported(release):
    def mutate(a):
        a = a.copy()
        a[(a[:, 0] == 5) & (a[:, 1] == 3), 1] = 7  # unit 5 has cycles 1, 2, 4, 7 instead of 1 to 4
        return a

    modify_release(release, "A_dev", mutate)
    assert run(release, "--drop-extracted", subsets="DS02") == 0
    units = {u["unit"]: u for u in subset(release, "DS02")["units"]}
    assert units[5]["cycles_are_1_to_n"] is False and units[5]["cycle_max"] == 7 and units[5]["n_cycles"] == 4
    assert units[2]["cycles_are_1_to_n"] is True


def run_on_modified(release, key, mutate, capsys):
    """Change one array, run on DS02, and return the error text of the stop."""
    modify_release(release, key, mutate)
    capsys.readouterr()
    with pytest.raises(SystemExit):
        run(release, "--drop-extracted", subsets="DS02")
    return capsys.readouterr().err


def test_a_changed_a_var_stops(release, capsys):
    err = run_on_modified(release, "A_var", lambda a: np.array([b"unit", b"cycle", b"hs", b"Fc"]), capsys)
    assert "A_var" in err


def test_a_unit_that_is_not_a_whole_number_stops(release, capsys):
    def mutate(a):
        a = a.copy()
        a[0, 0] = 2.5
        return a

    assert "not whole numbers" in run_on_modified(release, "A_dev", mutate, capsys)


def test_a_nan_in_theta_stops(release, capsys):
    def mutate(t):
        t = t.copy()
        t[3, 4] = np.nan
        return t

    assert "not finite" in run_on_modified(release, "T_dev", mutate, capsys)


def test_t_dev_with_the_wrong_number_of_rows_stops(release, capsys):
    assert "T_dev has shape" in run_on_modified(release, "T_dev", lambda t: t[:-1], capsys)


# ------------------------------------------------------------------ a file that HDF5 cannot open (the real DS08d is 32 bytes short)


def rebuild(release):
    """Zip everything in src again and write the checksum list again."""
    with zipfile.ZipFile(release["zip"], "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(zipfile.ZipInfo("data_set/"), b"")
        for p in sorted(release["src"].glob("*.h5")):
            zf.write(p, f"data_set/{p.name}")
    assert cks.main(["write", "--zip", str(release["zip"]), "--out", str(release["list"])]) == 0


def cut_end(path, n):
    raw = path.read_bytes()
    path.write_bytes(raw[:-n])


def dataset_ends(path):
    ends = {}
    with h5py.File(path, "r") as f:

        def visit(name, obj):
            if isinstance(obj, h5py.Dataset):
                ends[name] = obj.id.get_offset() + obj.id.get_storage_size()

        f.visititems(visit)
    return ends


def append_tail_and_patch_eof(path, tail):
    """Add `tail` zero bytes after the data and raise the stored end-of-file address by the same amount (superblock version 0)."""
    raw = bytearray(path.read_bytes())
    assert raw[8] == 0
    o = raw[13]
    pos = 24 + 2 * o
    old = int.from_bytes(raw[pos : pos + o], "little")
    assert old == len(raw)
    raw[pos : pos + o] = (old + tail).to_bytes(o, "little")
    path.write_bytes(bytes(raw) + bytes(tail))


def test_superblock_eof_equals_the_size_of_an_intact_file(tmp_path):
    for libver in (None, "latest"):
        p = tmp_path / f"intact_{libver}.h5"
        with h5py.File(p, "w", libver=libver) as f:
            f.create_dataset("a", data=np.arange(1000.0))
        assert ins.superblock_eof(p) == p.stat().st_size


def test_superblock_eof_is_none_for_a_file_that_is_not_hdf5(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"not hdf5" * 20)
    assert ins.superblock_eof(p) is None


def test_padded_file_gives_zeros_after_the_end(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(bytes(range(1, 11)))
    with ins.PaddedFile(p, 5) as pf:
        assert pf.seek(0, 2) == 15
        pf.seek(8)
        buf = bytearray(10)
        assert pf.readinto(buf) == 7
        assert bytes(buf[:7]) == bytes([9, 10, 0, 0, 0, 0, 0])
        pf.seek(-3, 2)
        assert pf.read(10) == bytes(3)
        pf.seek(0)
        assert pf.read(15) == bytes(range(1, 11)) + bytes(5)
        assert pf.read(1) == b""


def test_a_file_cut_inside_its_last_dataset_is_diagnosed(release, capsys):
    broken = release["src"] / "N-CMAPSS_DS08a-009.h5"
    n = broken.stat().st_size
    ends = dataset_ends(broken)
    expect = sorted((name, end - (n - 32)) for name, end in ends.items() if end > n - 32)
    assert expect, "the test file must end with raw data"
    cut_end(broken, 32)
    rebuild(release)
    with pytest.raises(SystemExit):
        run(release, "--drop-extracted")
    err = capsys.readouterr().err
    assert "DS08a" not in err or "--skip-unreadable" in err
    assert "--skip-unreadable" in err
    assert run(release, "--drop-extracted", "--skip-unreadable", "DS08a") == 0
    out = result(release)
    e = next(s for s in out["subsets"] if s["subset"] == "DS08a")
    assert [s["subset"] for s in out["subsets"]] == ["DS02", "DS01", "DS08a"]
    err_entry = e["error"]
    assert err_entry["kind"] == "hdf5_open_failed" and "truncated" in err_entry["hdf5_message"]
    assert err_entry["file_bytes"] == n - 32 and err_entry["superblock_stored_eof"] == n and err_entry["missing_bytes"] == 32
    assert err_entry["padded_open"] == "ok"
    got = sorted((d["name"], d["bytes_beyond_the_file"]) for d in err_entry["datasets_ending_after_the_file"])
    assert got == expect
    assert err_entry["last_32_bytes_hex"] == (release["src"] / "N-CMAPSS_DS08a-009.h5").read_bytes()[-32:].hex()
    assert "dev_units" not in e and e["sha256"] and e["bytes"] == n - 32
    # the other subsets are read as before
    assert all("error" not in s for s in out["subsets"] if s["subset"] != "DS08a")
    assert subset(release, "DS02")["dev_units"] == [2, 5, 10]
    assert not (release["raw"] / "data_set" / "N-CMAPSS_DS08a-009.h5").exists()  # the unpacked copy was removed


def test_missing_bytes_that_are_not_data_are_reported_as_such(release):
    broken = release["src"] / "N-CMAPSS_DS08a-009.h5"
    append_tail_and_patch_eof(broken, 64)
    n = broken.stat().st_size
    cut_end(broken, 32)  # the file now ends 32 bytes before the stored end of file, after all data
    rebuild(release)
    assert run(release, "--drop-extracted", "--skip-unreadable", "DS08a") == 0
    e = next(s for s in result(release)["subsets"] if s["subset"] == "DS08a")["error"]
    assert e["missing_bytes"] == 32 and e["superblock_stored_eof"] == n and e["file_bytes"] == n - 32
    assert e["padded_open"] == "ok"
    assert e["datasets_ending_after_the_file"] == []
    assert e["last_dataset_end"] <= n - 32


def test_skip_unreadable_does_not_flag_a_file_that_opens(release):
    assert run(release, "--drop-extracted", "--skip-unreadable", "DS02,DS01,DS08a") == 0
    assert all("error" not in s for s in result(release)["subsets"])


def test_skip_unreadable_does_not_hide_other_errors(release, capsys):
    modify_release(release, "A_var", lambda a: np.array([b"unit", b"cycle", b"hs", b"Fc"]))
    capsys.readouterr()
    with pytest.raises(SystemExit):
        run(release, "--drop-extracted", "--skip-unreadable", "DS02", subsets="DS02")
    assert "A_var" in capsys.readouterr().err


def test_a_file_that_is_not_hdf5_at_all_is_recorded_without_a_diagnosis_of_missing_bytes(release):
    (release["src"] / "N-CMAPSS_DS08a-009.h5").write_bytes(b"this is not an hdf5 file" * 100)
    rebuild(release)
    assert run(release, "--drop-extracted", "--skip-unreadable", "DS08a") == 0
    e = next(s for s in result(release)["subsets"] if s["subset"] == "DS08a")["error"]
    assert e["superblock_stored_eof"] is None and "missing_bytes" not in e


def test_a_dataset_that_ends_exactly_at_the_end_of_the_file_is_not_beyond_it(release):
    broken = release["src"] / "N-CMAPSS_DS08a-009.h5"
    append_tail_and_patch_eof(broken, 64)
    last_end = max(dataset_ends(broken).values())
    cut_end(broken, broken.stat().st_size - last_end)  # the file now ends where the last dataset ends
    rebuild(release)
    assert run(release, "--drop-extracted", "--skip-unreadable", "DS08a") == 0
    e = next(s for s in result(release)["subsets"] if s["subset"] == "DS08a")["error"]
    assert e["file_bytes"] == last_end and e["missing_bytes"] >= 64
    assert e["datasets_ending_after_the_file"] == [] and e["last_dataset_end"] == last_end


def superblock_bytes(version, o=8):
    """A superblock written by hand from the HDF5 file format specification, with the end-of-file address 123456789."""
    sig = b"\x89HDF\r\n\x1a\n"
    addr = lambda x: x.to_bytes(o, "little")  # noqa: E731
    eof = 123456789
    if version in (0, 1):
        head = sig + bytes([version, 0, 0, 0, 0, o, o, 0]) + (4).to_bytes(2, "little") + (16).to_bytes(2, "little") + bytes(4)
        if version == 1:
            head += (32).to_bytes(2, "little") + bytes(2)
        return head + addr(0) + addr(2**o.bit_length()) + addr(eof) + addr(2**(8 * o) - 1) + bytes(40)
    return sig + bytes([version, o, o, 0]) + addr(0) + addr(2**(8 * o) - 1) + addr(eof) + addr(96) + bytes(4) + bytes(40)


@pytest.mark.parametrize("version", [0, 1, 2, 3])
@pytest.mark.parametrize("o", [4, 8])
def test_superblock_eof_for_each_superblock_version_written_by_hand(tmp_path, version, o):
    p = tmp_path / "sb.h5"
    p.write_bytes(superblock_bytes(version, o))
    assert ins.superblock_eof(p) == 123456789
