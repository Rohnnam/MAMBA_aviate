"""Tests of scripts/make_splits_ncmapss.py (PLAN P1.16 and P1.17).

The script reads two JSON files and no HDF5 file, so the tests use small JSON files in the format of
docs/table_p1b.json and docs/inspect_ncmapss.json. The unit IDs and the VAL result for DS02 are the real ones.
"""

import ast
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "make_splits_ncmapss.py"
spec = importlib.util.spec_from_file_location("make_splits_ncmapss", SCRIPT)
sp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sp)

# the real DS02 (docs/inspect_ncmapss.json): unit -> (cycles, Fc)
DS02 = {"dev": {2: (75, [3]), 5: (89, [3]), 10: (82, [3]), 16: (63, [3]), 18: (71, [3]), 20: (66, [3])},
        "test": {11: (59, [3]), 14: (76, [1]), 15: (67, [2])}}  # fmt: skip


def p16_entry(subset, dev, test, file=None, error=False):
    f = file or f"data_set/N-CMAPSS_{subset}.h5"
    if error:
        return {"subset": subset, "file": f, "sha256": "0" * 64, "bytes": 1, "error": {"kind": "hdf5_open_failed"}}
    units = [{"unit": u, "split": "dev", "fc_values": fc, "n_cycles": n, "n_rows": 1} for u, (n, fc) in dev.items()]
    units += [{"unit": u, "split": "test", "fc_values": fc, "n_cycles": n, "n_rows": 1} for u, (n, fc) in test.items()]
    return {"subset": subset, "file": f, "sha256": hashlib.sha256(subset.encode()).hexdigest(), "bytes": 1,
            "dev_units": sorted(dev), "test_units": sorted(test), "units": units}  # fmt: skip


@pytest.fixture
def repo(tmp_path):
    """Two JSON files, the constants file, and an empty splits folder. DS03 and DS01 are other subsets that must be ignored."""
    other = {"dev": {1: (5, [1]), 2: (5, [2]), 3: (5, [3])}, "test": {9: (4, [1])}}
    p16 = {"subsets": [p16_entry("DS02", DS02["dev"], DS02["test"], "data_set/N-CMAPSS_DS02-006.h5"), p16_entry("DS03", **other),
                       p16_entry("DS01", **other)]}  # fmt: skip
    table = {"selected": "DS02", "rule": "step 3"}
    d = {"table": tmp_path / "table_p1b.json", "inspect": tmp_path / "inspect_ncmapss.json", "constants": tmp_path / "plan_constants.yaml",
         "out": tmp_path / "splits" / "ncmapss_splits.json", "decisions": tmp_path / "decisions.md"}  # fmt: skip
    d["table"].write_text(json.dumps(table))
    d["inspect"].write_text(json.dumps(p16))
    d["constants"].write_text("general:\n  SEED_DEV: 0\n")
    d["decisions"].write_text("# Decisions\n\n## DEC-06\nx\n\n## DEC-07\ny\n\n## DEC-08\nz\n")
    return d


def run(r, *extra):
    return sp.main(["run", "--table", str(r["table"]), "--inspect", str(r["inspect"]), "--constants", str(r["constants"]), "--out", str(r["out"]), *extra])


def out(r):
    return json.loads(r["out"].read_text())


def set_p16(r, f):
    j = json.loads(r["inspect"].read_text())
    f(j)
    r["inspect"].write_text(json.dumps(j))


# ------------------------------------------------------------------ the VAL units


def test_the_real_ds02_result_is_pinned():
    val, train = sp.select_val([2, 5, 10, 16, 18, 20], 0)
    assert val == [10, 16] and train == [2, 5, 18, 20]


def test_the_draws_are_the_known_numbers_of_seed_0():
    assert np.random.default_rng(0).random(3).tolist() == pytest.approx([0.6369616873214543, 0.2697867137638703, 0.04097352393619469])


def test_ten_dev_units_give_2_val_units_and_five_give_1():
    assert len(sp.select_val(range(1, 11), 0)[0]) == 2
    assert len(sp.select_val([1, 2, 3, 4, 5], 0)[0]) == 1
    assert sp.select_val([1, 2, 3, 4, 5], 0)[0] == [4]  # the smallest of the first 5 draws of seed 0 is the 4th (0.0165)


def test_the_limit_of_6_dev_units():
    assert sp.n_val_for(6) == 2 and sp.n_val_for(5) == 1 and sp.n_val_for(9) == 2 and sp.n_val_for(2) == 1


def test_one_dev_unit_stops(capsys):
    with pytest.raises(SystemExit):
        sp.n_val_for(1)
    assert "at least 2" in capsys.readouterr().err


def test_the_result_does_not_depend_on_the_order_of_the_input():
    assert sp.select_val([20, 2, 18, 5, 16, 10], 0) == sp.select_val([2, 5, 10, 16, 18, 20], 0)


def test_the_seed_changes_the_draw():
    results = {tuple(sp.select_val(range(1, 11), s)[0]) for s in range(20)}
    assert len(results) > 5


def test_duplicate_dev_units_stop(capsys):
    with pytest.raises(SystemExit):
        sp.select_val([1, 2, 2, 3, 4, 5], 0)
    assert "not unique" in capsys.readouterr().err


def test_val_and_train_are_sorted_and_partition_the_dev_units():
    val, train = sp.select_val([30, 4, 17, 9, 2, 11, 25], 0)
    assert val == sorted(val) and train == sorted(train)
    assert sorted(val + train) == [2, 4, 9, 11, 17, 25, 30] and not set(val) & set(train)


# ------------------------------------------------------------------ the splits file


def test_run_writes_the_splits_of_the_selected_subset(repo):
    assert run(repo) == 0
    o = out(repo)
    assert o["schema"] == "ncmapss_splits/1" and o["tasks"] == ["P1.16", "P1.17"] and o["subset"] == "DS02"
    assert o["file"] == "data_set/N-CMAPSS_DS02-006.h5"
    assert o["dev_units"] == [2, 5, 10, 16, 18, 20] and o["train_units"] == [2, 5, 18, 20] and o["val_units"] == [10, 16]
    assert o["eval_units"] == [11, 14, 15]
    assert o["selection"] == {"rule": o["selection"]["rule"], "seed": 0, "method": o["selection"]["method"], "numpy": np.__version__, "n_dev_units": 6, "n_val": 2}


def test_the_units_table_has_one_row_for_each_unit_with_its_part_fc_and_cycles(repo):
    assert run(repo) == 0
    rows = out(repo)["units"]
    assert [(u["unit"], u["part"]) for u in rows] == [(2, "train"), (5, "train"), (10, "val"), (16, "val"), (18, "train"), (20, "train"),
                                                      (11, "eval"), (14, "eval"), (15, "eval")]  # fmt: skip
    assert {u["unit"]: (u["n_cycles"], u["fc_values"]) for u in rows} == {**DS02["dev"], **DS02["test"]}


def test_the_selected_subset_comes_from_the_table_and_other_subsets_are_ignored(repo):
    repo["table"].write_text(json.dumps({"selected": "DS03", "rule": "step 3"}))
    assert run(repo) == 0
    o = out(repo)
    assert o["subset"] == "DS03" and o["dev_units"] == [1, 2, 3] and o["eval_units"] == [9]
    assert len(o["val_units"]) == 1 and o["sha256"] == hashlib.sha256(b"DS03").hexdigest()


def test_a_selected_subset_that_is_not_in_the_p16_json_stops(repo, capsys):
    repo["table"].write_text(json.dumps({"selected": "DS07"}))
    with pytest.raises(SystemExit):
        run(repo)
    assert "DS07 is not in the P1.6 JSON" in capsys.readouterr().err
    assert not repo["out"].exists()


def test_an_error_entry_for_the_selected_subset_stops(repo, capsys):
    set_p16(repo, lambda j: j["subsets"].__setitem__(0, p16_entry("DS02", {}, {}, error=True)))
    with pytest.raises(SystemExit):
        run(repo)
    assert "error entry" in capsys.readouterr().err


def test_the_json_is_strict_sorted_and_records_the_inputs(repo):
    assert run(repo) == 0
    text = repo["out"].read_text()
    json.loads(text, parse_constant=lambda c: pytest.fail(f"non-strict JSON constant {c}"))
    o = json.loads(text)
    assert o["source"] == {"table_p1b_json": "table_p1b.json", "table_p1b_json_sha256": hashlib.sha256(repo["table"].read_bytes()).hexdigest(),
                           "inspect_json": "inspect_ncmapss.json", "inspect_json_sha256": hashlib.sha256(repo["inspect"].read_bytes()).hexdigest()}  # fmt: skip
    assert o["train_units"] == sorted(o["train_units"]) and o["val_units"] == sorted(o["val_units"])


def test_a_second_run_gives_the_same_bytes(repo):
    assert run(repo) == 0
    first = repo["out"].read_bytes()
    assert run(repo) == 0
    assert repo["out"].read_bytes() == first


def test_a_different_existing_file_is_not_overwritten_without_force(repo, capsys):
    repo["out"].parent.mkdir(parents=True)
    repo["out"].write_text("{}\n")
    with pytest.raises(SystemExit):
        run(repo)
    assert "Use --force" in capsys.readouterr().err and repo["out"].read_text() == "{}\n"
    assert run(repo, "--force") == 0 and out(repo)["subset"] == "DS02"


def test_the_seed_comes_from_the_constants(repo):
    repo["constants"].write_text("general:\n  SEED_DEV: 3\n")
    assert run(repo) == 0
    o = out(repo)
    assert o["selection"]["seed"] == 3 and o["val_units"] == sp.select_val([2, 5, 10, 16, 18, 20], 3)[0]


def test_the_script_does_not_import_hdf5():
    tree = ast.parse(SCRIPT.read_text())
    names = {n.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for n in node.names}
    names |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
    assert "h5py" not in names and "pandas" not in names


def test_the_val_choice_does_not_read_the_eval_units(repo):
    base = {tuple(sp.select_val([2, 5, 10, 16, 18, 20], 0)[0])}
    set_p16(repo, lambda j: j["subsets"][0].update(test_units=[1000, 1001], units=[u for u in j["subsets"][0]["units"] if u["split"] == "dev"]
                                                 + [{"unit": 1000, "split": "test", "fc_values": [1], "n_cycles": 3}, {"unit": 1001, "split": "test", "fc_values": [2], "n_cycles": 3}]))  # fmt: skip
    assert run(repo) == 0
    assert {tuple(out(repo)["val_units"])} == base and out(repo)["eval_units"] == [1000, 1001]


# ------------------------------------------------------------------ the rules (compare G1.3)


def test_check_split_stops_when_train_and_val_overlap(capsys):
    with pytest.raises(SystemExit):
        sp.check_split([1, 2, 3, 4, 5, 6], [1, 2, 3, 4], [4, 5, 6], [9])
    assert "pairwise disjoint" in capsys.readouterr().err


def test_check_split_stops_when_val_is_not_a_part_of_dev(capsys):
    with pytest.raises(SystemExit):
        sp.check_split([1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6], [], [9])  # empty VAL
    assert "non-empty part" in capsys.readouterr().err


def test_check_split_accepts_a_good_split():
    sp.check_split([1, 2, 3, 4, 5, 6], [1, 2, 3, 4], [5, 6], [9])
    sp.check_split([1, 2, 3, 4, 5], [1, 2, 3, 4], [5], [9])


def test_check_split_stops_when_the_val_size_breaks_the_rule(capsys):
    with pytest.raises(SystemExit):
        sp.check_split([1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5], [6], [9])  # 6 dev units need 2 VAL units
    assert "The rule gives 2" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        sp.check_split([1, 2, 3, 4, 5], [1, 2, 3], [4, 5], [9])  # 5 dev units need 1 VAL unit


def test_check_split_stops_without_eval_units(capsys):
    with pytest.raises(SystemExit):
        sp.check_split([1, 2, 3, 4, 5, 6], [1, 2, 3, 4], [5, 6], [])
    assert "no EVAL units" in capsys.readouterr().err


def test_check_split_stops_when_train_and_val_are_not_the_dev_units(capsys):
    with pytest.raises(SystemExit):
        sp.check_split([1, 2, 3, 4, 5, 6], [1, 2, 3], [5, 6], [9])
    assert "not the dev units" in capsys.readouterr().err


def test_check_split_stops_for_overlap_with_eval(capsys):
    with pytest.raises(SystemExit):
        sp.check_split([1, 2, 3, 4, 5, 6], [1, 2, 3, 4], [5, 6], [6, 9])
    assert "pairwise disjoint" in capsys.readouterr().err


# ------------------------------------------------------------------ the decision record


def splits_for(repo):
    assert run(repo) == 0
    return out(repo)


def test_the_decision_record_for_ds02(repo):
    text = sp.decision_text(splits_for(repo), 9, "abc1234")
    assert text.startswith("\n## DEC-09\nPhase/task: P1.16\nRule: P1.16 (VAL units: 2 dev units, seed 0; 1 unit if fewer than 6 dev units)\nInputs: ")
    assert "Primary subset DS02" in text and "Dev units [2, 5, 10, 16, 18, 20]." in text
    assert "The subset has 6 dev units, so the rule gives 2 VAL units." in text
    assert "numpy.random.default_rng(0).random(6)" in text and f"numpy {np.__version__}." in text
    assert "Result: VAL units [10, 16]. TRAIN units [2, 5, 18, 20]. EVAL units [11, 14, 15] (the official test units)." in text
    assert "`data/splits/ncmapss_splits.json` (P1.17)." in text
    assert "The Fc values are TRAIN [3], VAL [3], EVAL [1, 2, 3]. The VAL choice does not use the EVAL units." in text
    assert text.endswith("Script: `scripts/make_splits_ncmapss.py` (commit: abc1234).\n")


def test_the_decision_record_for_a_subset_with_fewer_than_6_dev_units(repo):
    five = {"dev": {u: (5, [1]) for u in (1, 2, 3, 4, 5)}, "test": {9: (4, [2])}}
    set_p16(repo, lambda j: j["subsets"].__setitem__(0, p16_entry("DS02", **five)))
    text = sp.decision_text(splits_for(repo), 9, "abc")
    assert "The subset has 5 dev units, fewer than 6, so the rule gives 1 VAL unit." in text
    assert "Result: VAL units [4]. TRAIN units [1, 2, 3, 5]. EVAL units [9]" in text
    assert "random(5)" in text and "the 1 smallest" in text


def test_the_decision_record_lists_the_fc_values_of_each_part(repo):
    mixed = {"dev": {1: (5, [1]), 2: (5, [2]), 3: (5, [3]), 4: (5, [3]), 5: (5, [1]), 6: (5, [2])}, "test": {9: (4, [1]), 10: (4, [3])}}
    set_p16(repo, lambda j: j["subsets"].__setitem__(0, p16_entry("DS02", **mixed)))
    text = sp.decision_text(splits_for(repo), 9, "abc")
    o = out(repo)
    fc = {u["unit"]: u["fc_values"][0] for u in o["units"]}
    assert f"TRAIN {sorted({fc[u] for u in o['train_units']})}, VAL {sorted({fc[u] for u in o['val_units']})}, EVAL [1, 3]" in text


def test_the_decide_command_appends_the_next_number_and_refuses_a_second_record(repo, capsys):
    assert run(repo) == 0
    capsys.readouterr()
    args = ["decide", "--commit", "abc1234", "--splits", str(repo["out"]), "--decisions", str(repo["decisions"])]
    assert sp.main(args) == 0
    assert capsys.readouterr().out.strip() == "DEC-09"
    text = repo["decisions"].read_text()
    assert text.startswith("# Decisions\n\n## DEC-06\nx\n\n## DEC-07\ny\n\n## DEC-08\nz\n\n## DEC-09\nPhase/task: P1.16\n")
    with pytest.raises(SystemExit):
        sp.main(args)
    assert repo["decisions"].read_text() == text


def test_the_decide_command_works_on_a_file_without_records(repo):
    assert run(repo) == 0
    repo["decisions"].write_text("")
    assert sp.main(["decide", "--commit", "x", "--splits", str(repo["out"]), "--decisions", str(repo["decisions"])]) == 0
    assert repo["decisions"].read_text().startswith("\n## DEC-01\nPhase/task: P1.16\n")


def test_usage_error_without_a_command(capsys):
    with pytest.raises(SystemExit):
        sp.main([])
    assert "usage" in capsys.readouterr().err


def test_a_value_that_is_not_finite_is_not_written(repo):
    set_p16(repo, lambda j: j["subsets"][0]["units"][0].update(n_cycles=float("nan")))
    with pytest.raises(ValueError):
        run(repo)
    assert not repo["out"].exists()
