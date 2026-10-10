"""G1.4 and checks of configs/channels_ngafid.yaml (PLAN P1.18).

G1.4: each data channel maps to exactly one group in the yaml. No channel is unmapped.

`check_channels` is the G1.4 rule. The self-tests change a copy of the yaml and show that the rule notices.
The expected mapping below is typed here from the table in CONTEXT 4.1, not read from the yaml.
The tests on the real inspect JSON are skipped when that file is absent.
"""

import copy
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "channels_ngafid.yaml"
REAL_INSPECT = ROOT / "docs" / "inspect_ngafid.json"

# CONTEXT 4.1, "Expected channels" line. The order is the model input order.
EXPECTED_ORDER = [
    "volt1", "volt2", "amp1", "amp2", "FQtyL", "FQtyR", "E1 FFlow", "E1 OilT", "E1 OilP", "E1 RPM",
    "E1 CHT1", "E1 CHT2", "E1 CHT3", "E1 CHT4", "E1 EGT1", "E1 EGT2", "E1 EGT3", "E1 EGT4",
    "OAT", "IAS", "VSpd", "NormAc", "AltMSL",
]  # fmt: skip

# CONTEXT 4.1, "Channel groups" table.
EXPECTED_GROUP = {
    **{n: "monitoring" for n in (
        "volt1", "volt2", "amp1", "amp2", "E1 OilT", "E1 OilP",
        "E1 CHT1", "E1 CHT2", "E1 CHT3", "E1 CHT4", "E1 EGT1", "E1 EGT2", "E1 EGT3", "E1 EGT4",
        "FQtyL", "FQtyR",
    )},
    **{n: "mixed" for n in ("E1 RPM", "E1 FFlow")},
    **{n: "operational" for n in ("AltMSL", "IAS", "VSpd", "NormAc", "OAT")},
}  # fmt: skip

NON_CHANNEL_COLUMNS = ["Master Index", "timestep", "cluster"]

# The units row of the Garmin G1000 datalog format, as read from the GPSBabel style file
# (https://github.com/GPSBabel/gpsbabel/blob/master/style/garmin_g1000.style, October 2026),
# column by column against the column-name row. Typed here, not read from the yaml.
EXPECTED_G1000_UNIT = {
    "volt1": "volts", "volt2": "volts", "amp1": "amps", "amp2": "amps", "FQtyL": "gals", "FQtyR": "gals",
    "E1 FFlow": "gph", "E1 OilT": "deg F", "E1 OilP": "psi", "E1 RPM": "rpm",
    "E1 CHT1": "deg F", "E1 CHT2": "deg F", "E1 CHT3": "deg F", "E1 CHT4": "deg F",
    "E1 EGT1": "deg F", "E1 EGT2": "deg F", "E1 EGT3": "deg F", "E1 EGT4": "deg F",
    "OAT": "deg C", "IAS": "kt", "VSpd": "fpm", "NormAc": "G", "AltMSL": "ft msl",
}  # fmt: skip

# The project's notation for each G1000 unit text.
NOTATION = {
    "volts": "V", "amps": "A", "gals": "gal", "gph": "gph", "deg F": "degF", "psi": "psi", "rpm": "rpm",
    "deg C": "degC", "kt": "kt", "fpm": "ft/min", "G": "g", "ft msl": "ft",
}  # fmt: skip


def load_cfg(path=CFG):
    return yaml.safe_load(Path(path).read_text())


def check_channels(cfg, parquet_columns) -> list[str]:
    """The G1.4 rule and the shape of the file. Return error strings. An empty list means pass."""
    errors = []
    chans = cfg.get("channels") or []
    names = [c.get("name") for c in chans]
    groups = set((cfg.get("groups") or {}).keys())
    excluded = [e.get("name") for e in (cfg.get("excluded_columns") or [])]
    cols = list(parquet_columns)

    if not chans:
        errors.append("no channels listed")
    dup = sorted({n for n in names if names.count(n) > 1}, key=str)
    if dup:
        errors.append(f"listed more than once: {dup}")
    for c in chans:
        g = c.get("group")
        if not isinstance(g, str) or g not in groups:
            errors.append(f"channel {c.get('name')!r}: group {g!r} is not exactly one of {sorted(groups)}")
        u = c.get("unit")
        if not isinstance(u, str) or not u.strip():
            errors.append(f"channel {c.get('name')!r}: no unit")
    for e in cfg.get("excluded_columns") or []:
        if not str(e.get("reason", "")).strip():
            errors.append(f"excluded column {e.get('name')!r}: no reason")
    both = sorted(set(names) & set(excluded), key=str)
    if both:
        errors.append(f"both a channel and an excluded column: {both}")
    unmapped = [c for c in cols if c not in names and c not in excluded]
    if unmapped:
        errors.append(f"parquet columns that are neither a channel nor excluded: {unmapped}")
    absent = [n for n in names + excluded if n not in cols]
    if absent:
        errors.append(f"names that are not parquet columns: {absent}")
    return errors


def full_columns(cfg):
    return [c["name"] for c in cfg["channels"]] + [e["name"] for e in cfg["excluded_columns"]]


# ------------------------------------------------------------------ the file itself


def test_file_has_the_expected_shape():
    cfg = load_cfg()
    assert cfg["schema"] == "channels_ngafid/1"
    assert set(cfg["groups"]) == {"monitoring", "mixed", "operational"}
    assert str(cfg["units_status"]).startswith("cited")
    src = cfg["units_source"]
    for key in ("document", "url", "where", "read", "match", "not_established"):
        assert str(src[key]).strip(), key
    assert src["url"].startswith("https://github.com/GPSBabel/gpsbabel/")


def test_channels_and_order_agree_with_context_4_1():
    cfg = load_cfg()
    assert [c["name"] for c in cfg["channels"]] == EXPECTED_ORDER


def test_each_channel_has_the_group_of_context_4_1():
    cfg = load_cfg()
    assert {c["name"]: c["group"] for c in cfg["channels"]} == EXPECTED_GROUP


def test_group_sizes():
    cfg = load_cfg()
    sizes = {g: sum(c["group"] == g for c in cfg["channels"]) for g in cfg["groups"]}
    assert sizes == {"monitoring": 16, "mixed": 2, "operational": 5}


def test_units_are_the_g1000_units():
    cfg = load_cfg()
    assert {c["name"]: c["g1000_unit"] for c in cfg["channels"]} == EXPECTED_G1000_UNIT
    assert {c["name"]: c["unit"] for c in cfg["channels"]} == {n: NOTATION[u] for n, u in EXPECTED_G1000_UNIT.items()}


def test_self_a_changed_unit_is_noticed():
    cfg = load_cfg()
    cfg["channels"][20]["unit"] = "m/s"
    assert {c["name"]: c["unit"] for c in cfg["channels"]} != {n: NOTATION[u] for n, u in EXPECTED_G1000_UNIT.items()}


def test_excluded_columns():
    cfg = load_cfg()
    assert [e["name"] for e in cfg["excluded_columns"]] == NON_CHANNEL_COLUMNS


def test_the_file_passes_g1_4_against_its_own_names():
    cfg = load_cfg()
    assert check_channels(cfg, full_columns(cfg)) == []


# ------------------------------------------------------------------ self-tests: the rule must notice a change


def test_self_extra_parquet_column_is_reported():
    cfg = load_cfg()
    errors = check_channels(cfg, full_columns(cfg) + ["E1 CHT5"])
    assert len(errors) == 1 and "neither a channel nor excluded" in errors[0] and "E1 CHT5" in errors[0]


def test_self_unmapped_channel_is_reported():
    cfg = load_cfg()
    cols = full_columns(cfg)
    cfg["channels"] = [c for c in cfg["channels"] if c["name"] != "VSpd"]
    errors = check_channels(cfg, cols)
    assert any("neither a channel nor excluded" in e and "VSpd" in e for e in errors)


def test_self_duplicate_channel_is_reported():
    cfg = load_cfg()
    cols = full_columns(cfg)
    cfg["channels"].append(copy.deepcopy(cfg["channels"][0]))
    assert any("more than once" in e for e in check_channels(cfg, cols))


def test_self_channel_in_two_groups_is_reported():
    cfg = load_cfg()
    cols = full_columns(cfg)
    two = copy.deepcopy(cfg["channels"][0])
    two["group"] = "operational"
    cfg["channels"].append(two)
    assert any("more than once" in e for e in check_channels(cfg, cols))


def test_self_group_given_as_a_list_is_reported():
    cfg = load_cfg()
    cols = full_columns(cfg)
    cfg["channels"][0]["group"] = ["monitoring", "operational"]
    assert any("is not exactly one of" in e for e in check_channels(cfg, cols))


def test_self_unknown_group_is_reported():
    cfg = load_cfg()
    cols = full_columns(cfg)
    cfg["channels"][3]["group"] = "engine"
    assert any("'engine'" in e for e in check_channels(cfg, cols))


def test_self_missing_group_is_reported():
    cfg = load_cfg()
    cols = full_columns(cfg)
    del cfg["channels"][5]["group"]
    assert any("None" in e and "FQtyR" in e for e in check_channels(cfg, cols))


def test_self_missing_unit_is_reported():
    cfg = load_cfg()
    cols = full_columns(cfg)
    cfg["channels"][2]["unit"] = ""
    assert any("no unit" in e for e in check_channels(cfg, cols))


def test_self_misspelled_name_is_reported_twice():
    cfg = load_cfg()
    cols = full_columns(cfg)
    cfg["channels"][10]["name"] = "E1 CHT 1"
    errors = check_channels(cfg, cols)
    assert any("neither a channel nor excluded" in e and "E1 CHT1" in e for e in errors)
    assert any("not parquet columns" in e and "E1 CHT 1" in e for e in errors)


def test_self_channel_that_is_also_excluded_is_reported():
    cfg = load_cfg()
    cols = full_columns(cfg)
    cfg["excluded_columns"].append({"name": "IAS", "reason": "test"})
    assert any("both a channel and an excluded column" in e for e in check_channels(cfg, cols))


def test_self_excluded_column_without_reason_is_reported():
    cfg = load_cfg()
    cols = full_columns(cfg)
    cfg["excluded_columns"][1]["reason"] = " "
    assert any("no reason" in e for e in check_channels(cfg, cols))


def test_self_no_channels_is_reported():
    cfg = load_cfg()
    cols = full_columns(cfg)
    cfg["channels"] = []
    assert "no channels listed" in check_channels(cfg, cols)


def test_self_group_swap_is_noticed_by_the_context_comparison():
    cfg = load_cfg()
    cfg["channels"][0]["group"] = "operational"
    assert {c["name"]: c["group"] for c in cfg["channels"]} != EXPECTED_GROUP


# ------------------------------------------------------------------ the real inspect JSON (skipped if absent)

real = pytest.mark.skipif(not REAL_INSPECT.exists(), reason="docs/inspect_ngafid.json is not present")


@real
def test_g1_4_against_the_real_parquet_columns():
    cfg = load_cfg()
    cols = [c["name"] for c in json.loads(REAL_INSPECT.read_text())["parquet"]["columns"]]
    assert check_channels(cfg, cols) == [], cols


@real
def test_yaml_statements_about_cluster_agree_with_the_json():
    """The reason text for `cluster` says: constant within a flight, as many distinct values as there are labels."""
    insp = json.loads(REAL_INSPECT.read_text())
    cl = next(c for c in insp["parquet"]["columns"] if c["name"] == "cluster")
    label = next(c for c in insp["header"]["columns"] if c["name"] == "label")
    assert cl["max_distinct_values_within_one_flight"] == 1
    assert cl["n_unique_values"] == label["n_unique"]


@real
def test_no_unit_metadata_in_the_real_parquet_files():
    """The yaml says that NGAFID does not state units and takes them from the G1000 format. This fails if the files do give units."""
    par = json.loads(REAL_INSPECT.read_text())["parquet"]
    assert not par["units_in_metadata"], par["units_in_metadata"]
