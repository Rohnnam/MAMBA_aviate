"""G1.2 and unit tests of scripts/make_data_card_ngafid.py (PLAN P1.19, NGAFID half).

G1.2: docs/data_card_ngafid.md gives a value for each of the 5 items of the CONTEXT 4.1 checklist.

The first group of tests builds a small synthetic NGAFID folder (23 channels, an all_flights header,
a 2days header, parquet parts), runs the real scripts/inspect_ngafid.py and scripts/make_splits_ngafid.py
on it, and builds the card. Every number in the card is compared with a number that the test computes
from the synthetic data with pandas or numpy, not from the JSON.
The second group reads the real files. It is skipped when they are absent.
"""

import copy
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts import make_data_card_ngafid as card
from scripts import make_splits_ngafid as ms

ROOT = Path(__file__).resolve().parents[1]
CHANNELS_YAML = ROOT / "configs" / "channels_ngafid.yaml"
CONSTANTS = ROOT / "configs" / "plan_constants.yaml"
INSPECT = ROOT / "scripts" / "inspect_ngafid.py"
MAKE_CARD = ROOT / "scripts" / "make_data_card_ngafid.py"

REAL_INSPECT = ROOT / "docs" / "inspect_ngafid.json"
REAL_SPLITS = ROOT / "data" / "splits" / "ngafid_splits.json"
REAL_CARD = ROOT / "docs" / "data_card_ngafid.md"

N_FLIGHTS = 300
N_PARTS = 6


# ------------------------------------------------------------------ the synthetic dataset


def channel_names():
    return [c["name"] for c in yaml.safe_load(CHANNELS_YAML.read_text())["channels"]]


class Synth:
    pass


def build_synthetic(base: Path, seed: int = 1) -> Synth:
    rng = np.random.default_rng(seed)
    chans = channel_names()
    s = Synth()
    s.base = base
    root = base / "all_flights"
    (root / "one_parq").mkdir(parents=True)
    ids = np.sort(rng.choice(np.arange(1, 60000), size=N_FLIGHTS, replace=False))
    ba = rng.choice(["before", "after", "same"], size=N_FLIGHTS, p=[0.4, 0.4, 0.2])
    cls = rng.integers(1, 4, size=N_FLIGHTS)
    fold = np.arange(N_FLIGHTS) % 5
    rng.shuffle(fold)
    length = rng.integers(60, 400, size=N_FLIGHTS)

    s.nan_counts = {c: 0 for c in chans}
    s.total_rows = 0
    per_part = N_FLIGHTS // N_PARTS
    for p in range(N_PARTS):
        frames = []
        for j in range(p * per_part, (p + 1) * per_part):
            n = int(length[j])
            data = {}
            for i, c in enumerate(chans):
                x = rng.normal(100.0 + i, 5.0, n)
                x[rng.random(n) < 0.002 * i] = np.nan  # a different NaN rate for each channel
                s.nan_counts[c] += int(np.isnan(x).sum())
                data[c] = x
            df = pd.DataFrame(data)
            df["timestep"] = np.arange(n)
            df["cluster"] = f"c{cls[j]}"  # like the real file: constant in a flight, as many values as labels
            df["Master Index"] = int(ids[j])
            frames.append(df)
            s.total_rows += n
        pd.concat(frames, ignore_index=True).set_index("Master Index").to_parquet(root / "one_parq" / f"part.{p}.parquet")

    date_diff = np.where(ba == "before", -1 - (ids % 2), np.where(ba == "after", 1 + (ids % 2), 0))
    all_hdr = pd.DataFrame(
        {
            "Master Index": ids,
            "before_after": ba,
            "date_diff": date_diff,
            "flight_length": length,
            "label": [f"issue {c}" for c in cls],
            "hierarchy": [np.nan] * N_FLIGHTS,
            "number_flights_before": -1,
        }
    )
    all_hdr.to_csv(root / "flight_header.csv", index=False)

    keep = ba != "same"
    two = pd.DataFrame(
        {
            "Master Index": ids[keep],
            "before_after": (ba[keep] == "before").astype(int),
            "date_diff": date_diff[keep],
            "flight_length": length[keep],
            "label": [f"issue {c}" for c in cls[keep]],
            "hierarchy": np.nan,
            "fold": fold[keep],
            "class": cls[keep],
            "target_class": np.where(ba[keep] == "before", cls[keep], 0),
            "hclass": 0,
        }
    )
    d2 = base / "2days"
    d2.mkdir()
    two.to_csv(d2 / "flight_header.csv", index=False)
    pd.DataFrame([[0] + list(range(23)), [1] + list(range(23))], columns=["i"] + [f"c{k}" for k in range(23)]).to_csv(
        d2 / "stats.csv", index=False
    )

    s.all_hdr, s.two_hdr, s.lengths = all_hdr, two, length
    s.inspect_json = base / "inspect.json"
    r = subprocess.run(
        [sys.executable, str(INSPECT), "--root", str(root), "--out", str(s.inspect_json)], capture_output=True, text=True
    )
    assert r.returncode == 0, r.stderr[-1500:]

    h = d2 / "flight_header.csv"
    out, _, _ = ms.build(h, CONSTANTS, "synthetic/2days/flight_header.csv", ms.sha256_of(h))
    s.splits_json = base / "splits.json"
    s.splits_json.write_text(ms.render_json(out))
    return s


@pytest.fixture(scope="module")
def syn(tmp_path_factory):
    return build_synthetic(tmp_path_factory.mktemp("ngafid"))


def inputs(syn):
    return card.load_inputs(syn.inspect_json, syn.splits_json, CHANNELS_YAML)


@pytest.fixture(scope="module")
def text(syn):
    return card.render(inputs(syn))


# ------------------------------------------------------------------ parsing the card


def sections(md: str) -> dict:
    parts = re.split(r"^## (\d)\. ", md, flags=re.M)
    return {int(parts[i]): parts[i + 1] for i in range(1, len(parts), 2)}


def rows_of(md: str) -> list:
    """Every table row of a markdown text as a list of cells. Separator rows are dropped."""
    out = []
    for line in md.splitlines():
        if line.startswith("|") and not re.fullmatch(r"\|(---\|)+", line):
            out.append([c.strip() for c in line.strip().strip("|").split(" | ")])
    return out


def row_for(md: str, first_cell: str, nth: int | None = None) -> list:
    """The one table row that starts with first_cell. With nth, the nth such row."""
    hits = [r for r in rows_of(md) if r and r[0] == first_cell]
    if nth is not None:
        return hits[nth]
    assert len(hits) == 1, (first_cell, hits)
    return hits[0]


def n(x) -> str:
    return card.num(float(x) if isinstance(x, (np.floating, float)) else int(x))


# ------------------------------------------------------------------ G1.2 on the synthetic data


def test_the_card_has_the_five_checklist_sections_in_order(text):
    sec = sections(text)
    assert list(sec) == [0, 1, 2, 3, 4, 5, 6, 7]
    heads = re.findall(r"^## \d\. (.*)$", text, flags=re.M)
    assert heads[1].startswith("Item 1:") and heads[2].startswith("Item 2:") and heads[3].startswith("Item 3:")
    assert heads[4].startswith("Item 4:") and heads[5].startswith("Item 5:")


def test_each_checklist_section_holds_numbers(text):
    sec = sections(text)
    for k in range(1, 6):
        assert len(re.findall(r"\| -?\d", sec[k])) >= 5, k


def test_item1_lists_every_header_column(text, syn):
    s1 = sections(text)[1]
    first, second = s1.split("### 2days header")
    for df, part in ((syn.all_hdr, first), (syn.two_hdr, second)):
        listed = [r[0] for r in rows_of(part) if r and r[0].startswith("`") and len(r) == 6]
        assert listed == [f"`{c}`" for c in df.columns]


def test_item1_named_columns(text, syn):
    s1 = sections(text)[1].split("### Named columns")[1]
    air = row_for(s1, "Anonymized aircraft ID column")
    evt = row_for(s1, "Maintenance-event ID column")
    spl = row_for(s1, "Predefined split or fold column")
    assert air[1:] == ["none", "none"] and evt[1:] == ["none", "none"]
    assert spl[1] == "none" and spl[2].startswith("present: `fold`")
    folds = syn.two_hdr["fold"].value_counts().sort_index()
    assert ". values " + ", ".join(f"{k}: {v}" for k, v in folds.items()) in spl[2]

    for name, h_all, h_two in (
        ("date_diff", syn.all_hdr, syn.two_hdr),
        ("flight_length", syn.all_hdr, syn.two_hdr),
        ("number_flights_before", syn.all_hdr, syn.two_hdr),
    ):
        r = row_for(s1, f"`{name}`")
        for cell, df in ((r[1], h_all), (r[2], h_two)):
            if name in df.columns:
                assert cell.startswith(f"present. min {n(df[name].min())}, max {n(df[name].max())}, null 0"), (name, cell)
            else:
                assert cell == "absent", (name, cell)
    # number_flights_before exists in the all_flights header only
    assert row_for(s1, "`number_flights_before`")[2] == "absent"
    assert "Table P1-A applied to the 2days header: row 3." in s1


def test_item2_label_encoding(text, syn):
    s2 = sections(text)[2]
    a, t = syn.all_hdr, syn.two_hdr
    ba_all = a["before_after"].value_counts().sort_index()
    ba_two = t["before_after"].value_counts().sort_index()
    r_all, r_two = row_for(s2, "all_flights"), row_for(s2, "2days")
    assert r_all[2] == ", ".join(f"{k}: {v}" for k, v in ba_all.items())
    assert r_two[2] == ", ".join(f"{k}: {v}" for k, v in ba_two.items())
    # the mapping: 2days 0 is after, 2days 1 is before. Computed here by a merge.
    m = t.merge(a, on="Master Index", suffixes=("_2", "_all"))
    for v in (0, 1):
        sub = m[m["before_after_2"] == v]["before_after_all"].value_counts()
        assert len(sub) == 1
        assert row_for(s2, f"`{v}`")[1] == ", ".join(f"{k}: {c}" for k, c in sub.items())
    assert "All_flights labels that no 2days flight carries: `same`." in s2


def test_item2_class_table(text, syn):
    s2 = sections(text)[2].split("### Flight class in the 2days header")[1].split("### Predefined fold")[0]
    t = syn.two_hdr
    vc = t["target_class"].value_counts()
    assert f"Value 0: {vc[0]} flights. `before_after` = 0: {(t['before_after'] == 0).sum()} flights. Equal: yes." in s2
    for k in sorted(set(t["class"])):
        r = row_for(s2, str(k))
        assert r[1] == f"issue {k}" and r[2] == str(vc[k])
    ct = row_for(sections(text)[2], "issue 1")  # the label by before_after table, all_flights header
    assert ct[-1] == str(int((syn.all_hdr["label"] == "issue 1").sum()))


def test_item3_channels(text, syn):
    s3 = sections(text)[3]
    cfg = yaml.safe_load(CHANNELS_YAML.read_text())
    assert "Parquet columns: 26. Mapped channels: 23. Excluded columns: 3." in s3
    assert "Columns neither mapped nor excluded: 0." in s3
    assert "monitoring 16, mixed 2, operational 5" in s3
    for i, c in enumerate(cfg["channels"]):
        r = row_for(s3, str(i))
        assert r[1] == f"`{c['name']}`" and r[2] == c["group"] and r[3] == "double" and r[4] == c["unit"]
        assert r[5] == c["g1000_unit"] and len(r) == 7
    assert "Units in the parquet metadata: none." in s3
    assert "**cited from the G1000 log format. NGAFID does not state units.**" in s3
    assert cfg["units_source"]["url"] in s3 and "Not established: No NGAFID document says" in s3
    for e in ("Master Index", "timestep", "cluster"):
        assert f"`{e}`" in s3
    assert "`cluster` has 3 distinct values. The most distinct values within one flight: 1. The all_flights header has 3 distinct labels." in s3


def test_item4_flight_length(text, syn):
    s4 = sections(text)[4]
    med_h = float(np.median(syn.two_hdr["flight_length"]))
    med_all = float(np.median(syn.lengths))
    r_all = row_for(s4, "all_flights header `flight_length`", 0)
    r_rows = row_for(s4, "parquet rows per flight (all flights)", 0)
    r_two = row_for(s4, "2days header `flight_length`", 0)
    assert r_all[1] == str(N_FLIGHTS) and r_rows[1] == str(N_FLIGHTS) and r_two[1] == str(len(syn.two_hdr))
    # columns: Source, n, mean, std, min, q0.01 ... q0.99, max
    assert r_all[4] == n(syn.lengths.min()) and r_all[-1] == n(syn.lengths.max())
    assert r_rows[4:] == r_all[4:] and r_rows[2:4] == r_all[2:4]
    assert r_all[2] == card.num(round(float(syn.lengths.mean()), 6))
    assert r_all[8] == card.num(round(med_all, 6))  # q0.5
    assert r_two[8] == card.num(round(med_h, 6))
    med = row_for(s4, "all_flights header `flight_length`", 1)  # the median table follows the length table
    assert len(med) == 4 and med[1] == card.num(round(med_all, 6)) and med[2] == f"{med_all / 3600:.2f}"
    assert med[3] == f"{med_all / 3600 / 1.0:.2f}"
    assert "1 row = 1 s" in s4


def test_item5_missingness(text, syn):
    s5 = sections(text)[5]
    total_nan = 0
    for c, bad in syn.nan_counts.items():
        r = row_for(s5, f"`{c}`")
        assert r[1] == str(syn.total_rows) and r[2] == str(bad) and r[3] == f"{100.0 * bad / syn.total_rows:.3f}", (c, r)
        total_nan += bad
    cells = syn.total_rows * len(syn.nan_counts)
    assert f"{total_nan} of {cells} values, {100.0 * total_nan / cells:.3f} %." in s5


def test_item5_lists_channels_above_one_percent(text, syn):
    s5 = sections(text)[5]
    over = [c for c, bad in syn.nan_counts.items() if 100.0 * bad / syn.total_rows > 1.0]
    line = [ln for ln in s5.splitlines() if ln.startswith("Channels above")][0]
    assert all(c in line for c in over) and over  # the synthetic rates reach 4.4 %


def test_summary_numbers(text, syn):
    s0 = sections(text)[0]
    assert row_for(s0, "Flights in the all_flights header")[1] == str(N_FLIGHTS)
    assert row_for(s0, "Benchmark subset (2days): flights in the header")[1] == str(len(syn.two_hdr))
    assert row_for(s0, "Benchmark subset: flights in the splits file")[1] == str(len(syn.two_hdr))
    assert row_for(s0, "Benchmark subset: issue classes (class 0 not counted)")[1] == "3"
    assert row_for(s0, "Group key")[1] == "predefined (Table P1-A row 3)"
    assert row_for(s0, "HOLDOUT flights")[1] == str((syn.two_hdr["fold"] == 0).sum())
    assert row_for(s0, "DEV flights")[1] == str((syn.two_hdr["fold"] != 0).sum())
    assert row_for(s0, "Parquet rows equal to header flight_length")[1] == f"{N_FLIGHTS} of {N_FLIGHTS} flights"


def test_limits_section(text):
    s6 = sections(text)[6]
    assert "no aircraft ID and no maintenance-event ID column" in s6
    assert "units come from the G1000 log format, not from NGAFID" in s6
    assert "sign of `date_diff`" in s6


def test_header_table_min_and_max(text, syn):
    s1 = sections(text)[1]
    first, second = s1.split("### 2days header")
    for df, part in ((syn.all_hdr, first), (syn.two_hdr, second)):
        for col in ("date_diff", "flight_length"):
            r = row_for(part, f"`{col}`", 0)
            assert r[4] == n(df[col].min()) and r[5] == n(df[col].max()), (col, r)
        r = row_for(part, "`Master Index`", 0)
        assert r[3] == "0"


def test_item4_quantile_columns(text, syn):
    s4 = sections(text)[4]
    r = row_for(s4, "all_flights header `flight_length`", 0)
    qs = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    for k, q in enumerate(qs):
        assert r[5 + k] == card.num(round(float(np.quantile(syn.lengths, q)), 6)), (q, r)


def test_the_inputs_table_holds_the_checksums_of_the_inputs(text, syn):
    import hashlib

    top = text.split("## 0.")[0]
    for rel, path in (
        ("docs/inspect_ngafid.json", syn.inspect_json),
        ("data/splits/ngafid_splits.json", syn.splits_json),
        ("configs/channels_ngafid.yaml", CHANNELS_YAML),
    ):
        r = row_for(top, f"`{rel}`")
        assert r[1] == hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def test_target_class_zero_that_differs_from_before_after_zero_is_reported(syn):
    d = copy.deepcopy(inputs(syn))
    d["insp"]["two_days"]["header"]["value_counts"]["target_class"]["0"] += 1
    md = card.render(d)
    assert "Equal: no." in md and "Equal: yes." not in md


# ------------------------------------------------------------------ the card follows the inputs


def test_the_card_is_deterministic(syn, text):
    assert card.render(inputs(syn)) == text


def test_a_changed_number_in_the_json_changes_the_card(syn, text):
    d = inputs(syn)
    d2 = copy.deepcopy(d)
    ch = next(c for c in d2["insp"]["parquet"]["columns"] if c["name"] == "E1 RPM")
    ch["n_nan_or_null"] += 7777
    d2["insp"]["parquet"]["flights"]["n_flights"] = 123456
    d2["insp"]["parquet"]["flights"]["rows_per_flight"]["quantiles"]["0.5"] = 4321.5
    new = card.render(d2)
    assert new != text
    assert str(ch["n_nan_or_null"]) in row_for(sections(new)[5], "`E1 RPM`")
    assert row_for(sections(new)[0], "Flights in the parquet files")[1].startswith("123456 (")
    assert row_for(sections(new)[4], "parquet rows per flight (all flights)", 0)[8] == "4321.5"


def test_an_aircraft_id_column_is_reported(syn):
    d = copy.deepcopy(inputs(syn))
    for h in (d["insp"]["header"], d["insp"]["two_days"]["header"]):
        h["columns"].append({"name": "aircraft_id", "dtype": "int64", "n_unique": 9, "n_null": 0, "stats": {"n": 5, "min": 1.0, "max": 9.0}})
    md = card.render(d)
    air = row_for(sections(md)[1], "Anonymized aircraft ID column")
    assert air[1:] == ["present: `aircraft_id`", "present: `aircraft_id`"]
    assert "Table P1-A applied to the 2days header: row 1." in md
    assert "no aircraft ID and no maintenance-event ID column" not in md


def test_an_event_id_column_is_reported(syn):
    d = copy.deepcopy(inputs(syn))
    d["insp"]["two_days"]["header"]["columns"].append({"name": "event_id", "dtype": "int64", "n_unique": 9, "n_null": 0})
    md = card.render(d)
    assert row_for(sections(md)[1], "Maintenance-event ID column")[2] == "present: `event_id`"
    assert "Table P1-A applied to the 2days header: row 2." in md


def test_a_missing_fold_column_is_reported(syn):
    d = copy.deepcopy(inputs(syn))
    h = d["insp"]["two_days"]["header"]
    h["columns"] = [c for c in h["columns"] if c["name"] != "fold"]
    md = card.render(d)
    assert row_for(sections(md)[1], "Predefined split or fold column")[2] == "none"
    assert "Table P1-A applied to the 2days header: row 4." in md


def test_a_channel_missing_from_the_parquet_is_reported(syn):
    d = copy.deepcopy(inputs(syn))
    d["insp"]["parquet"]["columns"] = [c for c in d["insp"]["parquet"]["columns"] if c["name"] != "OAT"]
    md = card.render(d)
    assert "Mapped or excluded names that are not parquet columns: 1 (OAT)." in sections(md)[3]
    assert row_for(sections(md)[5], "`OAT`")[1:] == ["absent", "absent", "absent"]


def test_an_unmapped_parquet_column_is_reported(syn):
    d = copy.deepcopy(inputs(syn))
    d["insp"]["parquet"]["columns"].append({"name": "E1 CHT5", "arrow_type": "double", "is_id": False, "n_rows": 1, "n_nan_or_null": 0, "nan_rate": 0.0})
    assert "Columns neither mapped nor excluded: 1 (E1 CHT5)." in sections(card.render(d))[3]


def test_the_sign_of_date_diff_is_stated_only_if_the_json_has_the_cross_tabulation(syn):
    d = copy.deepcopy(inputs(syn))
    d["insp"]["header"]["crosstabs"]["date_diff_by_before_after"] = {"-1": {"before": 3}}
    assert "sign of `date_diff`" not in sections(card.render(d))[6]


def test_units_in_the_metadata_would_be_shown(syn):
    d = copy.deepcopy(inputs(syn))
    d["insp"]["parquet"]["units_in_metadata"] = {"IAS": "kt"}
    assert 'Units in the parquet metadata: {"IAS": "kt"}.' in sections(card.render(d))[3]


# ------------------------------------------------------------------ the script


def run_card(syn, *extra, out=None):
    out = out or syn.base / "card.md"
    return subprocess.run(
        [sys.executable, str(MAKE_CARD), "--inspect", str(syn.inspect_json), "--splits", str(syn.splits_json),
         "--channels", str(CHANNELS_YAML), "--out", str(out), *extra],
        capture_output=True, text=True,
    )  # fmt: skip


def test_script_writes_the_same_card_and_check_agrees(syn, text, tmp_path):
    out = tmp_path / "card.md"
    r = run_card(syn, out=out)
    assert r.returncode == 0, r.stderr
    assert out.read_text() == text
    assert run_card(syn, "--check", out=out).returncode == 0
    out.write_text(text.replace("Item 4", "Item four"))
    r = run_card(syn, "--check", out=out)
    assert r.returncode == 1 and "differs" in r.stderr
    assert run_card(syn, "--check", out=tmp_path / "none.md").returncode == 1


def test_script_does_not_overwrite_a_different_card_without_force(syn, text, tmp_path):
    out = tmp_path / "card.md"
    out.write_text("hand edit\n")
    r = run_card(syn, out=out)
    assert r.returncode == 1 and "Use --force" in r.stderr
    assert out.read_text() == "hand edit\n"
    assert run_card(syn, "--force", out=out).returncode == 0
    assert out.read_text() == text


def test_script_replaces_an_empty_card(syn, text, tmp_path):
    out = tmp_path / "card.md"
    out.write_text("")
    assert run_card(syn, out=out).returncode == 0
    assert out.read_text() == text


def test_script_stops_on_a_missing_input(syn, tmp_path):
    r = subprocess.run(
        [sys.executable, str(MAKE_CARD), "--inspect", str(tmp_path / "nope.json"), "--splits", str(syn.splits_json),
         "--channels", str(CHANNELS_YAML), "--out", str(tmp_path / "c.md")],
        capture_output=True, text=True,
    )  # fmt: skip
    assert r.returncode == 1 and "not found" in r.stderr and not (tmp_path / "c.md").exists()


def test_script_stops_when_the_json_has_no_2days_part(syn, tmp_path):
    j = json.loads(syn.inspect_json.read_text())
    j["two_days"] = None
    p = tmp_path / "i.json"
    p.write_text(json.dumps(j))
    r = subprocess.run(
        [sys.executable, str(MAKE_CARD), "--inspect", str(p), "--splits", str(syn.splits_json),
         "--channels", str(CHANNELS_YAML), "--out", str(tmp_path / "c.md")],
        capture_output=True, text=True,
    )  # fmt: skip
    assert r.returncode == 1 and "two_days" in r.stderr


def test_section_7_lists_published_statements_with_sources(text):
    s7 = sections(text)[7]
    rows = [r for r in rows_of(s7) if len(r) == 3][1:]  # drop the header row
    assert [r[0] for r in rows] == [
        "Sampling rate", "Units", "Benchmark subset", "Labels", "Missing values", "Issue types",
        "Normalization", "Folds", "date_diff", "Aircraft and engine", "Row order",
    ]  # fmt: skip
    for item, statement, source in rows:
        assert statement and source, item
        assert any(k in source for k in ("arXiv", "README", "Zenodo", "GPSBabel")), (item, source)
    by = {r[0]: r for r in rows}
    assert by["Units"][1].startswith("Not stated")
    assert "GPSBabel" in by["Units"][2]
    assert "No source says that the released `fold` column is disjoint in aircraft" in by["Folds"][1]
    assert "not measured here" in s7 or "They are not measured here" in s7


def test_the_units_statement_is_not_claimed_for_ngafid(text):
    flat = " ".join(text.split())
    assert "NGAFID does not state units" in flat
    assert "units are assumed" not in flat.lower()


def test_script_stops_when_the_yaml_has_no_units_source(syn, tmp_path):
    cfg = yaml.safe_load(CHANNELS_YAML.read_text())
    del cfg["units_source"]
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    with pytest.raises(SystemExit):
        card.load_inputs(syn.inspect_json, syn.splits_json, p)


def test_script_stops_when_a_channel_has_no_g1000_unit(syn, tmp_path):
    cfg = yaml.safe_load(CHANNELS_YAML.read_text())
    del cfg["channels"][3]["g1000_unit"]
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    with pytest.raises(SystemExit):
        card.load_inputs(syn.inspect_json, syn.splits_json, p)


def test_the_card_has_no_date_and_no_host_name(text):
    assert not re.search(r"20\d\d-\d\d-\d\d", text)
    assert "/home/" not in text and "/tmp/" not in text


# ------------------------------------------------------------------ the real files (skipped if absent)

real = pytest.mark.skipif(
    not (REAL_INSPECT.exists() and REAL_SPLITS.exists() and REAL_CARD.exists()),
    reason="the real inspect JSON, splits JSON, or data card is not present",
)


@real
def test_real_card_equals_the_card_regenerated_from_the_json():
    d = card.load_inputs(REAL_INSPECT, REAL_SPLITS, CHANNELS_YAML)
    assert REAL_CARD.read_text() == card.render(d)


@real
def test_g1_2_real_card_gives_a_value_for_each_checklist_item():
    md = REAL_CARD.read_text()
    sec = sections(md)
    assert list(sec) == [0, 1, 2, 3, 4, 5, 6, 7]
    d = card.load_inputs(REAL_INSPECT, REAL_SPLITS, CHANNELS_YAML)
    insp = d["insp"]

    # item 1: the column list of both headers, and the six named columns with a verdict
    for key, part in (("header", sec[1].split("### 2days header")[0]), ("two_days", sec[1].split("### 2days header")[1])):
        h = insp["header"] if key == "header" else insp["two_days"]["header"]
        listed = [r[0] for r in rows_of(part) if len(r) == 6 and r[0].startswith("`")]
        assert listed == [f"`{c['name']}`" for c in h["columns"]]
    named = sec[1].split("### Named columns")[1]
    for look in ("Anonymized aircraft ID column", "Maintenance-event ID column", "Predefined split or fold column",
                 "`date_diff`", "`flight_length`", "`number_flights_before`"):  # fmt: skip
        r = row_for(named, look)
        assert r[1] and r[2]

    # item 2: counts for each before_after value in both headers, and the mapping between them
    ba_all = insp["header"]["value_counts"]["before_after"]
    ba_two = insp["two_days"]["header"]["value_counts"]["before_after"]
    assert row_for(sec[2], "all_flights")[2] == ", ".join(f"{k}: {v}" for k, v in ba_all.items())
    assert row_for(sec[2], "2days")[2] == ", ".join(f"{k}: {v}" for k, v in ba_two.items())
    for v in ba_two:
        assert row_for(sec[2], f"`{v}`")[1] != "none"

    # item 3: 23 channels with a group and a unit, no unmapped column
    chan_rows = [r for r in rows_of(sec[3]) if len(r) == 7 and r[0].isdigit()]
    assert len(chan_rows) == 23 and all(r[2] and r[4] and r[5] for r in chan_rows)
    assert "Columns neither mapped nor excluded: 0." in sec[3]
    assert "Mapped or excluded names that are not parquet columns: 0." in sec[3]

    # item 4: a median for each of the three sources
    for name in ("all_flights header `flight_length`", "parquet rows per flight (all flights)", "2days header `flight_length`"):
        for nth in (0, 1):  # the length table and the median table
            r = row_for(sec[4], name, nth)
            assert "n/a" not in r, r

    # item 5: a numeric rate for each of the 23 channels
    for c in yaml.safe_load(CHANNELS_YAML.read_text())["channels"]:
        r = row_for(sec[5], f"`{c['name']}`")
        assert re.fullmatch(r"\d+\.\d{3}", r[3]), r
