"""P1 split checks (G1.3) and unit tests of scripts/make_splits_ngafid.py.

The first group of tests uses a synthetic header with the columns of the NGAFID 2days header.
The second group reads the real header and the real splits file. It is skipped when they are absent.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import make_splits_ngafid as ms

ROOT = Path(__file__).resolve().parents[1]
CONSTANTS = ROOT / "configs" / "plan_constants.yaml"
REAL_HEADER = ROOT / "data" / "raw" / "ngafid" / "2days" / "flight_header.csv"
REAL_SPLITS = ROOT / "data" / "splits" / "ngafid_splits.json"

COLUMNS = [
    "Master Index", "before_after", "date_diff", "flight_length", "label", "hierarchy",
    "fold", "class", "target_class", "hclass", "number_flights_before",
]


def synth_header(n=1500, seed=3) -> pd.DataFrame:
    """A header like the 2days header: 19 classes, a skewed class mix, 5 predefined folds."""
    rng = np.random.default_rng(seed)
    w = np.array([1.0] * 9 + [14.0] + [2.0] + [0.5] * 2 + [7.0] + [2.0] * 2 + [0.5] + [1.5] * 2)
    cls = rng.choice(np.arange(1, 20), size=n, p=w / w.sum())
    before = rng.integers(0, 2, size=n)
    fold = np.tile(np.arange(5), n // 5 + 1)[:n]
    rng.shuffle(fold)
    ids = np.sort(rng.choice(np.arange(1, 40000), size=n, replace=False))
    df = pd.DataFrame(
        {
            "Master Index": ids,
            "before_after": before,
            "date_diff": np.where(before == 1, -1, 1),
            "flight_length": rng.integers(600, 20000, size=n).astype(float),
            "label": [f"issue {c}" for c in cls],
            "hierarchy": np.where(rng.random(n) < 0.6, None, "engine"),
            "fold": fold,
            "class": cls,
            "target_class": np.where(before == 1, cls, 0),
            "hclass": 0,
            "number_flights_before": -1,
        }
    )
    return df.sample(frac=1.0, random_state=1).reset_index(drop=True)  # shuffle the row order


@pytest.fixture()
def header_csv(tmp_path):
    p = tmp_path / "flight_header.csv"
    synth_header().to_csv(p, index=False)
    return p


def build(path):
    return ms.build(path, CONSTANTS, "synthetic/flight_header.csv", ms.sha256_of(path))


# ---------------------------------------------------------------- Table P1-A


def test_table_p1a_row3_for_the_2days_columns():
    assert ms.table_p1a(COLUMNS) == (3, ["fold"])


def test_table_p1a_order():
    assert ms.table_p1a(COLUMNS + ["aircraft_id"])[0] == 1
    assert ms.table_p1a(COLUMNS + ["event_id"])[0] == 2
    assert ms.table_p1a(COLUMNS + ["event_id", "tail_number"])[0] == 1  # the first true row wins
    assert ms.table_p1a([c for c in COLUMNS if c != "fold"])[0] == 4


def test_script_stops_when_row_3_does_not_apply(tmp_path, capsys):
    for extra, drop in (("aircraft_id", None), ("event_id", None), (None, "fold")):
        df = synth_header()
        if extra:
            df[extra] = 1
        if drop:
            df = df.drop(columns=drop)
        p = tmp_path / "h.csv"
        df.to_csv(p, index=False)
        with pytest.raises(SystemExit):
            build(p)
        assert "Table P1-A row" in capsys.readouterr().err


# ---------------------------------------------------------------- splits on the synthetic header


def test_holdout_and_dev_folds_come_from_the_predefined_folds(header_csv):
    out, _, df = build(header_csv)
    ids = df["Master Index"]
    assert out["group_key"] == "predefined"
    assert out["holdout"] == sorted(ids[df["fold"] == 0].tolist())
    for k in range(4):
        assert out["dev_folds"][str(k)] == sorted(ids[df["fold"] == k + 1].tolist())
    assert out["dev_fold_to_predefined_fold"] == {"0": 1, "1": 2, "2": 3, "3": 4}


def test_g13_disjoint_and_complete(header_csv):
    out, _, df = build(header_csv)
    ms.verify_splits(out, df["Master Index"])
    assert set(out["holdout"]).isdisjoint(out["dev"])
    folds = [set(v) for v in out["dev_folds"].values()]
    for i in range(4):
        for j in range(i + 1, 4):
            assert folds[i].isdisjoint(folds[j])
    rand = [set(v) for v in out["random_folds"].values()]
    assert set().union(*rand) == set(out["dev"])
    assert sum(len(r) for r in rand) == len(out["dev"])


def test_random_folds_are_stratified_by_flight_class(header_csv):
    out, _, df = build(header_csv)
    lab = df.set_index("Master Index")["target_class"]
    dev_counts = lab.loc[out["dev"]].value_counts()
    for k, part in out["random_folds"].items():
        got = lab.loc[part].value_counts()
        for c, n in dev_counts.items():
            assert abs(got.get(c, 0) - n / 4) <= 1, (k, c)


def test_random_folds_use_the_plan_rule(header_csv):
    """StratifiedKFold, 4 folds, shuffle, seed 0, over DEV flights sorted by id."""
    from sklearn.model_selection import StratifiedKFold

    out, _, df = build(header_csv)
    dev = df[df["fold"] != 0].sort_values("Master Index")
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=0)
    for k, (_, val) in enumerate(skf.split(np.zeros(len(dev)), dev["target_class"].to_numpy())):
        assert out["random_folds"][str(k)] == sorted(dev["Master Index"].iloc[val].tolist())


def test_output_is_deterministic_and_row_order_free(header_csv, tmp_path):
    out1, r1, df = build(header_csv)
    p2 = tmp_path / "shuffled.csv"
    df.sample(frac=1.0, random_state=9).to_csv(p2, index=False)
    out2, r2, _ = ms.build(p2, CONSTANTS, "synthetic/flight_header.csv", out1["source"]["header_sha256"])
    assert ms.render_json(out1) == ms.render_json(out2)
    assert r1 == r2
    json.loads(ms.render_json(out1))  # valid JSON


def test_r1_text_has_the_records(header_csv):
    out, r1, df = build(header_csv)
    assert "## R1.1" in r1 and "## R1.2" in r1
    assert f"| Flights | {len(df)} |" in r1
    assert "| Issue classes | 19 |" in r1
    assert f"| HOLDOUT | {len(out['holdout'])} |" in r1


# ---------------------------------------------------------------- header validation


def _not_one_to_one(d):
    cls = d["class"].where(d["class"] != 3, 2)  # the rows of class 3 join class 2 and keep their label
    return d.assign(**{"class": cls}).assign(target_class=np.where(d["before_after"] == 1, cls, 0))


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d.assign(fold=d["fold"].clip(upper=3)), "fold values are"),  # only folds 0..3
        (lambda d: d.assign(target_class=d["class"]), "target_class is not"),  # after-flights keep a class
        (_not_one_to_one, "not one to one"),
        (lambda d: pd.concat([d, d.iloc[:1]]), "duplicate"),  # duplicate id
        (lambda d: d.drop(columns="target_class"), "no column"),
    ],
)
def test_validate_header_stops(tmp_path, capsys, mutate, message):
    p = tmp_path / "h.csv"
    mutate(synth_header()).to_csv(p, index=False)
    with pytest.raises(SystemExit):
        build(p)
    assert message in capsys.readouterr().err


# ---------------------------------------------------------------- verify_splits catches leaks


def good_splits():
    return {
        "holdout": [1, 2],
        "dev": [3, 4, 5, 6],
        "dev_folds": {"0": [3], "1": [4], "2": [5], "3": [6]},
        "random_folds": {"0": [3, 4], "1": [5], "2": [6], "3": []},
    }


def test_verify_splits_accepts_a_good_set():
    ms.verify_splits(good_splits(), [1, 2, 3, 4, 5, 6])


@pytest.mark.parametrize(
    "tamper",
    [
        lambda s: s["dev_folds"].update({"1": [3]}),  # overlap and a lost flight
        lambda s: s.update(holdout=[1, 2, 3]),  # HOLDOUT and DEV intersect
        lambda s: s.update(dev=[3, 4, 5]),  # a flight is lost
        lambda s: s["random_folds"].update({"3": [6, 3]}),  # random folds overlap
    ],
)
def test_verify_splits_catches_a_leak(tamper):
    s = good_splits()
    tamper(s)
    with pytest.raises(AssertionError):
        ms.verify_splits(s, [1, 2, 3, 4, 5, 6])


# ---------------------------------------------------------------- the overwrite guard


def test_write_guarded(tmp_path):
    p = tmp_path / "x" / "out.txt"
    assert ms.write_guarded(p, "a\n", False) == "written"
    assert ms.write_guarded(p, "a\n", False) == "unchanged"
    with pytest.raises(SystemExit):
        ms.write_guarded(p, "b\n", False)
    assert p.read_text() == "a\n"
    assert ms.write_guarded(p, "b\n", True) == "written"


# ---------------------------------------------------------------- real files (skipped when absent)

real = pytest.mark.skipif(
    not (REAL_HEADER.exists() and REAL_SPLITS.exists()), reason="real NGAFID header or splits file absent"
)


@real
def test_real_g13_holdout_and_dev_groups_do_not_intersect():
    s = json.loads(REAL_SPLITS.read_text())
    ids = pd.read_csv(REAL_HEADER)["Master Index"]
    ms.verify_splits(s, ids)
    assert s["group_key"] == "predefined"


@real
def test_real_splits_follow_the_predefined_folds():
    s = json.loads(REAL_SPLITS.read_text())
    df = pd.read_csv(REAL_HEADER)
    assert s["holdout"] == sorted(df.loc[df["fold"] == 0, "Master Index"].tolist())
    for k in range(4):
        assert s["dev_folds"][str(k)] == sorted(df.loc[df["fold"] == k + 1, "Master Index"].tolist())


@real
def test_real_splits_file_is_reproducible_and_matches_the_header():
    df_digest = ms.sha256_of(REAL_HEADER)
    s = json.loads(REAL_SPLITS.read_text())
    assert s["source"]["header_sha256"] == df_digest
    out, _, _ = ms.build(REAL_HEADER, CONSTANTS, s["source"]["header"], df_digest)
    assert ms.render_json(out) == REAL_SPLITS.read_text()
