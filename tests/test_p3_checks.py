"""G3.4. Fold bookkeeping (train/checks.py) on a synthetic store, and on the real files when they are present."""
import copy
from types import SimpleNamespace

import pytest

from tests.p3_synth import make_store
from train import checks


def test_clean_store_passes_all_eight_folds():
    rows = checks.check_all(make_store())
    assert len(rows) == 8
    dev0 = rows[0]
    assert dev0["val_groups"] == [1] and 1 not in dev0["train_groups"]
    assert rows[4]["groups_in_both_parts"]  # RANDOM folds share groups by design. Shown, not an error.


def test_a_val_group_in_train_fails():
    s = make_store()
    train_flight = s.splits["dev_folds"]["1"][0]  # a TRAIN flight of DEV fold 0 (group 2)
    s.headers[train_flight] = SimpleNamespace(fold=1)  # it now has the group of the VAL part
    with pytest.raises(AssertionError, match="are in the TRAIN part"):
        checks.check_fold(s, "dev", 0)


def test_a_flight_in_train_and_val_fails(monkeypatch):
    s = make_store()
    monkeypatch.setattr(checks.ng, "fold_split", lambda sp, kind, k: ([1, 2, 3, 7], [3, 8]))
    with pytest.raises(AssertionError, match="both TRAIN and VAL"):
        checks.check_fold(s, "random", 0)


def test_overlapping_val_parts_fail():
    s = make_store()
    s.splits = copy.deepcopy(s.splits)
    s.splits["random_folds"]["1"] = s.splits["random_folds"]["1"] + [s.splits["random_folds"]["0"][0]]
    with pytest.raises(AssertionError, match="overlap"):
        checks.check_fold(s, "random", 1)


def test_val_parts_that_do_not_cover_dev_fail():
    s = make_store()
    s.splits = copy.deepcopy(s.splits)
    s.splits["random_folds"]["3"] = s.splits["random_folds"]["3"][:-1]
    with pytest.raises(AssertionError, match="not DEV"):
        checks.check_fold(s, "random", 3)


def test_holdout_flight_in_a_part_fails():
    s = make_store()
    s.splits = copy.deepcopy(s.splits)
    s.splits["dev_folds"]["2"] = s.splits["dev_folds"]["2"] + [s.splits["holdout"][0]]
    with pytest.raises(AssertionError):
        checks.check_fold(s, "dev", 2)


def test_wrong_val_group_fails():
    s = make_store()
    s.splits = copy.deepcopy(s.splits)
    s.splits["dev_fold_to_predefined_fold"]["0"] = 3
    with pytest.raises(AssertionError, match="splits file says"):
        checks.check_fold(s, "dev", 0)


def test_assert_no_holdout():
    s = make_store()
    checks.assert_no_holdout(s.dev, s)
    with pytest.raises(PermissionError):
        checks.assert_no_holdout(list(s.dev) + [s.splits["holdout"][0]], s)


def test_real_folds_pass_when_the_data_is_present():
    ng = pytest.importorskip("data.ngafid")
    try:
        store = ng.NgafidStore()
    except Exception as e:  # no header or splits file in this checkout
        pytest.skip(f"real store not available: {e}")
    assert len(checks.check_all(store)) == 8
