"""P8.2, P8.3 (DEC-61). The two control variants, the checks of their input, the run ids and the launcher. No training here (see test_p8b_train.py)."""
import pickle

import numpy as np
import pytest

from audit.p8_plant import TransformedDataset
from train import run_p8 as rp
from train import train_p8 as tp

OP = [18, 19, 20, 21, 22]
MIX = [6, 9]
MON = [i for i in range(23) if i not in OP and i not in MIX]
GROUPS = {"operational": OP, "monitoring": MON, "mixed": MIX}
SPEC = {"model": "A1x_d64_m1", "lr": 0.001, "batch_size": 16, "n_params": 208980}


def make_item(mi, t=40, seed=0):
    rng = np.random.default_rng(1000 * seed + mi)
    x = rng.normal(size=(t, 23)).astype(np.float32)
    miss = rng.random((t, 23)) < 0.1
    x[miss] = 0.0
    return {"x": x, "miss": miss, "phase": rng.integers(0, 6, size=t).astype(np.int64), "y_binary": int(mi % 2), "y_class": int(1 + mi % 19) if mi % 2 else 0,
            "master_index": int(mi), "fold": 2}


class Base:
    def __init__(self, ids):
        self.ids = list(ids)

    def __len__(self):
        return len(self.ids)

    def item(self, mi):
        return make_item(mi)

    def __getitem__(self, i):
        return self.item(self.ids[i])


# ---------------------------------------------------------------------------------------------- channels
def test_oponly_masks_monitoring_and_mixed_and_keeps_operational():
    assert tp.mask_channel_ids("oponly", GROUPS) == sorted(MON + MIX)
    assert tp.kept_channel_ids("oponly", GROUPS) == OP
    assert len(tp.mask_channel_ids("oponly", GROUPS)) == 18


def test_mononly_masks_operational_and_keeps_the_rest():
    assert tp.mask_channel_ids("mononly", GROUPS) == OP
    assert tp.kept_channel_ids("mononly", GROUPS) == sorted(MON + MIX)


def test_unknown_variant_and_empty_mask_stop():
    with pytest.raises(KeyError):
        tp.mask_channel_ids("nope", GROUPS)
    with pytest.raises(ValueError):
        tp.mask_channel_ids("mononly", {"operational": [], "monitoring": MON, "mixed": MIX})


def test_phase_is_zeroed_only_for_the_monitoring_only_model():
    assert tp.VARIANTS["mononly"]["zero_phase"] is True and tp.VARIANTS["oponly"]["zero_phase"] is False
    assert tp.VARIANTS["oponly"]["task"] == "P8.2" and tp.VARIANTS["mononly"]["task"] == "P8.3"


def test_run_id_spelling():
    assert tp.run_id(SPEC, "oponly", 0) == "A1x_d64_m1_oponly_lr1e-3_dev0_s0"
    assert tp.run_id(SPEC, "mononly", 1, 0) == "A1x_d64_m1_mononly_lr1e-3_dev1_s0"
    assert tp.run_id(SPEC, "mononly", 1, 0, smoke=True) == "smoke_A1x_d64_m1_mononly_lr1e-3_dev1_s0"


# ---------------------------------------------------------------------------------------------- the transform
@pytest.mark.parametrize("variant", ["oponly", "mononly"])
def test_control_fn_is_picklable_and_masks(variant):
    fn = pickle.loads(pickle.dumps(tp.control_fn(variant, GROUPS)))
    a = make_item(3)
    b = fn(a)
    masked, kept = tp.mask_channel_ids(variant, GROUPS), tp.kept_channel_ids(variant, GROUPS)
    assert (b["x"][:, masked] == 0).all() and b["miss"][:, masked].all()
    assert np.array_equal(b["x"][:, kept], a["x"][:, kept]) and np.array_equal(b["miss"][:, kept], a["miss"][:, kept])
    assert (b["phase"] == 0).all() == tp.VARIANTS[variant]["zero_phase"]
    assert b["x"].shape == a["x"].shape and b["y_binary"] == a["y_binary"] and b["master_index"] == a["master_index"]


@pytest.mark.parametrize("variant", ["oponly", "mononly"])
def test_verify_transform_accepts_the_right_transform(variant):
    base = Base(range(50))
    wrapped = TransformedDataset(base, tp.control_fn(variant, GROUPS))
    assert tp.verify_transform(base, wrapped, variant, GROUPS) == 8


def test_verify_transform_sees_a_wrong_channel_set():
    base = Base(range(20))
    wrong = TransformedDataset(base, tp.control_fn("mononly", GROUPS))  # the monitoring-only transform given to the operational-only check
    with pytest.raises(AssertionError):
        tp.verify_transform(base, wrong, "oponly", GROUPS)


def test_verify_transform_sees_a_phase_that_was_not_zeroed():
    base = Base(range(20))
    wrapped = TransformedDataset(base, tp.control_fn("oponly", GROUPS))  # oponly keeps the phase
    with pytest.raises(AssertionError):
        tp.verify_transform(base, wrapped, "mononly", GROUPS)


def test_verify_transform_sees_a_changed_kept_channel_and_a_missing_flag():
    base = Base(range(20))
    good = tp.control_fn("oponly", GROUPS)

    def bad_value(item):
        out = good(item)
        out["x"][:, OP[0]] += 1.0
        return out

    def bad_flag(item):
        out = good(item)
        out["miss"][:, MON[0]] = False
        return out

    for fn in (bad_value, bad_flag):
        with pytest.raises(AssertionError):
            tp.verify_transform(base, TransformedDataset(base, fn), "oponly", GROUPS)


def test_verify_transform_sees_an_all_zero_input():
    class Zero(Base):
        def item(self, mi):
            it = make_item(mi)
            it["x"][:] = 0.0
            return it

    base = Zero(range(10))
    with pytest.raises(AssertionError):
        tp.verify_transform(base, TransformedDataset(base, tp.control_fn("oponly", GROUPS)), "oponly", GROUPS)


# ---------------------------------------------------------------------------------------------- the batch
torch = pytest.importorskip("torch")
pytest.importorskip("data.datasets")


def tgroups():
    return {g: torch.tensor(ix) for g, ix in GROUPS.items()}


def batch_of(variant, ids=(1, 2, 3, 4), fn=None):
    from data.datasets import collate_ngafid

    ds = TransformedDataset(Base(ids), fn if fn is not None else tp.control_fn(variant, GROUPS))
    return collate_ngafid([ds[i] for i in range(len(ds))])


@pytest.mark.parametrize("variant", ["oponly", "mononly"])
def test_check_control_batch_accepts(variant):
    assert tp.check_control_batch(batch_of(variant), tgroups(), variant)


def test_check_control_batch_sees_a_value_a_flag_and_a_phase():
    g = tgroups()
    b = batch_of("oponly")
    b["x"][0, 0, MON[0]] = 1.0
    with pytest.raises(AssertionError):
        tp.check_control_batch(b, g, "oponly")
    b = batch_of("oponly")
    b["miss"][1, 3, MIX[0]] = False
    with pytest.raises(AssertionError):
        tp.check_control_batch(b, g, "oponly")
    b = batch_of("mononly")
    b["phase"][0, 0] = 2
    with pytest.raises(AssertionError):
        tp.check_control_batch(b, g, "mononly")


def test_check_control_batch_ignores_the_padding():
    from data.datasets import collate_ngafid

    fn = tp.control_fn("oponly", GROUPS)
    items = [fn(make_item(1, t=20)), fn(make_item(2, t=45))]
    b = collate_ngafid(items)
    assert not bool(b["miss"][0, 30:, :].any())  # padded steps are "no step", not missing; the check must not count them
    assert tp.check_control_batch(b, tgroups(), "oponly")


# ---------------------------------------------------------------------------------------------- the launcher
def test_stage_runs_order_and_content():
    runs = rp.stage_runs("controls")
    assert [(r["variant"], r["fold"]) for r in runs] == [("oponly", 0), ("mononly", 0), ("oponly", 1), ("mononly", 1)]
    assert all(r["seed"] == 0 and r["kind"] == "dev" for r in runs)
    with pytest.raises(ValueError):
        rp.stage_runs("1")


def test_command_line(tmp_path):
    r = rp.stage_runs("controls")[1]
    c = rp.command(r, tmp_path, python="py", workers=2)
    assert c[:3] == ["py", "-m", "train.train_p8"]
    assert c[c.index("--variant") + 1] == "mononly" and c[c.index("--fold") + 1] == "0" and c[c.index("--seed") + 1] == "0"
    assert c[c.index("--runs-root") + 1] == str(tmp_path) and c[c.index("--num-workers") + 1] == "2"
    assert "--num-workers" not in rp.command(r, tmp_path, python="py", workers=0)


def test_run_state_and_status(tmp_path, capsys):
    runs = rp.stage_runs("controls")
    rid0 = rp.rid_of(SPEC, runs[0])
    rid1 = rp.rid_of(SPEC, runs[1])
    (tmp_path / rid0).mkdir()
    (tmp_path / rid0 / "config.yaml").write_text("a: 1\n")
    (tmp_path / rid1).mkdir()
    (tmp_path / rid1 / "metrics.json").write_text('{"val": {"auroc": 0.61}, "epochs_run": 9, "train_gpu_hours": 0.5, "stop_reason": "early_stop"}')
    assert rp.run_state(tmp_path, rid0) == "partial" and rp.run_state(tmp_path, rid1) == "complete" and rp.run_state(tmp_path, "x") == "todo"
    assert rp.print_status(tmp_path, SPEC, runs) == 1
    out = capsys.readouterr().out
    assert "A1x_d64_m1_mononly_lr1e-3_dev0_s0" in out and "0.6100" in out and "1 of 4 complete." in out


def test_dry_run_prints_four_commands(capsys, tmp_path):
    assert rp.main(["--stage", "controls", "--dry-run", "--runs-root", str(tmp_path)]) == 0
    lines = [ln for ln in capsys.readouterr().out.splitlines() if "train.train_p8" in ln]
    assert len(lines) == 4 and "--variant oponly --fold 0" in lines[0] and "--variant mononly --fold 1" in lines[3]


# ---------------------------------------------------------------------------------------------- the run script
def test_run_script_syntax_and_steps():
    import subprocess
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "run_p8b.sh"
    text = path.read_text(encoding="utf-8")
    assert subprocess.run(["bash", "-n", str(path)]).returncode == 0
    worker = [text.index(k) for k in ("-m audit.p8_prep dtw --fold 0", "-m train.run_p8 --stage controls", "-m audit.p8_controls", "git add -f")]
    assert worker == sorted(worker)  # in the background: DTW, the runs, the record, the commit
    front = [text.index(k) for k in ("-m train.train_p8", "--smoke", "nohup")]
    assert front == sorted(front) and front[0] > worker[-1]  # in the foreground: the smoke runs, then the background job starts
    assert "docs/results/P8B_controls.json" in text and "refs/tags/lock-P7" in text and "'^## DEC-61$'" in text
    assert "git commit -q -F - -- \"$RECORD\"" in text  # the commit takes the record by path only
