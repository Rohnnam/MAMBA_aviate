"""P6.7. scripts/build_p6_wsummaries.py on a made-up HDF5 file: the summaries, the order, the checks, and which arrays are read."""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
import p6c_synth as ps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_p6_wsummaries as bw  # noqa: E402


def args_for(w, tmp_path, *extra):
    return ["--raw-dir", str(w["root"] / "data" / "raw" / "ncmapss"), "--list", str(w["list"]), "--cache-dir", str(w["cache"]),
            "--splits", str(w["splits"]), "--manifest", str(tmp_path / "P6_inputs.sha256"), *extra]  # fmt: skip


@pytest.fixture(autouse=True)
def plain_checksum_reader(monkeypatch):
    """The checksum-list reader of the repository (scripts/ncmapss_checksums.py, scripts/inspect_ncmapss.py) takes only the real list, with all its
    subsets. These tests use a made-up list with one line, so inside the namespace of the script (bw.cks, bw.ins) the two functions that read the list
    are replaced by plain ones: read_list gives {file name: SHA-256} from the lines 'sha256 *name', subset_files gives {subset: file name} for the names
    that contain the subset name. hash_file, the readers of the HDF5 arrays and every check of the script stay the repository's own. The real list and the
    real reader are exercised by scripts/run_p6c.sh on the real file (DEC-53)."""

    def read_list(path):
        out = {}
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                sha, name = line.split(None, 1)
                out[name.strip().lstrip("*")] = sha
        return out

    def subset_files(listed, order):
        return {s: n for n in listed for s in order if s in n}

    monkeypatch.setattr(bw.cks, "read_list", read_list)
    monkeypatch.setattr(bw.ins, "subset_files", subset_files)


def make(tmp_path, name="w"):
    return ps.make_world(tmp_path / name, raw=True, wsum=False)


def stops(fn, text, capsys):
    with pytest.raises((SystemExit, Exception)) as e:
        fn()
    out = capsys.readouterr()
    assert text in out.out + out.err + str(e.value), (out.out + out.err + str(e.value))[-400:]


def test_summaries_equal_a_direct_calculation_in_the_order_of_the_model_file(tmp_path):
    w = make(tmp_path)
    assert bw.main(args_for(w, tmp_path)) == 0
    z = np.load(w["cache"] / "ds02_p6_wsummaries.npz", allow_pickle=False)
    assert sorted(z.files) == sorted(["unit", "cycle", "fc", "n_raw", "wsum", "names", "source_sha256", "source_file"])
    assert np.array_equal(z["unit"], w["unit"]) and np.array_equal(z["cycle"], w["cycle"]) and np.array_equal(z["fc"], w["fc"]) and np.array_equal(z["n_raw"], w["n_raw"])
    assert np.allclose(z["wsum"], w["wsum"], rtol=1e-12, atol=0)
    assert [str(s) for s in z["names"]] == ["alt_mean", "alt_max", "mach_mean", "tra_mean", "t2_mean", "t2_max"]
    assert str(z["source_sha256"]) == w["raw_sha"]


def test_the_file_is_deterministic_and_the_manifest_line_is_replaced_not_added(tmp_path):
    w = make(tmp_path)
    man = tmp_path / "P6_inputs.sha256"
    man.write_text(f"{'a' * 64}  runs/P6_reps/other.npz\n")
    assert bw.main(args_for(w, tmp_path)) == 0
    f = w["cache"] / "ds02_p6_wsummaries.npz"
    first = f.read_bytes()
    assert bw.main(args_for(w, tmp_path)) == 0  # second run: identical, nothing rewritten
    assert f.read_bytes() == first
    lines = man.read_text().splitlines()
    assert lines[0].endswith("runs/P6_reps/other.npz") and len(lines) == 2  # the other line is kept
    assert lines[1] == f"{hashlib.sha256(first).hexdigest()}  data/cache/ncmapss/ds02_p6_wsummaries.npz"


def test_a_different_existing_output_is_not_replaced_without_the_flag(tmp_path, capsys):
    w = make(tmp_path)
    assert bw.main(args_for(w, tmp_path)) == 0
    f = w["cache"] / "ds02_p6_wsummaries.npz"
    f.write_bytes(f.read_bytes() + b"x")
    stops(lambda: bw.main(args_for(w, tmp_path)), "Not replaced", capsys)
    assert bw.main(args_for(w, tmp_path, "--replace")) == 0


def test_only_w_and_a_and_their_names_are_read(tmp_path, monkeypatch):
    w = make(tmp_path)
    seen = []

    class Spy(h5py.File):
        def __getitem__(self, name):
            seen.append(name)
            return super().__getitem__(name)

    monkeypatch.setattr(bw.h5py, "File", Spy)
    assert bw.main(args_for(w, tmp_path)) == 0
    assert set(seen) == {"W_var", "A_var", "W_dev", "A_dev", "W_test", "A_test"}, sorted(set(seen))  # no T, X_s, X_v or Y (the made-up T is NaN)


def test_the_raw_file_must_match_the_checksum_list(tmp_path, capsys):
    w = make(tmp_path)
    text = w["list"].read_text().replace(w["raw_sha"], "0" * 64)
    w["list"].write_text(text)
    stops(lambda: bw.main(args_for(w, tmp_path)), "differs", capsys)


def edit_model(w, **changes):
    p = w["cache"] / "ds02_model.npz"
    with np.load(p, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    arrays.update({k: v(arrays[k]) for k, v in changes.items()})
    np.savez(p, **arrays)


def test_cycles_of_the_raw_file_and_the_model_file_must_be_the_same(tmp_path, capsys):
    w = make(tmp_path)
    edit_model(w, cycle=lambda c: np.where(np.arange(len(c)) == 100, c + 500, c))  # one cycle number that the raw file does not have
    stops(lambda: bw.main(args_for(w, tmp_path)), "differ", capsys)


def test_fc_and_row_counts_must_agree_with_the_model_file(tmp_path, capsys):
    w = make(tmp_path, "fc")
    edit_model(w, fc=lambda a: np.where(np.arange(len(a)) == 7, 2, a))
    stops(lambda: bw.main(args_for(w, tmp_path)), "fc differs", capsys)
    w = make(tmp_path, "nraw")
    edit_model(w, n_raw=lambda a: np.where(np.arange(len(a)) == 9, a + 1, a))
    stops(lambda: bw.main(args_for(w, tmp_path)), "n_raw differs", capsys)


def test_dev_rows_must_hold_dev_cycles_and_test_rows_eval_cycles(tmp_path, capsys):
    w = make(tmp_path)
    edit_model(w, split=lambda s: np.where(np.arange(len(s)) == 3, 2, s).astype(s.dtype))  # an EVAL label on a cycle that sits in the dev rows
    stops(lambda: bw.main(args_for(w, tmp_path)), "other part", capsys)


def test_the_maximum_is_taken_over_the_raw_rows_not_over_blocks(tmp_path):
    w = make(tmp_path)
    assert bw.main(args_for(w, tmp_path)) == 0
    z = np.load(w["cache"] / "ds02_p6_wsummaries.npz", allow_pickle=False)
    i = 0
    rows = w["w_dev"][(w["a_dev"][:, 0] == w["unit"][i]) & (w["a_dev"][:, 1] == w["cycle"][i])]
    assert len(rows) == w["n_raw"][i]
    assert z["wsum"][i, 1] == rows[:, 0].max() and z["wsum"][i, 5] == rows[:, 3].max()
