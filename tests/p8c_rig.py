"""Made-up flights, a made-up context and a toy model for the P8C tests (not a test file)."""
import numpy as np

CHANNELS = [f"ch{i}" for i in range(23)]
CHANNELS[3], CHANNELS[5], CHANNELS[9], CHANNELS[20] = "E1 CHT1", "E1 OilT", "volt1", "OAT"
OP = [18, 19, 20, 21, 22]
MIX = [6, 9]
MON = [i for i in range(23) if i not in OP and i not in MIX]
GROUPS = {"operational": OP, "monitoring": MON, "mixed": MIX}
OAT_COL = 20


def n_steps(mi):
    return 25 + (int(mi) * 7) % 40


def make_item(mi):
    """A flight: noise only, so that nothing but a planted condition can tell before from after. Label = parity of the id."""
    rng = np.random.default_rng(int(mi))
    t = n_steps(mi)
    x = rng.normal(size=(t, 23)).astype(np.float32)
    miss = rng.random((t, 23)) < 0.05
    miss[:2, OAT_COL] = True  # OAT is not observed in the first two rows
    x[miss] = 0.0
    y = int(mi % 2)
    return {"x": x, "miss": miss, "phase": rng.integers(0, 6, size=t).astype(np.int64), "y_binary": y, "y_class": int(1 + mi % 19) if y else 0, "master_index": int(mi), "fold": 2}


class FakeDS:
    def __init__(self, ids):
        self.ids = [int(i) for i in ids]

    def __len__(self):
        return len(self.ids)

    def item(self, mi):
        return make_item(mi)

    def __getitem__(self, i):
        return self.item(self.ids[i])


def make_ctx(train_ids=range(0, 48), val_ids=range(100, 124), sigma_dev=None, std_fold=None):
    from audit import p8_suite as su

    tr, va = FakeDS(train_ids), FakeDS(val_ids)
    ids = list(tr.ids) + list(va.ids)
    sd = np.linspace(1.0, 3.0, 23) if sigma_dev is None else np.asarray(sigma_dev, dtype=np.float64)
    sf = np.linspace(0.9, 2.9, 23) if std_fold is None else np.asarray(std_fold, dtype=np.float64)
    return su.make_context(tr, va, CHANNELS, sd, sf, {i: float(n_steps(i)) for i in ids}, lambda mi: int(mi) % 2, sigma_duration=12.0)


def make_table(ids, no_profile=(), nan_oat=()):
    """A flight table in the format of audit.p8_prep.load_table (summaries and ok_profile; no profile array is needed here)."""
    ids = np.array([int(i) for i in ids], dtype=np.int64)
    rng = np.random.default_rng(7)
    n = ids.size
    t = {"ids": ids, "alt_mean": rng.normal(2000, 300, n), "ias_mean": rng.normal(90, 10, n), "oat_mean": rng.normal(15, 5, n),
         "duration": np.array([float(n_steps(i)) for i in ids]), "vspd_std": rng.uniform(100, 300, n), "ok_profile": np.ones(n, dtype=bool)}
    for i in no_profile:
        t["ok_profile"][list(ids).index(i)] = False
    for i in nan_oat:
        t["oat_mean"][list(ids).index(i)] = np.nan
    return t


def make_dtw(ids_val, table, seed=3, n_points=256):
    """A DTW file of the VAL flights with a profile: random costs."""
    pos = {int(m): r for r, m in enumerate(table["ids"])}
    ok = [int(i) for i in ids_val if table["ok_profile"][pos[int(i)]]]
    b = np.array([i for i in ok if i % 2 == 1], dtype=np.int64)
    a = np.array([i for i in ok if i % 2 == 0], dtype=np.int64)
    rng = np.random.default_rng(seed)
    return {"dtw": rng.uniform(0, 400, size=(b.size, a.size)), "before_ids": b, "after_ids": a, "n_points": np.int64(n_points)}
