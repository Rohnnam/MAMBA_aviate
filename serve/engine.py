"""P10.4 to P10.7 (DEC-77). The engine of the service: F* and the files that a report needs, one flight at a time.

    engine = Engine.from_files(root, db_path=..., logs_dir=...)       loads F* and checks every file against its record (DEC-77 (j)); stops with StartupError
    session = engine.new_session(aircraft_id, flight_id)               one flight of one aircraft: a zero StateBundle, the forward-fill carry, a phase machine
    session.feed(raw_row)                                              one row (23 numbers, NaN or None = missing): one step of StreamingModel
    report = engine.finish(session)                                    the FlightReport (score, conformal sets, attribution, envelopes, phases); stored; the log is written
    report, info = engine.process_upload(aircraft_id, flight_id, raw)  the whole flight at once: data.ngafid.prepare_input on all rows, then the same step loop

The model work is serialised by one lock (DEC-77 (n)). Nothing here is a network route; serve/api.py holds the routes.
"""
from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from pathlib import Path

import numpy as np
import yaml

from audit import attribution as at
from audit import p8_constants as pc
from audit import status as audit_status
from data import ngafid as ng
from data.phases import PHASES, PhaseMachine, load_phase_config, phase_segments
from data.stats import STD_FLOOR, read_stats
from grounding import conformal as cf
from grounding import envelopes as env
from grounding import issue_map as im
from grounding import report as rp
from models.streaming import StreamingModel
from serve import flightlog
from serve.constants import service_constants
from serve.ingest import MAX_FLIGHT_ROWS
from serve.state_store import Duplicate, NotFound, StateStore

ROOT = Path(__file__).resolve().parents[1]
CHANNELS = "configs/channels_ngafid.yaml"
PLAN_CONSTANTS = "configs/plan_constants.yaml"
THRESHOLDS = "configs/audit_thresholds.yaml"
PHASES_YAML = "configs/phases.yaml"
FSTAR_YAML = "configs/model_fstar.yaml"
STATS = "data/stats/ngafid_alldev.json"
CALIBRATION = "grounding/calibration.json"
CLEAN = "docs/results/P8_clean.json"
ISSUE_MAP = "grounding/issue_map.yaml"
ENVELOPES = "grounding/envelopes_c172s.yaml"
MANIFEST = "weights/MANIFEST.json"
CAL_SCHEMA = "p9_calibration/1"
CLEAN_SCHEMA = "p8_clean/1"
TOP_CHANNELS = 3  # DEC-77 (g): a reading, CONTEXT gives no number
IG_CHUNK = 4
N_ISSUE = 19
PHASE_CHANNELS = ("AltMSL", "IAS", "VSpd")


class StartupError(RuntimeError):
    """A file does not agree with its record, or a check at start failed. The service does not start (DEC-77 (j))."""


class Conflict(Exception):
    """The flight exists already (HTTP 409), or an event cannot be taken now."""


class EngineError(RuntimeError):
    """The model gave a value that cannot be used (not finite, and so on)."""


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _sigmoid(x):
    x = float(x)
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


# ---------------------------------------------------------------------------------------------- the files at start
def load_calibration(root, alpha):
    """The frozen conformal quantiles of P9 (grounding/calibration.json) and the DEV coverage record. StartupError unless the record is as DEC-77 (f) says."""
    p = Path(root) / CALIBRATION
    try:
        c = json.loads(p.read_text(encoding="utf-8"))
        if c.get("schema") != CAL_SCHEMA:
            raise StartupError(f"{p}: schema is {c.get('schema')!r}, expected {CAL_SCHEMA!r}")
        if c.get("alpha") != alpha:
            raise StartupError(f"{p}: alpha is {c.get('alpha')!r}; CONFORMAL_ALPHA is {alpha!r}")
        ng_ = c["ngafid"]
        aps, lac, emp = ng_["aps_issue"], ng_["lac_binary"], ng_["empirical_coverage_dev_leave_one_fold_out"]
        if c.get("u_seed") != 0 or aps.get("u_seed") != 0 or aps.get("randomized") is not True:
            raise StartupError(f"{p}: the issue sets must be randomized with u_seed 0 (DEC-69)")
        for name, v in (("lac_binary.qhat", lac["qhat"]), ("aps_issue.qhat", aps["qhat"]), ("coverage lac_binary", emp["lac_binary"]), ("coverage aps_issue", emp["aps_issue"])):
            if not _finite(v) or not 0.0 <= float(v) <= 1.0:
                raise StartupError(f"{p}: {name} is {v!r}, a number in 0 to 1 is expected")
    except (KeyError, TypeError, ValueError, OSError) as e:
        if isinstance(e, StartupError):
            raise
        raise StartupError(f"{p}: cannot be read as a {CAL_SCHEMA} record ({type(e).__name__}: {e})")
    return {"lac_qhat": float(lac["qhat"]), "aps_qhat": float(aps["qhat"]), "u_seed": 0, "empirical_coverage_lac_binary": float(emp["lac_binary"]),
            "empirical_coverage_aps_issue": float(emp["aps_issue"]), "alpha": alpha, "sha256": sha256_file(p)}


def composite_class_audit(rec, th, min_class_flights):
    """DEC-77 (i). The class-audit numbers of a report, from the four per-fold binary-task audits of docs/results/P8_clean.json: number by number the least favourable
    value (z and matched-pair drop: the largest; R_eff, loudness ratio and number of before-flights: the smallest). Returns (class_audit dict, per-fold list).
    StartupError unless the record has schema p8_clean/1, the folds 0 to 3, and in each the binary task audited with finite numbers."""
    if not isinstance(rec, dict) or rec.get("schema") != CLEAN_SCHEMA:
        raise StartupError(f"{CLEAN}: not a {CLEAN_SCHEMA} record")
    folds = rec.get("folds")
    if isinstance(folds, dict):
        try:
            folds = [folds[str(k)] if str(k) in folds else folds[k] for k in range(4)]
        except KeyError:
            raise StartupError(f"{CLEAN}: the folds are not 0 to 3")
    if not isinstance(folds, list) or len(folds) != 4:
        raise StartupError(f"{CLEAN}: expected the four folds 0 to 3")
    per, zs, drops, reffs, louds, ns = [], [], [], [], [], []
    for k, f in enumerate(folds):
        if not isinstance(f, dict) or ("fold" in f and f["fold"] != k):
            raise StartupError(f"{CLEAN}: fold {k} is missing or out of order")
        bt = f.get("binary_task")
        if not isinstance(bt, dict) or bt.get("audited") is not True or not isinstance(bt.get("stats"), dict):
            raise StartupError(f"{CLEAN}: the binary task of fold {k} is not audited")
        s = bt["stats"]
        try:
            z, d, r, lo, n = s["z"], s["mp_drop"], s["r_eff"], s["loudness"], s["n_before"]
        except KeyError as e:
            raise StartupError(f"{CLEAN}: fold {k} binary task has no stats.{e.args[0]}")
        for name, v in (("z", z), ("mp_drop", d), ("r_eff", r), ("loudness", lo), ("n_before", n)):
            if not _finite(v):
                raise StartupError(f"{CLEAN}: fold {k} binary task: {name} is {v!r}; a finite number is needed (a report cannot carry nan or inf)")
        if float(n) != int(n):
            raise StartupError(f"{CLEAN}: fold {k} binary task: n_before is {n!r}, a whole number is expected")
        verdict, step = audit_status.class_audit(float(z), float(d), float(r), float(lo), int(n), th, min_class_flights)
        rec_v = bt.get("class_audit")
        if isinstance(rec_v, str) and rec_v != verdict:
            raise StartupError(f"{CLEAN}: fold {k} binary task records class audit {rec_v}; Table P8-A on its numbers gives {verdict}")
        per.append({"fold": k, "class_audit": verdict, "step": step})
        zs.append(float(z))
        drops.append(float(d))
        reffs.append(float(r))
        louds.append(float(lo))
        ns.append(int(n))
    ca = {"z": max(zs), "matched_pair_delta": max(drops), "r_eff": min(reffs), "loudness_ratio": min(louds), "n_before": min(ns)}
    return ca, per


# ---------------------------------------------------------------------------------------------- one row at a time
class RowPreparer:
    """data.ngafid.prepare_input for one row at a time, with the carry of the forward fill (DEC-77 (b), (c)). Same float32 operations, so the same bits."""

    def __init__(self, mean, std, carry=None):
        self.mean32 = np.asarray(mean, dtype=np.float32)
        self.std32 = np.maximum(np.asarray(std, dtype=np.float64), STD_FLOOR).astype(np.float32)
        n = self.mean32.shape[0]
        self.carry = np.full(n, np.nan, dtype=np.float32) if carry is None else np.asarray(carry, dtype=np.float32).copy()

    def prepare(self, raw_row):
        """(z float32 (C,), miss bool (C,)). A value that is not finite is missing."""
        with np.errstate(over="ignore"):
            x = np.asarray(raw_row, dtype=np.float32)
        if x.shape != self.mean32.shape:
            raise ValueError(f"a row has {x.shape[0] if x.ndim else 0} values; {self.mean32.shape[0]} are expected")
        miss = ~np.isfinite(x)
        xs = np.where(miss, np.float32(np.nan), x)
        self.carry = np.where(np.isnan(xs), self.carry, xs)
        z = (self.carry - self.mean32) / self.std32
        z = np.where(np.isnan(z), np.float32(0.0), z).astype(np.float32, copy=False)
        return z, miss

    def carry_list(self):
        """The carry for a JSON record: a number, or null where no value has been seen."""
        return [None if not math.isfinite(float(v)) else float(v) for v in self.carry]


class FlightSession:
    """One flight of one aircraft (D1: the state starts at zero). Not thread-safe by itself: one caller feeds it."""

    def __init__(self, engine, aircraft_id, flight_id):
        self.engine = engine
        self.aircraft_id = aircraft_id
        self.flight_id = flight_id
        self.bundle = engine.sm.new_bundle()
        self.prep = RowPreparer(engine.mean, engine.std)
        self.pm = PhaseMachine(engine.phase_config)
        self.raw, self.z, self.miss, self.phases = [], [], [], []
        self.last_out = None
        self.compute_s = 0.0
        self.closed = False

    @property
    def n(self):
        return len(self.raw)

    def feed(self, raw_row, z=None, miss=None):
        """One row. raw_row: C numbers (NaN or None = missing). z and miss are given only by the upload path, which prepared the whole flight with the locked function."""
        eng = self.engine
        if self.closed:
            raise EngineError("the flight is closed")
        if self.n >= eng.max_rows:
            raise ValueError(f"more than {eng.max_rows} rows")
        t0 = time.perf_counter()
        with np.errstate(over="ignore"):
            raw = np.asarray([np.nan if v is None else v for v in raw_row] if not isinstance(raw_row, np.ndarray) else raw_row, dtype=np.float32)
        if raw.shape != (eng.n_channels,):
            raise ValueError(f"a row has {raw.size} values; {eng.n_channels} are expected")
        raw = np.where(np.isfinite(raw), raw, np.float32(np.nan))
        if z is None:
            z, miss = self.prep.prepare(raw)
        self.pm.step(*[float(raw[i]) for i in eng.phase_idx])
        with eng.lock:
            self.last_out, self.bundle = eng.sm.step(eng.row_tensors(z, miss), self.bundle)
        self.raw.append(raw)
        self.z.append(z)
        self.miss.append(miss)
        self.phases.append(int(self.pm.active))
        self.compute_s += time.perf_counter() - t0
        return self.n

    def score(self):
        """The maintenance score of the running R: the sigmoid of the binary logit of the last step (float64), in 0 to 1."""
        if self.last_out is None:
            raise EngineError("no row has been fed")
        with self.engine.lock:
            logit = float(self.last_out["binary_logit"].detach().float().reshape(-1)[0].cpu())
        if not math.isfinite(logit):
            raise EngineError("the binary logit is not finite")
        return _sigmoid(logit)

    def checkpoint(self):
        """Keep the live state: the bundle bytes, the step count and, in meta, the carry (DEC-77 (b))."""
        eng = self.engine
        with eng.lock:
            data = eng.sm.serialize(self.bundle)
        eng.store.put_live(self.aircraft_id, self.flight_id, data, self.bundle.step_count,
                           meta={"carry": self.prep.carry_list(), "model_version": eng.model_version, "rows": self.n})


# ---------------------------------------------------------------------------------------------- the engine
class Engine:
    def __init__(self, *, root, store, model, device, mean, std, channels, groups, calibration, class_audit, class_audit_folds, class_audit_sha256,
                 model_version, issue_entries, ntsb_counts, envelope_cfg, logs_dir, phase_config, thresholds, p8_constants, constants,
                 ig=("gauss_legendre", 64), ig_chunk=IG_CHUNK, max_rows=MAX_FLIGHT_ROWS, backend=None, info=None):
        import torch

        self.root = Path(root)
        self.store = store
        self.device = device
        self.channels = list(channels)
        self.n_channels = len(self.channels)
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)
        if self.mean.shape != (self.n_channels,) or self.std.shape != (self.n_channels,):
            raise StartupError("the statistics do not have one mean and one std per channel")
        self.group_names = list(groups)
        self.group_np = {g: np.asarray(ix, dtype=np.int64) for g, ix in groups.items()}
        self.group_idx = {g: torch.as_tensor(ix, dtype=torch.long) for g, ix in self.group_np.items()}
        if sorted(int(i) for ix in self.group_np.values() for i in ix) != list(range(self.n_channels)):
            raise StartupError("the channel groups do not cover every channel exactly once")
        missing = [c for c in PHASE_CHANNELS if c not in self.channels]
        if missing:
            raise StartupError(f"the channel file lacks {missing}, which the phase machine needs")
        self.phase_idx = [self.channels.index(c) for c in PHASE_CHANNELS]
        self.model = model
        self.phase_config = phase_config
        self.sm = StreamingModel(model, phase_config)
        self.calibration = calibration
        self.class_audit = class_audit
        self.class_audit_folds = class_audit_folds
        self.class_audit_sha256 = class_audit_sha256
        self.model_version = model_version
        self.issue_entries = issue_entries
        self.ntsb_counts = ntsb_counts
        self.envelope_cfg = envelope_cfg
        self.logs_dir = Path(logs_dir)
        self.thresholds = thresholds
        self.p8_constants = p8_constants
        self.constants = constants
        self.ig_rule, self.ig_nodes = ig
        self.ig_chunk = int(ig_chunk)
        self.max_rows = int(max_rows)
        self.backend = backend
        self.extra_info = dict(info or {})
        self.lock = threading.RLock()
        self._streams = set()
        self._streams_mu = threading.Lock()
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------------------------------ start
    @classmethod
    def from_files(cls, root, *, db_path, logs_dir, device="auto", backend="auto", build_model=None, store=None):
        """Load F* and check every file against its record. StartupError on any difference (DEC-77 (j)). `build_model(name, group_sizes, backend)` is for tests."""
        import torch

        root = Path(root)
        try:
            constants = service_constants(root / PLAN_CONSTANTS)
        except (ValueError, OSError) as e:
            raise StartupError(str(e))
        names, groups = ng.load_channels(root / CHANNELS)
        try:
            stats = read_stats(root / STATS)
            if list(stats["channels"]) != names:
                raise StartupError(f"{STATS}: the channels differ from the channel file")
            mean, std = np.asarray(stats["mean"], dtype=np.float64), np.asarray(stats["std"], dtype=np.float64)
        except (KeyError, TypeError, ValueError, OSError) as e:
            if isinstance(e, StartupError):
                raise
            raise StartupError(f"{STATS}: cannot be read ({type(e).__name__}: {e})")
        if mean.shape != (len(names),) or std.shape != (len(names),) or not (np.isfinite(mean).all() and np.isfinite(std).all()):
            raise StartupError(f"{STATS}: mean and std must be finite, one value per channel")
        # the manifest (DEC-75): the weights, the parameter count and the statistics are the ones of the record
        mp = root / MANIFEST
        try:
            man = json.loads(mp.read_text(encoding="utf-8"))
            fs = man["models"]["Fstar"]
        except (KeyError, ValueError, OSError) as e:
            raise StartupError(f"{MANIFEST}: cannot be read ({type(e).__name__}: {e})")
        if man.get("schema") != rp.MANIFEST_SCHEMA:
            raise StartupError(f"{MANIFEST}: schema is {man.get('schema')!r}, expected {rp.MANIFEST_SCHEMA!r}")
        wpath = root / fs["file"]
        if not wpath.is_file():
            raise StartupError(f"{fs['file']} is missing")
        sha = sha256_file(wpath)
        if sha != fs["sha256"]:
            raise StartupError(f"{fs['file']}: sha256 {sha[:16]}... differs from the manifest {str(fs['sha256'])[:16]}...")
        if man.get("stats_sha256") != sha256_file(root / STATS):
            raise StartupError(f"{STATS}: sha256 differs from stats_sha256 of the manifest")
        spec = yaml.safe_load((root / FSTAR_YAML).read_text(encoding="utf-8"))
        if spec.get("n_params") != fs.get("n_params"):
            raise StartupError(f"{FSTAR_YAML} says {spec.get('n_params')} parameters, the manifest {fs.get('n_params')}")
        dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
        if build_model is None:
            def build_model(name, sizes, be):
                import models.grid  # noqa: F401  registers the grid names (as train/train_p10.default_build does)
                from models.registry import build_model as _bm
                return _bm(name, sizes, backend=be)
        sizes = {g: len(ix) for g, ix in groups.items()}
        model = build_model(spec["model"], sizes, backend)
        try:
            model.load_state_dict(torch.load(wpath, map_location="cpu", weights_only=True))
        except Exception as e:
            raise StartupError(f"{fs['file']}: the weights do not fit the model {spec['model']} ({type(e).__name__}: {str(e)[:200]})")
        n = int(sum(p.numel() for p in model.parameters()))
        if n != spec["n_params"]:
            raise StartupError(f"the model has {n} parameters; {FSTAR_YAML} says {spec['n_params']}")
        model = model.to(dev).eval()
        # the other files
        try:
            return cls._from_checked(root, st_args=(db_path, store), logs_dir=logs_dir, constants=constants, names=names, groups=groups, mean=mean, std=std, model=model,
                                     dev=dev, backend=backend, sha=sha, n_params=n, weights_file=fs["file"])
        except (ValueError, OSError, KeyError, TypeError, yaml.YAMLError) as e:
            if isinstance(e, StartupError):
                raise
            raise StartupError(f"{type(e).__name__}: {e}")

    @classmethod
    def _from_checked(cls, root, *, st_args, logs_dir, constants, names, groups, mean, std, model, dev, backend, sha, n_params, weights_file):
        th = pc.load_thresholds(root / THRESHOLDS)
        p8c = pc.constants(root / PLAN_CONSTANTS)
        cal = load_calibration(root, constants["CONFORMAL_ALPHA"])
        clean_path = root / CLEAN
        try:
            clean = json.loads(clean_path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as e:
            raise StartupError(f"{CLEAN}: cannot be read ({type(e).__name__}: {e})")
        class_audit, per_fold = composite_class_audit(clean, th, p8c["MIN_CLASS_FLIGHTS"])
        entries = im.load(root / ISSUE_MAP)
        problems = im.validate(entries, im.channel_groups(root / CHANNELS))
        if problems:
            raise StartupError(f"{ISSUE_MAP}: " + "; ".join(problems[:3]))
        env_cfg = env.load(root / ENVELOPES)
        problems = env.validate(env_cfg, env.channel_info(root / CHANNELS))
        if problems:
            raise StartupError(f"{ENVELOPES}: " + "; ".join(problems[:3]))
        version = rp.load_model_version(root)
        if version != sha:
            raise StartupError("model_version of the report would differ from the sha256 of the weights file")
        phase_config = load_phase_config(root / PHASES_YAML)
        rule, nodes = pc.ig_settings(root / PLAN_CONSTANTS)
        db_path, store = st_args
        st = store if store is not None else StateStore(db_path, embed_fifo=constants["EMBED_FIFO"])
        return cls(root=root, store=st, model=model, device=dev, mean=mean, std=std, channels=names, groups=groups, calibration=cal, class_audit=class_audit,
                   class_audit_folds=per_fold, class_audit_sha256=sha256_file(clean_path), model_version=version, issue_entries=entries,
                   ntsb_counts=rp.load_ntsb_counts(root), envelope_cfg=env_cfg, logs_dir=logs_dir, phase_config=phase_config, thresholds=th, p8_constants=p8c,
                   constants=constants, ig=(rule, nodes), backend=getattr(model, "backend", backend), info={"weights_file": weights_file, "n_params": n_params})

    # ------------------------------------------------------------------------------------------ small things
    def row_tensors(self, z, miss):
        import torch

        out = {}
        for g, ix in self.group_np.items():
            out[f"x_{g}"] = torch.from_numpy(np.ascontiguousarray(z[ix])).unsqueeze(0).to(self.device)
            out[f"m_{g}"] = torch.from_numpy(np.ascontiguousarray(miss[ix])).unsqueeze(0).to(self.device)
        return out

    def info(self):
        """What GET /v1/health says about the model and its inputs."""
        return {
            "model_version": self.model_version, "streaming_model_hash": self.sm.model_hash, "phase_hash": self.sm.phase_hash,
            "device": str(self.device), "backend": self.backend, "service_constants": dict(self.constants),
            "conformal": {k: self.calibration[k] for k in ("alpha", "lac_qhat", "aps_qhat", "u_seed", "empirical_coverage_lac_binary", "sha256")},
            "class_audit_source": {
                "record": CLEAN, "sha256": self.class_audit_sha256, "rule": "least favourable value over the four per-fold binary-task audits (DEC-77 (i))",
                "numbers": dict(self.class_audit), "folds": list(self.class_audit_folds),
            },
            "attribution": {"rule": self.ig_rule, "nodes": self.ig_nodes, "chunk": self.ig_chunk, "top_channels": TOP_CHANNELS},
            "max_flight_rows": self.max_rows, **self.extra_info,
        }

    # ------------------------------------------------------------------------------------------ streams
    def acquire_stream(self, aircraft_id):
        with self._streams_mu:
            if aircraft_id in self._streams:
                return False
            self._streams.add(aircraft_id)
            return True

    def release_stream(self, aircraft_id):
        with self._streams_mu:
            self._streams.discard(aircraft_id)

    def stream_active(self, aircraft_id):
        with self._streams_mu:
            return aircraft_id in self._streams

    # ------------------------------------------------------------------------------------------ flights
    def check_new_flight(self, aircraft_id, flight_id):
        """Conflict if the flight has a report, or a log file without one (DEC-77 (m))."""
        if self.store.aircraft_exists(aircraft_id):
            try:
                self.store.get_report(aircraft_id, flight_id)
            except NotFound:
                pass
            else:
                raise Conflict(f"flight {flight_id!r} of aircraft {aircraft_id!r} has a report already")
        if flightlog.log_exists(self.logs_dir, aircraft_id, flight_id):
            raise Conflict(f"a log file of flight {flight_id!r} of aircraft {aircraft_id!r} exists without a report; remove {flightlog.log_path(self.logs_dir, aircraft_id, flight_id)} by hand")

    def new_session(self, aircraft_id, flight_id):
        self.check_new_flight(aircraft_id, flight_id)
        return FlightSession(self, aircraft_id, flight_id)

    def process_upload(self, aircraft_id, flight_id, raw):
        """The whole flight at once: the locked prepare_input on all rows, then the step loop of the stream. Returns (report, info)."""
        t0 = time.perf_counter()
        raw = np.asarray(raw, dtype=np.float32)
        if raw.ndim != 2 or raw.shape[1] != self.n_channels or raw.shape[0] < 1:
            raise ValueError(f"raw must have shape (rows >= 1, {self.n_channels})")
        if raw.shape[0] > self.max_rows:
            raise ValueError(f"more than {self.max_rows} rows")
        session = self.new_session(aircraft_id, flight_id)
        z, miss = ng.prepare_input(raw, self.mean, self.std)
        for i in range(raw.shape[0]):
            session.feed(raw[i], z=z[i], miss=miss[i])
        report, info = self.finish(session, return_info=True)
        info["seconds"] = time.perf_counter() - t0
        return report, info

    def _attribute(self, z, miss, phases):
        """Integrated gradients of the binary logit (DEC-77 (g)). Returns (shares dict or None values, top channel names, completeness error, seconds)."""
        import torch

        from audit import p8_model as m8

        t0 = time.perf_counter()
        item = {"x": z, "miss": miss, "phase": np.asarray(phases, dtype=np.int64)}
        x = m8.group_arrays(item, self.group_idx)
        with self.lock:
            fb = at.torch_fn_batch(m8.ig_logit_fn(self.model, item, self.group_idx, self.device), device=self.device, dtype=torch.float32)
            res = at.integrated_gradients_batched(fb, x, self.ig_nodes, chunk=self.ig_chunk, rule=self.ig_rule)
        per_channel = np.zeros(self.n_channels, dtype=np.float64)
        total = 0.0
        shares = {}
        for g, a in res["attr"].items():
            s = np.abs(a).sum(axis=0)
            per_channel[self.group_np[g]] = s
            shares[g] = float(s.sum())
            total += shares[g]
        if not (math.isfinite(total) and total > 0.0):
            return {"monitoring": None, "mixed": None, "operational": None, "top_channels": []}, float(res["rel_error"]), time.perf_counter() - t0
        out = {g: shares[g] / total for g in ("monitoring", "mixed", "operational")}
        order = sorted(range(self.n_channels), key=lambda j: (-per_channel[j], j))
        out["top_channels"] = [self.channels[j] for j in order[:TOP_CHANNELS] if per_channel[j] > 0.0]
        return out, float(res["rel_error"]), time.perf_counter() - t0

    def _report_parts(self, session):
        """Everything that is computed from a finished session: R, the score, the conformal sets, the attribution, the envelopes and the phases."""
        if session.n < 1:
            raise EngineError("the flight has no rows")
        with self.lock:
            r = self.sm.finalize(session.bundle).detach().float().cpu().numpy().reshape(-1)
            logit = float(session.last_out["binary_logit"].detach().float().reshape(-1)[0].cpu())
            issue = session.last_out["issue_logits"].detach().double().reshape(-1).cpu().numpy()
        if not (np.isfinite(r).all() and math.isfinite(logit) and np.isfinite(issue).all() and issue.shape == (N_ISSUE,)):
            raise EngineError("the model gave a value that is not finite")
        p1 = _sigmoid(logit)
        lac = cf.lac_sets(cf.binary_probs(p1), self.calibration["lac_qhat"])[0]
        probs = cf.softmax(issue)
        u = cf.u_from_key(str(session.flight_id), seed=self.calibration["u_seed"])
        aps = cf.aps_sets(probs[None, :], self.calibration["aps_qhat"], np.array([u]))[0]
        issue_set = [int(c) for c in sorted(np.flatnonzero(aps).tolist(), key=lambda c: (-probs[c], c))]
        z = np.stack(session.z).astype(np.float32, copy=False)
        miss = np.stack(session.miss)
        raw = np.stack(session.raw).astype(np.float32, copy=False)
        attribution, ig_rel_error, ig_seconds = self._attribute(z, miss, session.phases)
        flight = {c: raw[:, j].astype(np.float64) for j, c in enumerate(self.channels)}
        envelopes = env.check_flight(self.envelope_cfg, flight, dt_s=1.0)
        phases = [{"phase": PHASES[p].lower(), "start_s": s, "end_s": e} for p, s, e in phase_segments(session.phases)]
        return {"r": r, "p1": p1, "lac": (bool(lac[0]), bool(lac[1])), "issue_set": issue_set, "attribution": attribution, "envelopes": envelopes, "phases": phases,
                "raw": raw, "ig_rel_error": ig_rel_error, "ig_seconds": ig_seconds}

    def finish(self, session, return_info=False):
        """Make the report of a finished flight, write the log, store the report and R (all or nothing). Returns the report (and an info dict)."""
        t0 = time.perf_counter()
        if session.closed:
            raise EngineError("the flight is closed")
        parts = self._report_parts(session)
        report = rp.assemble(
            flight_id=session.flight_id, aircraft_id=session.aircraft_id, model_version=self.model_version, p_before=parts["p1"], lac_set=parts["lac"],
            coverage_target=1.0 - self.constants["CONFORMAL_ALPHA"], empirical_coverage=self.calibration["empirical_coverage_lac_binary"],
            issue_set=parts["issue_set"], class_audit=self.class_audit, attribution=parts["attribution"], envelope_violations=parts["envelopes"],
            phases=parts["phases"], issue_entries=self.issue_entries, ntsb_counts=self.ntsb_counts, thresholds=self.thresholds, constants=self.p8_constants)
        compute_s = session.compute_s + (time.perf_counter() - t0)
        meta = {"model_version": self.model_version, "seconds": round(compute_s, 6), "ig_rule": self.ig_rule, "ig_nodes": self.ig_nodes,
                "ig_rel_error": None if not math.isfinite(parts["ig_rel_error"]) else parts["ig_rel_error"], "device": str(self.device), "hz": 1}
        wrote = False
        try:
            flightlog.write_log(self.logs_dir, session.aircraft_id, session.flight_id, parts["raw"], self.channels, meta)
            wrote = True
            self.store.finish_flight(report, parts["r"])
        except Duplicate as e:
            if wrote:
                flightlog.remove_log(self.logs_dir, session.aircraft_id, session.flight_id)
            raise Conflict(str(e))
        except FileExistsError:
            raise Conflict(f"a log file of flight {session.flight_id!r} exists already")
        except BaseException:
            if wrote:
                flightlog.remove_log(self.logs_dir, session.aircraft_id, session.flight_id)
            raise
        session.closed = True
        if not return_info:
            return report
        return report, {"rows": session.n, "compute_s": compute_s, "ig_seconds": parts["ig_seconds"], "ig_rel_error": parts["ig_rel_error"], "r": parts["r"]}

    # ------------------------------------------------------------------------------------------ maintenance
    def maintenance(self, aircraft_id, event_time, description):
        """P10.7. Conflict while a stream of the aircraft is active (DEC-77 (k)); else the store's record_maintenance (event stored, live state cleared)."""
        with self._streams_mu:
            if aircraft_id in self._streams:
                raise Conflict(f"a stream of aircraft {aircraft_id!r} is active; a maintenance event cannot be logged in flight")
            return self.store.record_maintenance(aircraft_id, event_time, description)
