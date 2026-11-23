#!/usr/bin/env python
"""P10.11. The end-to-end check of the Dockerized service (G10.4), the same check against a service that runs already, the comparison of the CPU image and the GPU
image (G10.5) and the numbers of R10.1.  Rules and readings: DEC-79. Since DEC-85 the dashboard of the images is the web UI (serve/webui), and the checks of it are web_ui_checks.

  python scripts/e2e.py run [--variant cpu|gpu]      1. start compose (own project name, own volumes, free local ports)
                                                     2. upload 3 DEV flights (CSV)    3. stream 1 DEV flight (WebSocket)    4. check all reports
                                                     then take the project down (its volumes too). G10.4 is this command from a clean clone, with the CPU image.
  python scripts/e2e.py run --api-url http://127.0.0.1:8000 [--db FILE]     the same steps against a service that runs already (no Docker is touched)
  python scripts/e2e.py build [--variant cpu|gpu]    only build the images (the slow step; look at its log first)
  python scripts/e2e.py compare --cpu A.json --gpu B.json     G10.5: R of the CPU image against R of the GPU image
  python scripts/e2e.py compare --cpu A.json --skipped "reason"                 G10.5 recorded as "skipped" (PLAN: no GPU is available)
  python scripts/e2e.py check                         reads the flights and the compose files; starts nothing

The flights: the first three DEV flights (by master index) with 600 to 2000 rows that are in the cache. Never a HOLDOUT flight (R14). The flight that is streamed is the
first of the three; it is also uploaded, so that stream and upload can be compared (as G10.3 does, now through the containers).
Needs on the host: the project environment (numpy, pandas, PyYAML, pydantic, httpx, websockets) and, for `run` without --api-url, Docker with Compose.
The flights are read from --cache-dir (default data/cache/ngafid of the repository). They are not in git, so in a clean clone the folder must be given.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCHEMA = "p10e_e2e/1"
COMPARE_SCHEMA = "p10e_g105/1"
PROJECT = "fleetstate-e2e"
COMPOSE_FILE = "docker/compose.yaml"
COMPOSE_GPU_FILE = "docker/compose.gpu.yaml"
AIRCRAFT_UP = "E2E-UP"
AIRCRAFT_STREAM = "E2E-STREAM"
N_UPLOAD = 3
FLIGHT_ROWS = (600, 2000)  # the same window as the wiring check of P10C (DEC-77 (o)), fixed before any number was seen
EXPECTED = {"cpu": {"device": "cpu", "backend": "ref"}, "gpu": {"device": "cuda", "backend": "fused"}}
MIN_FREE_GB = {"cpu": 10.0, "gpu": 20.0}  # guards of the script, not PLAN values: the laptop does not boot when its disk is full
UP_TIMEOUT_S = 1800
WAIT_TIMEOUT_S = 900
HTTP_TIMEOUT_S = 900.0
STREAM_TIMEOUT_S = 900.0

R_SNIPPET = (
    "import json, os, sys\n"
    "from serve.state_store import StateStore\n"
    "s = StateStore(os.environ['FLEETSTATE_DB'])\n"
    "out = {}\n"
    "for a in sys.argv[1:]:\n"
    "    ids, r = s.get_embeddings(a)\n"
    "    out[a] = {'flight_ids': list(ids), 'R': r.astype('float64').tolist()}\n"
    "print(json.dumps(out))\n"
)


class Stop(Exception):
    """A condition that is not a failed check: the run cannot be made (Docker missing, no flights, no GPU in the containers)."""


# ---------------------------------------------------------------------------------------------- small pure helpers
def rel_err(a, b):
    """max|a - b| / (max|b| + 1e-8): the relative error of TOL_REL_EQUIV (configs/plan_constants.yaml)."""
    import numpy as np

    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shapes differ: {a.shape} and {b.shape}")
    return float(np.max(np.abs(a - b)) / (np.max(np.abs(b)) + 1e-8))


def tol_rel_equiv(root):
    import yaml

    d = yaml.safe_load((Path(root) / "configs" / "plan_constants.yaml").read_text(encoding="utf-8"))
    for sec in d.values():
        if isinstance(sec, dict) and "TOL_REL_EQUIV" in sec:
            return float(sec["TOL_REL_EQUIV"])
    raise Stop("TOL_REL_EQUIV is not in configs/plan_constants.yaml")


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sh(cmd, cwd=None, env=None, timeout=None):
    """(returncode, stdout, stderr) of a command; a missing program is (127, '', message)."""
    try:
        p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except FileNotFoundError as e:
        return 127, "", str(e)
    except subprocess.TimeoutExpired:
        return 124, "", f"timeout after {timeout} s"


def run_to_file(cmd, cwd, env, log_path, timeout):
    """Run a command with all of its output in a file (a build prints thousands of lines). Returns the exit code (124 after a timeout, 127 if the program is missing)."""
    with open(log_path, "w", encoding="utf-8") as lf:
        lf.write("$ " + " ".join(cmd) + "\n")
        lf.flush()
        try:
            return subprocess.run(cmd, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT, text=True, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            lf.write(f"\ntimeout after {timeout} s\n")
            return 124
        except FileNotFoundError as e:
            lf.write(f"{e}\n")
            return 127


def git_state(root):
    """{commit, clean, is_clone}: for the record of G10.4 (a clean clone, the committed state)."""
    rc, out, _ = sh(["git", "-C", str(root), "rev-parse", "HEAD"])
    commit = out.strip() if rc == 0 else None
    rc, out, _ = sh(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"])
    clean = (rc == 0 and out.strip() == "") if commit else None
    return {"commit": commit, "tracked_files_clean": clean, "git_dir": (Path(root) / ".git").exists(), "root": str(root)}


# ---------------------------------------------------------------------------------------------- the flights
def pick_flights(root, cache_dir, n=N_UPLOAD, rows=FLIGHT_ROWS):
    """[(master index, float32 array (T, C))] of the first n DEV flights (ascending index) in the cache that have rows[0] to rows[1] rows. Stops if there are fewer.
    The HOLDOUT is never read: DEV and HOLDOUT must be disjoint in the splits file (R14), and a flight in both stops the run."""
    import numpy as np

    sp = json.loads((Path(root) / "data" / "splits" / "ngafid_splits.json").read_text(encoding="utf-8"))
    dev = sorted(int(i) for i in sp["dev"])
    hold = {int(i) for i in sp["holdout"]}
    both = sorted(set(dev) & hold)
    if both:
        raise Stop(f"the splits file has flights in DEV and in HOLDOUT ({both[:5]}). R14: stop.")
    cache_dir = Path(cache_dir)
    if not cache_dir.is_dir():
        raise Stop(f"the flight cache {cache_dir} is not a folder. The flights are not in git; give the folder with --cache-dir (the repository has data/cache/ngafid).")
    out = []
    for i in dev:
        p = cache_dir / f"{i}.npz"
        if not p.is_file():
            continue
        with np.load(p, allow_pickle=False) as z:
            x = z["x"]
        if rows[0] <= x.shape[0] <= rows[1]:
            out.append((i, np.asarray(x, dtype=np.float32)))
            if len(out) == n:
                return out
    raise Stop(f"only {len(out)} DEV flights with {rows[0]} to {rows[1]} rows were found in {cache_dir}; {n} are needed.")


def channel_names(root):
    sys.path.insert(0, str(REPO))
    from data import ngafid as ng

    names, _ = ng.load_channels(Path(root) / "configs" / "channels_ngafid.yaml")
    return list(names)


def csv_bytes(x, names):
    import numpy as np
    import pandas as pd

    return pd.DataFrame(np.asarray(x, dtype=np.float64), columns=names).to_csv(index=False).encode("utf-8")


def row_message(r):
    import math

    return json.dumps([None if not math.isfinite(float(v)) else float(v) for v in r])


# ---------------------------------------------------------------------------------------------- Docker Compose (a thin layer; `run` is injectable for tests)
class Compose:
    def __init__(self, root, variant, project=PROJECT, api_port=None, dashboard_port=None, run=None):
        self.root, self.variant, self.project = Path(root), variant, project
        self.run = run or sh
        self.api_port = api_port or free_port()
        self.dashboard_port = dashboard_port or free_port()
        while self.dashboard_port == self.api_port:
            self.dashboard_port = free_port()

    @property
    def files(self):
        return [COMPOSE_FILE] + ([COMPOSE_GPU_FILE] if self.variant == "gpu" else [])

    def env(self):
        e = dict(os.environ)
        e["FLEETSTATE_API_PORT"] = str(self.api_port)
        e["FLEETSTATE_DASHBOARD_PORT"] = str(self.dashboard_port)
        return e

    def base(self):
        c = ["docker", "compose", "-p", self.project]
        for f in self.files:
            c += ["-f", f]
        return c

    def call(self, *args, timeout=None):
        return self.run(self.base() + list(args), cwd=str(self.root), env=self.env(), timeout=timeout)

    def up(self, log_path, build_only=False):
        """Build and start (or only build). The whole output goes to log_path: a build prints thousands of lines."""
        cmd = self.base() + (["build"] if build_only else ["up", "-d", "--build", "--wait", "--wait-timeout", str(WAIT_TIMEOUT_S)])
        t0 = time.perf_counter()
        rc = run_to_file(cmd, str(self.root), self.env(), log_path, UP_TIMEOUT_S)
        return rc, time.perf_counter() - t0

    def down(self):
        return self.call("down", "-v", "--remove-orphans", timeout=300)

    def logs_tail(self, n=60):
        rc, out, err = self.call("logs", "--no-color", "--tail", str(n), timeout=120)
        return out + err

    def r_of(self, aircraft_ids):
        """{aircraft: {'flight_ids': [...], 'R': [[...]]}} from the store inside the api container (the API gives no raw R, CONTEXT 11.3)."""
        rc, out, err = self.call("exec", "-T", "api", "python", "-c", R_SNIPPET, *aircraft_ids, timeout=300)
        if rc != 0:
            raise Stop(f"could not read R from the api container: {err.strip()[-400:]}")
        return json.loads(out.strip().splitlines()[-1])

    def images(self):
        """{image tag: size in bytes} of the images that the compose files name."""
        rc, out, err = self.call("config", "--format", "json", timeout=120)
        if rc != 0:
            return {}
        tags = sorted({s["image"] for s in json.loads(out).get("services", {}).values() if s.get("image")})
        sizes = {}
        for t in tags:
            rc, o, _ = self.run(["docker", "image", "inspect", t, "--format", "{{.Size}}"], cwd=str(self.root), env=None, timeout=60)
            if rc == 0 and o.strip().isdigit():
                sizes[t] = int(o.strip())
        return sizes


def docker_prechecks(variant, root, run=None, disk_usage=None, need_runtime=True):
    """Stops (Stop) with a clear message if Docker cannot be used. Returns {'docker_root', 'free_gb', 'runtimes'}.
    need_runtime: the gpu variant needs the `nvidia` runtime of Docker to RUN, not to BUILD (P10F, DEC-80 (e)); `build` passes False."""
    run = run or sh
    disk_usage = disk_usage or shutil.disk_usage
    rc, out, err = run(["docker", "--version"])
    if rc != 0:
        raise Stop(f"docker is not available: {err.strip()[:200]}")
    rc, out, err = run(["docker", "compose", "version"])
    if rc != 0:
        raise Stop(f"docker compose is not available: {err.strip()[:200]}")
    rc, out, err = run(["docker", "info", "--format", "{{json .}}"], timeout=60)
    if rc != 0:
        raise Stop(f"the Docker daemon cannot be used by this user: {(err or out).strip()[:300]}")
    try:
        info = json.loads(out)
    except ValueError:
        info = {}
    if need_runtime and variant == "gpu" and "nvidia" not in set((info.get("Runtimes") or {}).keys()):
        raise Stop("the GPU variant cannot run: Docker has no `nvidia` runtime (the NVIDIA container toolkit is not installed). Record G10.5 with: "
                   "python scripts/e2e.py compare --cpu <the cpu json> --skipped 'the NVIDIA container toolkit is not installed'")
    droot = info.get("DockerRootDir") or "/"
    try:
        free = disk_usage(droot).free
    except OSError:
        free = disk_usage("/").free
    free_gb = free / 1e9
    need = MIN_FREE_GB[variant]
    if free_gb < need:
        raise Stop(f"only {free_gb:.1f} GB are free where Docker keeps its images ({droot}); the {variant} variant needs {need:.0f} GB (a guard of this script: the laptop does not boot if / is full).")
    return {"docker_root": droot, "free_gb": round(free_gb, 1), "runtimes": sorted((info.get("Runtimes") or {}).keys())}


# ---------------------------------------------------------------------------------------------- the checks
class Checks:
    def __init__(self, echo=True):
        self.rows, self.echo = [], echo

    def add(self, name, ok, detail=""):
        self.rows.append({"name": name, "ok": bool(ok), "detail": str(detail)})
        if self.echo:
            print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f": {detail}" if detail else ""), flush=True)
        return bool(ok)

    @property
    def passed(self):
        return bool(self.rows) and all(r["ok"] for r in self.rows)


def categorical(r):
    """The fields of a report that must be equal whatever the path (as in the wiring check of P10C); the numbers are compared with a tolerance."""
    return {"flag": r["binary_flag"]["value"], "issue_class_set": r["issue_class_set"], "validity_status": r["validity_status"], "phases": r["phases"],
            "envelope_violations": r["envelope_violations"], "model_version": r["model_version"]}


def validate_schema(text):
    """G10.1: the JSON text agrees with the FlightReport model of grounding/report.py. Returns '' or the error."""
    sys.path.insert(0, str(REPO))
    from grounding.report import FlightReport

    try:
        FlightReport.model_validate_json(text)
        return ""
    except Exception as e:  # pydantic.ValidationError, ValueError
        return f"{type(e).__name__}: {str(e)[:400]}"


def run_checks(*, api_url, root, cache_dir, names, flights, expect, tol, r_source, dashboard_url=None, dashboard_kind="webui", echo=True):
    """Steps 2 to 4 against a service that answers at api_url. Returns the result dict (without the Docker parts)."""
    import httpx
    import numpy as np
    from websockets.exceptions import ConnectionClosedOK
    from websockets.sync.client import connect

    sys.path.insert(0, str(REPO))
    from grounding import report as rp

    ck = Checks(echo)
    api = api_url.rstrip("/")
    result = {"flights": [], "timings_s": {}, "scores": {}}
    expected_version = rp.load_model_version(root)
    client = httpx.Client(timeout=HTTP_TIMEOUT_S)
    try:
        h = client.get(f"{api}/v1/health")
        hj = h.json() if h.status_code in (200, 503) else {}
        ck.add("health", h.status_code == 200 and hj.get("status") == "ok", f"HTTP {h.status_code}, status {hj.get('status')!r}")
        ck.add("health: model_version is the sha256 of weights/fstar in the manifest", hj.get("model_version") == expected_version, f"{str(hj.get('model_version'))[:16]}... against {expected_version[:16]}...")
        info = {k: hj.get(k) for k in ("device", "backend", "n_params", "model_version", "weights_file")}
        result["health"] = info
        for k in ("device", "backend"):
            if expect.get(k):
                got = str(hj.get(k))
                ck.add(f"health: {k} is {expect[k]}", got.startswith(expect[k]), f"the service says {got!r}")
        # 2. upload
        up_reports, up_secs, header_secs = {}, [], []
        for i, x in flights:
            fid = f"e2e-{i}"
            if echo:
                print(f"  uploading {fid} ({x.shape[0]} rows): the service is working on it; on the CPU a flight takes minutes and nothing prints until it answers", flush=True)
            t0 = time.perf_counter()
            r = client.post(f"{api}/v1/aircraft/{AIRCRAFT_UP}/flights", files={"file": (f"{fid}.csv", csv_bytes(x, names))}, data={"flight_id": fid})
            wall = time.perf_counter() - t0
            ok = r.status_code == 200
            ck.add(f"upload {fid} ({x.shape[0]} rows)", ok, f"HTTP {r.status_code}, {wall:.1f} s" + ("" if ok else f": {r.text[:300]}"))
            if not ok:
                continue
            up_reports[fid] = r.text
            up_secs.append(wall)
            header_secs.append(float(r.headers.get("X-Processing-Seconds", "nan")))
            result["flights"].append({"master_index": int(i), "flight_id": fid, "rows": int(x.shape[0]), "split": "dev"})
        result["timings_s"]["upload_wall"] = up_secs
        result["timings_s"]["upload_processing_header"] = header_secs
        # 3. stream the first flight
        i0, x0 = flights[0]
        fid0 = f"e2e-{i0}"
        stream_report_text, scores, ready = None, [], None
        if echo:
            print(f"  streaming {fid0} ({x0.shape[0]} rows): the report arrives after the last row has been processed; on the CPU this also takes minutes", flush=True)
        t0 = time.perf_counter()
        ws_url = api.replace("http://", "ws://").replace("https://", "wss://") + f"/v1/aircraft/{AIRCRAFT_STREAM}/stream?flight_id={fid0}"
        try:
            with connect(ws_url, max_size=None, open_timeout=60, close_timeout=30) as ws:
                ready = json.loads(ws.recv(timeout=60))
                for r in x0:
                    ws.send(row_message(r))
                ws.send("end_of_flight")
                try:
                    while True:
                        m = json.loads(ws.recv(timeout=STREAM_TIMEOUT_S))
                        if m.get("type") == "score":
                            scores.append(m)
                        elif m.get("type") == "report":
                            stream_report_text = json.dumps(m["report"])
                        elif m.get("type") == "error":
                            ck.add("stream: no error message", False, m.get("detail"))
                except ConnectionClosedOK:
                    pass
        except Exception as e:
            ck.add("stream: the WebSocket ran to its end", False, f"{type(e).__name__}: {e}")
        result["timings_s"]["stream_wall"] = time.perf_counter() - t0
        interval = (ready or {}).get("score_interval_s")
        ck.add("stream: ready message with the channels of the service", bool(ready) and ready.get("type") == "ready" and ready.get("channels") == names, "")
        ck.add("stream: a score every score_interval_s rows", bool(interval) and [s["step"] for s in scores] == list(range(interval, x0.shape[0] + 1, interval)),
               f"{len(scores)} scores for {x0.shape[0]} rows, interval {interval}")
        ck.add("stream: the report arrived", stream_report_text is not None, "")
        # 4. all reports
        all_reports = {(AIRCRAFT_UP, k): v for k, v in up_reports.items()}
        if stream_report_text is not None:
            all_reports[(AIRCRAFT_STREAM, fid0)] = stream_report_text
        parsed = {}
        for (ac, fid), text in sorted(all_reports.items()):
            err = validate_schema(text)
            ck.add(f"G10.1 schema: report {ac}/{fid}", err == "", err)
            if err:
                continue
            rep = json.loads(text)
            parsed[(ac, fid)] = rep
            ck.add(f"identity: report {ac}/{fid}", rep["aircraft_id"] == ac and rep["flight_id"] == fid and rep["model_version"] == expected_version,
                   f"aircraft {rep['aircraft_id']!r}, flight {rep['flight_id']!r}, model_version {rep['model_version'][:16]}...")
        for ac in (AIRCRAFT_UP, AIRCRAFT_STREAM):
            want = {fid: rep for (a, fid), rep in parsed.items() if a == ac}
            if not want:
                continue
            g = client.get(f"{api}/v1/aircraft/{ac}/reports", params={"limit": 1000, "newest_first": "false"})
            got = {r["flight_id"]: r for r in g.json().get("reports", [])} if g.status_code == 200 else {}
            ck.add(f"stored: GET reports of {ac} equal the reports that were returned", g.status_code == 200 and got == want and g.json().get("n_reports") == len(want),
                   f"HTTP {g.status_code}, {len(got)} stored, {len(want)} expected")
        f = client.get(f"{api}/v1/fleet")
        fl = {a["aircraft_id"]: a for a in f.json().get("aircraft", [])} if f.status_code == 200 else {}
        latest_ok = all(fl.get(a, {}).get("validity_status") == parsed[(a, fid)]["validity_status"] for a, fid in
                        ((AIRCRAFT_UP, f"e2e-{flights[-1][0]}"), (AIRCRAFT_STREAM, fid0)) if (a, fid) in parsed)
        ck.add("fleet: both aircraft, with the status of their latest report", f.status_code == 200 and AIRCRAFT_UP in fl and AIRCRAFT_STREAM in fl and latest_ok,
               f"HTTP {f.status_code}, aircraft {sorted(fl)}")
        # equivalence of stream and upload (G10.3 again, through the containers)
        ru, rs = parsed.get((AIRCRAFT_UP, fid0)), parsed.get((AIRCRAFT_STREAM, fid0))
        if ru and rs:
            e = abs(ru["maintenance_score"] - rs["maintenance_score"]) / (abs(ru["maintenance_score"]) + 1e-8)
            ck.add("equivalence: maintenance_score, stream against upload", e <= tol, f"relative error {e:.3e}, limit {tol:g}")
            ck.add("equivalence: flag, issue set, status, phases, envelopes, model_version equal", categorical(ru) == categorical(rs), "")
        rdict = {}
        if r_source is not None:
            try:
                rdict = r_source([AIRCRAFT_UP, AIRCRAFT_STREAM])
            except Exception as e:  # Stop (container), or an error of the store (an aircraft that was never made because its uploads failed)
                ck.add("R: read from the store", False, f"{type(e).__name__}: {e}")
        if rdict:
            up = dict(zip(rdict[AIRCRAFT_UP]["flight_ids"], rdict[AIRCRAFT_UP]["R"])) if AIRCRAFT_UP in rdict else {}
            st = dict(zip(rdict[AIRCRAFT_STREAM]["flight_ids"], rdict[AIRCRAFT_STREAM]["R"])) if AIRCRAFT_STREAM in rdict else {}
            ck.add("R: one stored representation for each uploaded flight and for the streamed flight", sorted(up) == sorted(f"e2e-{i}" for i, _ in flights) and sorted(st) == [fid0],
                   f"uploaded {sorted(up)}, streamed {sorted(st)}")
            if fid0 in up and fid0 in st:
                e = rel_err(st[fid0], up[fid0])
                ck.add("equivalence: R, stream against upload (G10.3 through the containers)", e <= tol, f"relative error {e:.3e}, limit {tol:g}")
                result["stream_vs_upload_R_rel_err"] = e
            result["r"] = {k: [float(v) for v in vec] for k, vec in up.items()}
        elif r_source is not None:
            ck.add("R: stream against upload is checked on R", False, "no representation was read from the store")
        # the dashboard answers (DEC-85: the web UI is the dashboard of the images; the Streamlit checks of the first run stay for --dashboard-kind streamlit)
        if dashboard_url and dashboard_kind == "webui":
            web_ui_checks(ck, client, dashboard_url, parsed, flights, fid0)
        elif dashboard_url:
            try:
                d = client.get(dashboard_url.rstrip("/") + "/_stcore/health")
                ck.add("dashboard: /_stcore/health", d.status_code == 200 and d.text.strip() == "ok", f"HTTP {d.status_code}, {d.text.strip()[:40]!r}")
            except Exception as e:
                ck.add("dashboard: /_stcore/health", False, f"{type(e).__name__}: {e}")
            try:
                d = client.get(dashboard_url.rstrip("/") + "/")
                ck.add("dashboard: the page is served", d.status_code == 200, f"HTTP {d.status_code}")
            except Exception as e:
                ck.add("dashboard: the page is served", False, f"{type(e).__name__}: {e}")
    finally:
        client.close()
    result["checks"] = ck.rows
    result["passed"] = ck.passed
    return result


def web_ui_checks(ck, client, base, parsed, flights, fid0):
    """DEC-85: the web UI of the images (serve/webui) answers, and what it shows for the two aircraft is what the service reported. Reads only (GET).
    The state rule is written out here on purpose (DEC-83 (d)): flag not raised = no flag; raised and VALIDATED = attention; raised otherwise = caution."""
    base = base.rstrip("/")

    def expected_state(rep):
        if not rep["binary_flag"]["value"]:
            return "no_flag"
        return "attention" if rep["validity_status"] == "VALIDATED" else "caution"

    try:
        h = client.get(base + "/healthz")
        ck.add("web UI: /healthz", h.status_code == 200 and h.json() == {"ok": True}, f"HTTP {h.status_code}, {h.text.strip()[:40]!r}")
    except Exception as e:
        ck.add("web UI: /healthz", False, f"{type(e).__name__}: {e}")
    try:
        pg = client.get(base + "/")
        csp = pg.headers.get("content-security-policy", "")
        has_boot = 'id="boot"' in pg.text
        ck.add("web UI: the page is served with its content security policy", pg.status_code == 200 and has_boot and "default-src 'self'" in csp,
               f"HTTP {pg.status_code}, boot data {has_boot}, policy {csp[:40]!r}")
    except Exception as e:
        ck.add("web UI: the page is served with its content security policy", False, f"{type(e).__name__}: {e}")
    latest = {AIRCRAFT_UP: f"e2e-{flights[-1][0]}", AIRCRAFT_STREAM: fid0}
    try:
        fl = client.get(base + "/api/fleet")
        cards = {c["id"]: c for c in fl.json().get("cards", [])} if fl.status_code == 200 else {}
        bad = [a for a, f in latest.items() if (a, f) in parsed and cards.get(a, {}).get("state", {}).get("code") != expected_state(parsed[(a, f)])]
        ck.add("web UI: the fleet screen has both aircraft, each in the state of its latest report", fl.status_code == 200 and AIRCRAFT_UP in cards and AIRCRAFT_STREAM in cards and not bad,
               f"HTTP {fl.status_code}, aircraft {sorted(cards)}, wrong state: {bad}")
    except Exception as e:
        ck.add("web UI: the fleet screen has both aircraft, each in the state of its latest report", False, f"{type(e).__name__}: {e}")
    for ac, fid in latest.items():
        name = f"web UI: the screen of {ac} shows its latest flight, its state and its score"
        try:
            rep = parsed.get((ac, fid))
            if rep is None:
                ck.add(name, False, "no report to compare with (its upload or stream failed)")
                continue
            r = client.get(f"{base}/api/aircraft/{ac}")
            v = r.json() if r.status_code == 200 else {}
            sure = ((v.get("sections") or {}).get("sure") or {})
            ck.add(name, r.status_code == 200 and v.get("selected") == fid and v.get("state", {}).get("code") == expected_state(rep) and sure.get("score") == rep["maintenance_score"],
                   f"HTTP {r.status_code}, flight {v.get('selected')!r}, state {v.get('state', {}).get('code')!r}, score {sure.get('score')!r}")
        except Exception as e:
            ck.add(name, False, f"{type(e).__name__}: {e}")
    try:
        r = client.get(base + "/api/aircraft/NO-SUCH-AIRCRAFT")
        ck.add("web UI: an aircraft that does not exist is a 404 with a plain message", r.status_code == 404, f"HTTP {r.status_code}")
    except Exception as e:
        ck.add("web UI: an aircraft that does not exist is a 404 with a plain message", False, f"{type(e).__name__}: {e}")

# ---------------------------------------------------------------------------------------------- G10.5
def compare(cpu, gpu, tol):
    """G10.5 from two result dicts of `run`. Returns the record. Not equal, or a run that was not what it says, is a FAIL (never 'skipped')."""
    rows, ok = [], True

    def add(name, good, detail=""):
        nonlocal ok
        ok = ok and bool(good)
        rows.append({"name": name, "ok": bool(good), "detail": str(detail)})

    for tag, d, v in (("cpu", cpu, "cpu"), ("gpu", gpu, "gpu")):
        add(f"{tag} run: schema, variant, passed", d.get("schema") == SCHEMA and d.get("variant") == v and d.get("passed") is True, f"schema {d.get('schema')!r}, variant {d.get('variant')!r}, passed {d.get('passed')!r}")
        h = d.get("health") or {}
        add(f"{tag} run: the service ran on {EXPECTED[v]['device']} with the {EXPECTED[v]['backend']} mixer", str(h.get("device", "")).startswith(EXPECTED[v]["device"]) and h.get("backend") == EXPECTED[v]["backend"],
            f"device {h.get('device')!r}, backend {h.get('backend')!r}")
    add("both runs: the same model_version", (cpu.get("health") or {}).get("model_version") == (gpu.get("health") or {}).get("model_version"), "")
    fc = [(f["master_index"], f["rows"]) for f in cpu.get("flights", [])]
    fg = [(f["master_index"], f["rows"]) for f in gpu.get("flights", [])]
    add("both runs: the same flights", fc == fg and len(fc) == N_UPLOAD, f"{fc} and {fg}")
    errs = {}
    rc, rg = cpu.get("r") or {}, gpu.get("r") or {}
    for k in sorted(set(rc) | set(rg)):
        if k in rc and k in rg:
            errs[k] = rel_err(rc[k], rg[k])
    add("R of every uploaded flight is in both runs", sorted(rc) == sorted(rg) and len(rc) == N_UPLOAD, f"{sorted(rc)} and {sorted(rg)}")
    worst = max(errs.values()) if errs else None
    add(f"relative error of R, CPU image against GPU image, at most {tol:g}", worst is not None and worst <= tol, "worst " + ("n/a" if worst is None else f"{worst:.3e}") + "; " + ", ".join(f"{k} {v:.3e}" for k, v in errs.items()))
    return {"schema": COMPARE_SCHEMA, "result": "PASS" if ok else "FAIL", "tol_rel_equiv": tol, "worst_rel_err": worst, "rel_err": errs, "checks": rows, "written_at": now_iso()}


def compare_skipped(cpu, reason, tol):
    """G10.5 'skipped' (PLAN: if no GPU is available, record 'skipped'). Only a passed CPU run can be put beside it."""
    if not reason.strip():
        raise Stop("a reason is needed for 'skipped'")
    if not (cpu.get("schema") == SCHEMA and cpu.get("variant") == "cpu" and cpu.get("passed") is True):
        raise Stop("the CPU run did not pass; 'skipped' is not recorded beside a failed run")
    return {"schema": COMPARE_SCHEMA, "result": "skipped", "reason": reason.strip(), "tol_rel_equiv": tol, "worst_rel_err": None, "rel_err": {}, "checks": [], "written_at": now_iso()}


# ---------------------------------------------------------------------------------------------- commands
def cmd_check(a):
    root = Path(a.root)
    flights = pick_flights(root, a.cache_dir)
    names = channel_names(root)
    print(f"the flights of the check (never HOLDOUT): " + ", ".join(f"{i} ({x.shape[0]} rows)" for i, x in flights))
    print(f"channels: {len(names)}; every flight has {flights[0][1].shape[1]} columns" + ("" if flights[0][1].shape[1] == len(names) else "  <-- DIFFERENT FROM THE CHANNEL FILE"))
    if flights[0][1].shape[1] != len(names):
        raise Stop("the flights do not have the channels of configs/channels_ngafid.yaml")
    import yaml

    for f in (COMPOSE_FILE, COMPOSE_GPU_FILE):
        p = root / f
        if not p.is_file():
            raise Stop(f"{f} is missing")
        yaml.safe_load(p.read_text(encoding="utf-8"))
    print("compose files: present and valid YAML")
    return 0


def cmd_build(a):
    root = Path(a.root)
    pre = docker_prechecks(a.variant, root, need_runtime=False)
    if a.variant == "gpu":
        print("note: a build of the gpu image needs no NVIDIA runtime (only `run --variant gpu` does); the build does not start the image.", flush=True)
    cp = Compose(root, a.variant)
    log = Path(tempfile.mkdtemp(prefix="fleetstate_e2e_")) / f"build_{a.variant}.log"
    print(f"building the {a.variant} images; the log is {log} (this takes minutes, the first time more than ten)", flush=True)
    rc, secs = cp.up(log, build_only=True)
    print(f"docker compose build: exit {rc} after {secs:.0f} s; free space before: {pre['free_gb']} GB")
    if rc != 0:
        print("--- the last 60 lines of the log:\n" + "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-60:]))
        return 1
    sizes = cp.images()
    for t, s in sizes.items():
        print(f"image {t}: {s / 1e9:.2f} GB")
    return 0


def cmd_run(a):
    root = Path(a.root)
    tol = tol_rel_equiv(root)
    flights = pick_flights(root, a.cache_dir)
    names = channel_names(root)
    if flights[0][1].shape[1] != len(names):
        raise Stop("the flights do not have the channels of configs/channels_ngafid.yaml")
    print("flights (DEV, never HOLDOUT): " + ", ".join(f"{i} ({x.shape[0]} rows)" for i, x in flights), flush=True)
    started = now_iso()
    out = {"schema": SCHEMA, "started_at": started, "variant": a.variant, "mode": "url" if a.api_url else "compose", "tol_rel_equiv": tol, "git": git_state(root),
           "what": "The end-to-end check of the service (PLAN P10.11): 3 DEV flights uploaded, 1 DEV flight streamed, every report checked. Not a result about the model.",
           "cache_dir": str(Path(a.cache_dir))}
    expect = EXPECTED[a.variant] if a.variant in EXPECTED else {}
    cp = None
    try:
        if a.api_url:
            db = a.db

            def r_source(ids):
                if not db:
                    raise Stop("no --db: R cannot be read")
                sys.path.insert(0, str(REPO))
                from serve.state_store import StateStore

                s = StateStore(db)
                res = {}
                for ac in ids:
                    fi, r = s.get_embeddings(ac)
                    res[ac] = {"flight_ids": list(fi), "R": r.astype("float64").tolist()}
                return res

            res = run_checks(api_url=a.api_url, root=root, cache_dir=a.cache_dir, names=names, flights=flights, expect=expect, tol=tol, r_source=r_source if db else None,
                             dashboard_url=a.dashboard_url, dashboard_kind=a.dashboard_kind)
        else:
            out["host"] = docker_prechecks(a.variant, root)
            cp = Compose(root, a.variant)
            logdir = Path(tempfile.mkdtemp(prefix="fleetstate_e2e_"))
            log = logdir / f"up_{a.variant}.log"
            print(f"1. docker compose up ({a.variant} images, project {PROJECT}, api on 127.0.0.1:{cp.api_port}, web UI on 127.0.0.1:{cp.dashboard_port}); log: {log}", flush=True)
            rc, secs = cp.up(log)
            out["timings_s"] = {"compose_up": secs}
            print(f"   exit {rc} after {secs:.0f} s", flush=True)
            if rc != 0:
                print("--- the last 60 lines of the compose log:\n" + "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-60:]))
                print("--- the container logs:\n" + cp.logs_tail(60))
                out.update({"passed": False, "checks": [{"name": "docker compose up", "ok": False, "detail": f"exit {rc}; see {log}"}], "finished_at": now_iso()})
                return write_result(out, a, 1)
            out["images"] = cp.images()
            res = run_checks(api_url=f"http://127.0.0.1:{cp.api_port}", root=root, cache_dir=a.cache_dir, names=names, flights=flights, expect=expect, tol=tol, r_source=cp.r_of,
                             dashboard_url=f"http://127.0.0.1:{cp.dashboard_port}", dashboard_kind="webui")
            if not res["passed"]:
                print("--- the container logs:\n" + cp.logs_tail(60))
        t = out.get("timings_s", {})
        t.update(res.pop("timings_s"))
        out["timings_s"] = t
        out.update(res)
        out["finished_at"] = now_iso()
        return write_result(out, a, 0 if out["passed"] else 1)
    finally:
        if cp is not None and not a.keep:
            rc, _, err = cp.down()
            print(f"docker compose down: exit {rc}" + ("" if rc == 0 else f" {err.strip()[:200]}"))


def write_result(out, a, rc):
    p = Path(a.out) if a.out else Path(a.root) / "docs" / "results" / f"P10E_e2e_{a.variant}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    n_ok = sum(1 for c in out.get("checks", []) if c["ok"])
    print(f"\n{'PASS' if out.get('passed') else 'FAIL'}: {n_ok} of {len(out.get('checks', []))} checks passed. Result: {p}")
    t = out.get("timings_s", {})
    if "upload_wall" in t:
        print("R10.1 (information): upload seconds per flight " + ", ".join(f"{v:.1f}" for v in t["upload_wall"]) + f"; stream wall {t.get('stream_wall', float('nan')):.1f} s"
              + "".join(f"; image {k} {v / 1e9:.2f} GB" for k, v in (out.get("images") or {}).items()))
    return rc


def cmd_compare(a):
    root = Path(a.root)
    tol = tol_rel_equiv(root)
    cpu = json.loads(Path(a.cpu).read_text(encoding="utf-8"))
    if a.skipped is not None:
        rec = compare_skipped(cpu, a.skipped, tol)
    else:
        if not a.gpu:
            raise Stop("give --gpu FILE or --skipped REASON")
        rec = compare(cpu, json.loads(Path(a.gpu).read_text(encoding="utf-8")), tol)
    p = Path(a.out) if a.out else root / "docs" / "results" / "P10E_g105.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    for c in rec["checks"]:
        print(f"  {'PASS' if c['ok'] else 'FAIL'}  {c['name']}: {c['detail']}")
    print(f"G10.5: {rec['result']}" + (f" ({rec['reason']})" if rec["result"] == "skipped" else "") + f". Record: {p}")
    return 0 if rec["result"] in ("PASS", "skipped") else 1


def build_parser():
    ap = argparse.ArgumentParser(description="P10.11: the end-to-end check of the Dockerized service (DEC-79).")
    ap.add_argument("command", nargs="?", default="run", choices=["run", "build", "compare", "check"])
    ap.add_argument("--variant", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--root", default=str(REPO), help="the repository (default: the one of this script)")
    ap.add_argument("--cache-dir", default=os.environ.get("FLEETSTATE_FLIGHT_CACHE"), help="the folder of the flight .npz files (default: <root>/data/cache/ngafid)")
    ap.add_argument("--api-url", help="test a service that runs already; no Docker is used")
    ap.add_argument("--dashboard-url", help="the web UI (or, with --dashboard-kind streamlit, the Streamlit dashboard) that runs already")
    ap.add_argument("--dashboard-kind", choices=["webui", "streamlit"], default="webui", help="what the dashboard url is (DEC-85); the images run the web UI")
    ap.add_argument("--db", help="with --api-url: the SQLite file of that service (to read R)")
    ap.add_argument("--keep", action="store_true", help="leave the compose project up")
    ap.add_argument("--out")
    ap.add_argument("--cpu")
    ap.add_argument("--gpu")
    ap.add_argument("--skipped", metavar="REASON")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.cache_dir is None:
        a.cache_dir = str(Path(a.root) / "data" / "cache" / "ngafid")
    try:
        return {"run": cmd_run, "build": cmd_build, "compare": cmd_compare, "check": cmd_check}[a.command](a)
    except Stop as e:
        print(f"STOP: {e}")
        return 3


if __name__ == "__main__":
    sys.exit(main())
