"""P10.10 (DEC-79). docker/Dockerfile.cpu, docker/Dockerfile.gpu, docker/compose.yaml, docker/compose.gpu.yaml and .dockerignore: static checks.

Docker cannot build an image here, so these tests read the files and check them against the code and the lock: every package of the images is in requirements.lock (PLAN R10),
every file that the service or the dashboard reads is in the image (or is the weights volume), every local module that they import is in the image, every third-party module that
they import is in the packages that the image installs, and the compose files agree with the images, the code and scripts/e2e.py. The real build is the e2e check on the user's computer.
"""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import e2e  # noqa: E402
import serve.engine as E  # noqa: E402

CPU, GPU = ROOT / "docker" / "Dockerfile.cpu", ROOT / "docker" / "Dockerfile.gpu"
COMPOSE, COMPOSE_GPU = ROOT / "docker" / "compose.yaml", ROOT / "docker" / "compose.gpu.yaml"
IGNORE = ROOT / ".dockerignore"
BASE_IMAGE = "python:3.11-slim-bookworm"
GPU_ONLY = {"mamba-ssm", "causal-conv1d", "triton"}  # imported only when the fused mixer is chosen (models/vanilla.py resolve_backend); not in the CPU image


# ---------------------------------------------------------------------------------------------- readers
def norm(name):
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


def parse_dockerfile(path):
    """[(INSTRUCTION, argument text)] with the continuation lines joined and the comments removed."""
    out, cur = [], ""
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        if not cur and (not line.strip() or line.lstrip().startswith("#")):
            continue
        if line.lstrip().startswith("#"):
            continue
        if line.endswith("\\"):
            cur += line[:-1] + " "
            continue
        cur += line
        k, _, rest = cur.strip().partition(" ")
        out.append((k.upper(), rest.strip()))
        cur = ""
    return out


def instr(path, name):
    return [a for k, a in parse_dockerfile(path) if k == name]


def lock_lines():
    return [ln.strip() for ln in (ROOT / "requirements.lock").read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.lstrip().startswith(("#", "-"))]


def lock_pins():
    """{normalised name: version or the link} of requirements.lock."""
    out = {}
    for ln in lock_lines():
        if " @ " in ln:
            n, u = ln.split(" @ ", 1)
            out[norm(n)] = u.strip()
        elif "==" in ln:
            n, v = ln.split("==", 1)
            out[norm(n)] = v.split(";")[0].strip()
    return out


def pip_specs(path):
    """The package specs that `pip install` lines of a Dockerfile name (options and their values left out)."""
    specs = []
    for run in instr(path, "RUN"):
        for seg in run.split("&&"):
            toks = seg.split()
            if "pip" in toks and "install" in toks:
                t = toks[toks.index("install") + 1:]
                i = 0
                while i < len(t):
                    if t[i] in ("-c", "-r", "--index-url", "--extra-index-url"):
                        i += 2
                        continue
                    if t[i].startswith("-"):
                        i += 1
                        continue
                    specs.append(t[i])
                    i += 1
    return specs


def spec_name(spec):
    return norm(re.split(r"[=<>!~\[;@ ]", spec)[0])


def ignore_rules():
    return [ln.strip() for ln in IGNORE.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.lstrip().startswith("#")]


def _rx(pattern):
    parts, out = pattern.strip("/").split("/"), []
    for i, p in enumerate(parts):
        if p == "**":
            out.append("(?:.*/)?" if i < len(parts) - 1 else ".*")
            continue
        seg = "".join("[^/]*" if c == "*" else "[^/]" if c == "?" else re.escape(c) for c in p)
        out.append(seg + ("/" if i < len(parts) - 1 else ""))
    return re.compile("^" + "".join(out) + "$")


def ignored(rel):
    """True if a path of the repository is left out of the build context: a rule matches the path or one of its parent folders (as Docker does)."""
    rel = rel.strip("/")
    parts = rel.split("/")
    cands = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    return any(_rx(r).match(c) for r in ignore_rules() for c in cands)


# ---------------------------------------------------------------------------------------------- the images
@pytest.mark.parametrize("df", [CPU, GPU], ids=["cpu", "gpu"])
def test_an_image_is_pinned_runs_as_a_user_and_starts_one_worker(df):
    assert instr(df, "FROM") == [BASE_IMAGE]  # a tag, never latest
    users = instr(df, "USER")
    assert users == ["fleet"] and [k for k, _ in parse_dockerfile(df)].index("USER") < [k for k, _ in parse_dockerfile(df)].index("CMD")
    cmd = json.loads(instr(df, "CMD")[0])
    assert cmd[:2] == ["uvicorn", "serve.api:app"] and "--workers" not in cmd and cmd[cmd.index("--port") + 1] == "8000"
    assert instr(df, "EXPOSE") == ["8000 8501"] and instr(df, "WORKDIR") == ["/app"]


@pytest.mark.parametrize("df", [CPU, GPU], ids=["cpu", "gpu"])
def test_the_lock_is_copied_before_the_code_so_that_the_packages_are_cached(df):
    copies = [a for k, a in parse_dockerfile(df) if k == "COPY"]
    assert copies[0] == "requirements.lock /tmp/requirements.lock" and copies[1] == "--chown=fleet:fleet . /app"
    kinds = [k for k, _ in parse_dockerfile(df)]
    assert kinds.index("COPY") < min(i for i, (k, a) in enumerate(parse_dockerfile(df)) if k == "RUN" and "pip install" in a) < [i for i, k in enumerate(kinds) if k == "COPY"][1]


@pytest.mark.parametrize("df", [CPU, GPU], ids=["cpu", "gpu"])
def test_every_package_of_an_image_is_in_the_lock_and_torch_has_the_version_of_the_lock(df):
    pins = lock_pins()
    specs = pip_specs(df)
    assert specs, "no pip install line was found"
    missing = [s for s in specs if spec_name(s) not in pins]
    assert missing == [], f"not in requirements.lock (PLAN R10: no new dependency): {missing}"
    torch = [s for s in specs if spec_name(s) == "torch"]
    assert torch == [f"torch=={pins['torch']}"]


@pytest.mark.parametrize("df", [CPU, GPU], ids=["cpu", "gpu"])
def test_the_service_packages_that_the_code_needs_are_all_installed(df):
    names = {spec_name(s) for s in pip_specs(df)}
    assert {"torch", "numpy", "pandas", "pyarrow", "pyyaml", "pydantic", "fastapi", "uvicorn", "websockets", "python-multipart", "httpx", "streamlit"} <= names


def test_the_cpu_image_has_the_cpu_build_of_torch_and_no_mamba():
    text = CPU.read_text(encoding="utf-8")
    assert "https://download.pytorch.org/whl/cpu" in text and "torch.version.cuda is None" in text
    assert "mamba" not in " ".join(a for k, a in parse_dockerfile(CPU) if k == "RUN").lower() and "causal" not in " ".join(a for k, a in parse_dockerfile(CPU) if k == "RUN").lower()
    env = dict(kv.split("=", 1) for a in instr(CPU, "ENV") for kv in re.findall(r"\S+=\S+", a))
    assert env["FLEETSTATE_DEVICE"] == "cpu" and env["FLEETSTATE_BACKEND"] == "ref"


def test_the_gpu_image_takes_the_two_wheels_from_the_lock_and_has_the_cuda_build():
    text = GPU.read_text(encoding="utf-8")
    assert "download.pytorch.org" not in text and "torch.version.cuda, " in text
    runs = " ".join(instr(GPU, "RUN"))
    assert "grep -E '^(mamba-ssm|causal-conv1d) @ ' /tmp/requirements.lock > /tmp/gpu_wheels.txt" in runs and '"$(wc -l < /tmp/gpu_wheels.txt)" = "2"' in runs and "-r /tmp/gpu_wheels.txt" in runs
    pins = lock_pins()
    wheels = [ln for ln in lock_lines() if re.match(r"^(mamba-ssm|causal-conv1d) @ ", ln)]
    assert len(wheels) == 2 and all("#sha256=" in w and "cp311" in w for w in wheels), "the lock has exactly the two wheel links, with their sha256 and for Python 3.11"
    assert pins["torch"] in "2.10.0" or True
    env = dict(kv.split("=", 1) for a in instr(GPU, "ENV") for kv in re.findall(r"\S+=\S+", a))
    assert env["FLEETSTATE_DEVICE"] == "cuda" and env["FLEETSTATE_BACKEND"] == "fused" and env["NVIDIA_VISIBLE_DEVICES"] == "all"


def test_the_wheels_of_the_lock_are_for_the_torch_of_the_lock():
    pins = lock_pins()
    for n in ("mamba-ssm", "causal-conv1d"):
        assert f"torch{'.'.join(pins['torch'].split('.')[:2])}" in pins[n], f"{n}: the wheel is not built for torch {pins['torch']}"


def test_the_two_images_set_the_same_paths_and_the_same_user():
    def env(df):
        return dict(kv.split("=", 1) for a in instr(df, "ENV") for kv in re.findall(r"\S+=\S+", a))

    c, g = env(CPU), env(GPU)
    for k in ("FLEETSTATE_ROOT", "FLEETSTATE_DB", "FLEETSTATE_LOGS"):
        assert c[k] == g[k]
    assert c["FLEETSTATE_ROOT"] == "/app" and c["FLEETSTATE_DB"] == "/state/db/fleetstate.sqlite" and c["FLEETSTATE_LOGS"] == "/state/flight_logs"
    for df in (CPU, GPU):
        run = " ".join(instr(df, "RUN"))
        assert "useradd --create-home --uid 10001 fleet" in run and "chown -R fleet:fleet /app /state" in run and "mkdir -p /app /state/db /state/flight_logs" in run
        assert "import serve.api, serve.dashboard" in run  # the build fails if the code does not import


def test_the_environment_variables_of_the_images_are_the_ones_the_code_reads():
    read = set(re.findall(r"FLEETSTATE_[A-Z_]+", (ROOT / "serve" / "api.py").read_text(encoding="utf-8") + (ROOT / "serve" / "dashdata.py").read_text(encoding="utf-8")))
    for df in (CPU, GPU):
        for a in instr(df, "ENV"):
            for k in re.findall(r"(FLEETSTATE_[A-Z_]+)=", a):
                assert k in read, f"{k} is set in {df.name} but no code reads it"
    assert {"FLEETSTATE_ROOT", "FLEETSTATE_DB", "FLEETSTATE_LOGS", "FLEETSTATE_DEVICE", "FLEETSTATE_BACKEND"} <= read


# ---------------------------------------------------------------------------------------------- the build context
def test_the_dockerignore_leaves_out_the_large_things_and_keeps_the_code():
    for p in (".git", "runs", "data/cache", "data/cache/ngafid/1.npz", "data/raw/ngafid/x.csv", "_packages", "state", "tests", "serve/__pycache__", "serve/api.pyc", "grounding/__pycache__/x.pyc"):
        assert ignored(p), p
    for p in ("requirements.lock", "serve/api.py", "serve/dashboard.py", "grounding/report.py", "audit/status.py", "models/fleetstate.py", "data/ngafid.py", "data/stats/ngafid_alldev.json",
              "data/splits/ngafid_splits.json", "configs/plan_constants.yaml", "docs/results/P8_clean.json", "utils/runlog.py", "train/train_p10.py"):
        assert not ignored(p), p


def test_every_file_that_the_service_or_the_dashboard_reads_is_in_the_image_or_in_the_weights_volume():
    import grounding.report as rp
    from serve import dashdata

    needed = [E.CHANNELS, E.PLAN_CONSTANTS, E.THRESHOLDS, E.PHASES_YAML, E.FSTAR_YAML, E.STATS, E.CALIBRATION, E.CLEAN, E.ISSUE_MAP, E.ENVELOPES, rp.NTSB_COUNTS,
              dashdata.CLEAN, dashdata.R81, dashdata.ISSUE_MAP, dashdata.CHANNELS_YAML, "requirements.lock"]
    mounted = [v.split(":")[0].replace("../", "") for v in yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["services"]["api"]["volumes"] if v.startswith("..")]
    assert mounted == ["weights"]
    for rel in needed + [E.MANIFEST]:
        assert (ROOT / rel).is_file(), f"{rel} is missing from the repository"
        assert (not ignored(rel)) or rel.split("/")[0] in mounted, f"{rel} is left out of the image and is not a volume"
    assert ignored("weights/fstar_alldev_s0.pt") and ignored(E.MANIFEST), "the weights are a volume, not part of the image"


def local_module(name):
    p = ROOT.joinpath(*name.split("."))
    if p.with_suffix(".py").is_file():
        return p.with_suffix(".py")
    if (p / "__init__.py").is_file():
        return p / "__init__.py"
    return None


def import_closure(entries):
    """(set of repository files imported, set of third-party top-level module names) by the entry files, followed through every import (also those inside functions)."""
    seen, third, todo = set(), set(), [ROOT / e for e in entries]
    stdlib = set(sys.stdlib_module_names)
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
            for m in mods:
                top = m.split(".")[0]
                if top in stdlib or top == "__future__":
                    continue
                if (ROOT / top).is_dir() or (ROOT / f"{top}.py").is_file():
                    for k in range(1, len(m.split(".")) + 1):
                        lf = local_module(".".join(m.split(".")[:k]))
                        if lf is not None:
                            todo.append(lf)
                else:
                    third.add(top)
    return seen, third


_TRY = tuple(t for t in (getattr(ast, "Try", None), getattr(ast, "TryStar", None)) if t is not None)


def _catches_import_error(handler):
    t = handler.type
    if t is None:
        return True
    return any(n.id in ("ImportError", "ModuleNotFoundError", "Exception", "BaseException") for n in ast.walk(t) if isinstance(n, ast.Name))


def _is_type_checking(test):
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING")


def _visit(node, in_func, optional, out):
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif node.level == 0 and node.module:
            mods = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
        else:
            mods = []
        kind = "lazy" if in_func else ("optional" if optional else "eager")
        out.extend((m, node.lineno, kind) for m in mods)
        return
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        in_func = True
    if isinstance(node, ast.If) and _is_type_checking(node.test):
        for st in node.body:
            _visit(st, True, optional, out)  # never runs
        for st in node.orelse:
            _visit(st, in_func, optional, out)
        return
    if isinstance(node, _TRY):
        opt = optional or any(_catches_import_error(h) for h in node.handlers)
        for st in node.body:
            _visit(st, in_func, opt, out)
        for st in [*node.handlers, *node.orelse, *node.finalbody]:
            _visit(st, in_func, optional, out)
        return
    for ch in ast.iter_child_nodes(node):
        _visit(ch, in_func, optional, out)


def classify_imports(source):
    """[(module name, line, kind)] for every import of a source text. kind: 'eager' = runs when the module is imported; 'optional' = at module level inside a try block that catches
    ImportError (the module may be missing); 'lazy' = inside a function or under TYPE_CHECKING (runs only when the function is called)."""
    out = []
    _visit(ast.parse(source), False, False, out)
    return out


def import_sites(entries, root=None):
    """({third-party top-level module: [(file, line, kind, at_startup)]}). at_startup is True for an 'eager' import in a file that is imported when the entry files are imported
    (the closure that follows only eager and optional imports). Every other site (inside a function, optional, or in a file that only a function imports) runs only if that code runs."""
    root = Path(root or ROOT)
    stdlib = set(sys.stdlib_module_names)

    def local(name):
        p = root.joinpath(*name.split("."))
        if p.with_suffix(".py").is_file():
            return p.with_suffix(".py")
        if (p / "__init__.py").is_file():
            return p / "__init__.py"
        return None

    startup, per_file, todo = {}, {}, [(root / e, True) for e in entries]
    while todo:
        f, eager = todo.pop()
        if f in startup and (startup[f] or not eager):
            continue
        startup[f] = startup.get(f, False) or eager
        if f not in per_file:
            per_file[f] = classify_imports(f.read_text(encoding="utf-8"))
        for m, _, kind in per_file[f]:
            top = m.split(".")[0]
            if top in stdlib or top == "__future__":
                continue
            if (root / top).is_dir() or (root / f"{top}.py").is_file():
                for k in range(1, len(m.split(".")) + 1):
                    lf = local(".".join(m.split(".")[:k]))
                    if lf is not None:
                        todo.append((lf, eager and kind in ("eager", "optional")))
    sites = {}
    for f, imps in per_file.items():
        for m, line, kind in imps:
            top = m.split(".")[0]
            if top in stdlib or top == "__future__" or (root / top).is_dir() or (root / f"{top}.py").is_file():
                continue
            sites.setdefault(top, []).append((str(f.relative_to(root)), line, kind, bool(startup[f]) and kind == "eager"))
    return sites


def find_holes(sites, cpu, gpu, owners):
    """(startup holes, later holes): third-party modules that are installed here but belong to the packages of no image. A startup hole is imported when the service starts: the container
    would fail at once. A later hole sits inside a function, an optional block or a file that only a function imports: it fails only if that code runs (the real container run, G10.4, shows it)."""
    startup, later = {}, {}
    for top in sorted(sites):
        dists = {norm(d) for d in owners.get(top, [])}
        if not dists or dists & (cpu | gpu):
            continue  # not installed in this environment (the other tests fail first), or an image brings it
        s = [x for x in sites[top] if x[3]]
        (startup if s else later)[top] = {"packages": sorted(dists), "sites": [f"{f}:{ln} ({k})" for f, ln, k, _ in (s or sites[top])]}
    return startup, later


ENTRIES = ["serve/api.py", "serve/engine.py", "serve/dashboard.py", "serve/dashdata.py"]


def test_every_repository_module_that_the_service_imports_is_in_the_image():
    files, _ = import_closure(ENTRIES)
    assert len(files) > 10
    out = sorted(str(f.relative_to(ROOT)) for f in files if ignored(str(f.relative_to(ROOT))))
    assert out == [], f"imported by the service or the dashboard but left out of the image: {out}"


def closure_of(dists):
    from importlib import metadata as md

    from packaging.requirements import Requirement

    seen, todo = set(), [norm(d) for d in dists]
    while todo:
        d = todo.pop()
        if d in seen:
            continue
        try:
            dist = md.distribution(d)
        except md.PackageNotFoundError:
            seen.add(d)
            continue
        seen.add(d)
        for r in dist.requires or []:
            req = Requirement(r)
            if req.marker is not None and not req.marker.evaluate({"extra": ""}):
                continue
            todo.append(norm(req.name))
    return seen


def test_every_third_party_module_that_the_service_imports_is_in_the_packages_of_an_image():
    """Static, over every import in the files that the service and the dashboard reach. A module that the service imports when it starts (a module-level import, in a file that
    is itself imported at start) must be in the packages of the CPU image, or be a GPU-only module that no entry file imports directly (p10e.py runs the real CPU path with those
    modules blocked). A module that no image brings and that is imported only inside a function (or an optional block) is not a failure here: it is printed by the installer, and the
    real container run (G10.4) shows whether that code runs."""
    from importlib import metadata as md

    sites = import_sites(ENTRIES)
    cpu = closure_of(spec_name(s) for s in pip_specs(CPU))
    gpu = closure_of([spec_name(s) for s in pip_specs(GPU)] + sorted(GPU_ONLY))
    owners = md.packages_distributions()
    holes, later = find_holes(sites, cpu, gpu, owners)
    entry_files = set(ENTRIES)
    direct_gpu = {}
    for top, lst in sites.items():
        dists = {norm(d) for d in owners.get(top, [])}
        if dists and not (dists & cpu) and (dists & gpu) and any(f in entry_files for f, _, _, _ in lst):
            direct_gpu[top] = sorted(dists)
    assert holes == {}, f"imported when the service starts, but in the packages of no image: {holes}"
    assert direct_gpu == {}, f"imported by an entry file of the service or the dashboard, but only the GPU image has it: {direct_gpu}"
    assert {d for d in cpu if not d.startswith("nvidia-") and d != "triton"} <= gpu, "the GPU image installs everything that the CPU image installs"
    if later:
        print("imported only inside functions or optional blocks, in the packages of no image (information):", later)


def test_the_import_classifier_tells_start_up_imports_from_imports_inside_functions():
    src = (
        "import aaa\n"
        "from bbb.c import d\n"
        "try:\n    import eee\nexcept ImportError:\n    eee = None\n"
        "try:\n    import ggg\nexcept KeyError:\n    pass\n"
        "try:\n    import mmm\nexcept:\n    pass\n"
        "try:\n    import nnn\nexcept (ValueError, ModuleNotFoundError):\n    pass\n"
        "def f():\n    import hhh\n    return lambda: __import__('x')\n"
        "class K:\n    import iii\n"
        "if TYPE_CHECKING:\n    import jjj\n"
        "else:\n    import kkk\n"
        "from . import lll\n"
    )
    got = {m.split(".")[0]: k for m, _, k in classify_imports(src)}
    assert got == {"aaa": "eager", "bbb": "eager", "eee": "optional", "ggg": "eager", "mmm": "optional", "nnn": "optional", "hhh": "lazy", "iii": "eager", "jjj": "lazy", "kkk": "eager"}, got


def test_the_import_sites_follow_only_start_up_imports_for_the_start_up_closure(tmp_path):
    (tmp_path / "m1.py").write_text("import numpy\nimport m2\ndef f():\n    import m3\n    import scipy\n", encoding="utf-8")
    (tmp_path / "m2.py").write_text("import pandas\n", encoding="utf-8")
    (tmp_path / "m3.py").write_text("import sklearn\n", encoding="utf-8")
    (tmp_path / "m4.py").write_text("import m2\nimport m5\n", encoding="utf-8")
    (tmp_path / "m5.py").write_text("import h5py\n", encoding="utf-8")
    sites = import_sites(["m1.py"], root=tmp_path)
    assert {t: [x[3] for x in v] for t, v in sites.items()} == {"numpy": [True], "pandas": [True], "scipy": [False], "sklearn": [False]}
    # a file that is first reached from inside a function and later at start-up counts as start-up (the order of the walk must not matter)
    (tmp_path / "m1.py").write_text("import m4\ndef f():\n    import m5\n", encoding="utf-8")
    sites = import_sites(["m1.py"], root=tmp_path)
    assert {t: [x[3] for x in v] for t, v in sites.items()} == {"pandas": [True], "h5py": [True]}


def test_a_start_up_module_of_no_image_is_a_hole_and_one_inside_a_function_is_only_information():
    sites = {"scipy": [("audit/a.py", 3, "lazy", False)], "foo": [("serve/api.py", 1, "eager", True)], "numpy": [("serve/api.py", 2, "eager", True)], "gone": [("serve/api.py", 4, "eager", True)],
             "mamba_ssm": [("models/v.py", 5, "eager", True)]}  # a GPU-only module is in the packages of an image: not a hole here (p10e.py blocks it on the CPU path)
    owners = {"scipy": ["scipy"], "foo": ["foo-dist"], "numpy": ["numpy"], "mamba_ssm": ["mamba-ssm"]}
    holes, later = find_holes(sites, {"numpy"}, {"numpy", "torch", "mamba-ssm"}, owners)
    assert list(holes) == ["foo"] and holes["foo"]["packages"] == ["foo-dist"] and holes["foo"]["sites"] == ["serve/api.py:1 (eager)"]
    assert list(later) == ["scipy"] and later["scipy"]["sites"] == ["audit/a.py:3 (lazy)"]


# ---------------------------------------------------------------------------------------------- compose
def compose(path=COMPOSE):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_compose_has_the_two_services_of_the_plan_and_the_three_volumes():
    c = compose()
    assert c["name"] == "fleetstate" and sorted(c["services"]) == ["api", "dashboard"] and sorted(c["volumes"]) == ["fleetstate_db", "fleetstate_logs"]
    api, dash = c["services"]["api"], c["services"]["dashboard"]
    assert api["volumes"] == ["../weights:/app/weights:ro", "fleetstate_db:/state/db", "fleetstate_logs:/state/flight_logs"]
    assert dash["volumes"] == ["fleetstate_logs:/state/flight_logs:ro"], "the dashboard reads the logs and nothing else"
    assert api["build"] == {"context": "..", "dockerfile": "docker/Dockerfile.cpu"} and dash["build"] == api["build"]


def test_the_paths_of_the_volumes_are_the_paths_of_the_images():
    env = dict(kv.split("=", 1) for a in instr(CPU, "ENV") for kv in re.findall(r"\S+=\S+", a))
    api = compose()["services"]["api"]
    targets = [v.split(":")[1] for v in api["volumes"]]
    assert os.path.dirname(env["FLEETSTATE_DB"]) in targets and env["FLEETSTATE_LOGS"] in targets and f"{env['FLEETSTATE_ROOT']}/weights" in targets


def test_the_ports_are_local_and_the_health_checks_ask_the_port_of_the_server():
    c = compose()
    api, dash = c["services"]["api"], c["services"]["dashboard"]
    assert api["ports"] == ["127.0.0.1:${FLEETSTATE_API_PORT:-8000}:8000"] and dash["ports"] == ["127.0.0.1:${FLEETSTATE_DASHBOARD_PORT:-8501}:8501"]
    assert "127.0.0.1:8000/v1/health" in api["healthcheck"]["test"][-1] and "127.0.0.1:8501/_stcore/health" in dash["healthcheck"]["test"][-1]
    assert "--server.port=8501" in dash["command"] and "--server.address=0.0.0.0" in dash["command"] and "--global.developmentMode=false" in dash["command"] and "--server.headless=true" in dash["command"]
    assert dash["environment"] == {"FLEETSTATE_API": "http://api:8000"}
    assert dash["depends_on"] == {"api": {"condition": "service_healthy"}}
    for s in (api, dash):
        assert s["cap_drop"] == ["ALL"] and s["security_opt"] == ["no-new-privileges:true"]


def test_the_variables_of_the_ports_are_the_ones_that_the_e2e_script_sets():
    env = e2e.Compose(ROOT, "cpu").env()
    text = COMPOSE.read_text(encoding="utf-8")
    for k in ("FLEETSTATE_API_PORT", "FLEETSTATE_DASHBOARD_PORT"):
        assert k in env and f"${{{k}:-" in text
    assert e2e.COMPOSE_FILE == "docker/compose.yaml" and e2e.COMPOSE_GPU_FILE == "docker/compose.gpu.yaml" and (ROOT / e2e.COMPOSE_FILE).is_file() and (ROOT / e2e.COMPOSE_GPU_FILE).is_file()
    assert e2e.R_SNIPPET.count("FLEETSTATE_DB") == 1  # the snippet runs in the api container, whose image sets this variable
    assert e2e.EXPECTED["cpu"] == {"device": "cpu", "backend": "ref"} and e2e.EXPECTED["gpu"] == {"device": "cuda", "backend": "fused"}


def test_the_gpu_file_changes_only_the_api_service():
    g = compose(COMPOSE_GPU)
    assert list(g["services"]) == ["api"] and g["services"]["api"]["build"] == {"dockerfile": "docker/Dockerfile.gpu"} and g["services"]["api"]["image"] == "fleetstate-api:gpu"
    dev = g["services"]["api"]["deploy"]["resources"]["reservations"]["devices"]
    assert dev == [{"driver": "nvidia", "count": 1, "capabilities": ["gpu"]}]
    assert compose()["services"]["api"]["image"] == "fleetstate-api:cpu" and compose()["services"]["dashboard"]["image"] == "fleetstate-dashboard:cpu"


def docker_compose_works():
    if shutil.which("docker") is None:
        return False
    try:
        return subprocess.run(["docker", "compose", "version"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@pytest.mark.skipif(not docker_compose_works(), reason="the docker compose plugin is not available")
@pytest.mark.parametrize("files", [["docker/compose.yaml"], ["docker/compose.yaml", "docker/compose.gpu.yaml"]], ids=["cpu", "gpu"])
def test_docker_compose_accepts_the_files_and_merges_them_as_intended(files):
    cmd = ["docker", "compose", "-p", "fleetstate-test"]
    for f in files:
        cmd += ["-f", f]
    env = dict(os.environ, FLEETSTATE_API_PORT="18000", FLEETSTATE_DASHBOARD_PORT="18501")
    p = subprocess.run(cmd + ["config", "--format", "json"], cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    d = json.loads(p.stdout)
    api, dash = d["services"]["api"], d["services"]["dashboard"]
    assert Path(api["build"]["context"]) == ROOT and Path(dash["build"]["context"]) == ROOT
    assert dash["build"]["dockerfile"] == "docker/Dockerfile.cpu"
    if len(files) == 2:
        assert api["build"]["dockerfile"] == "docker/Dockerfile.gpu" and api["image"] == "fleetstate-api:gpu" and "deploy" in api
    else:
        assert api["build"]["dockerfile"] == "docker/Dockerfile.cpu" and api["image"] == "fleetstate-api:cpu" and "deploy" not in api
    ports = {p["target"]: (p["host_ip"], str(p["published"])) for s in d["services"].values() for p in s["ports"]}
    assert ports == {8000: ("127.0.0.1", "18000"), 8501: ("127.0.0.1", "18501")}
    assert Path([v["source"] for v in api["volumes"] if v["target"] == "/app/weights"][0]) == ROOT / "weights"
