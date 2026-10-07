"""Run directory writer (PLAN P0.11).

Each run writes runs/<run_id>/config.yaml, metrics.json, commit.txt, and env.txt.
A run directory is written one time. RunLog refuses to reuse a run id (PLAN R7).
"""

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import yaml

__all__ = ["RunLog"]

REPO_ROOT = Path(__file__).resolve().parents[1]
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_PACKAGES = [
    "torch", "mamba-ssm", "causal-conv1d", "numpy", "pandas", "dask", "pyarrow", "h5py",
    "scikit-learn", "scipy", "tsai", "concept-erasure", "fastapi", "uvicorn", "pydantic",
    "httpx", "streamlit", "matplotlib", "pyyaml", "tensorboard", "pytest",
]
_HASHED_FILES = ["requirements.lock", "configs/plan_constants.yaml"]


def _json_default(obj):
    if hasattr(obj, "item") and getattr(obj, "ndim", None) == 0:
        return obj.item()  # NumPy scalar or 0-d tensor
    if hasattr(obj, "tolist"):
        return obj.tolist()  # NumPy array or tensor
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (set, tuple)):
        return list(obj)
    raise TypeError(f"cannot write {type(obj).__name__} to a run log")


def _git(args, cwd):
    try:
        done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def _commit_text(repo_root, exclude=None):
    """exclude: a path in the repository (the runs root) that does not count as a change."""
    head = _git(["rev-parse", "HEAD"], repo_root)
    if head is None:
        return "commit: none\ndirty: unknown\n"
    args = ["status", "--porcelain"]
    if exclude:
        args += ["--", ".", f":(exclude){exclude}"]
    status = _git(args, repo_root)
    dirty = "unknown" if status is None else str(bool(status)).lower()
    return f"commit: {head}\ndirty: {dirty}\n"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _driver_version():
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    return done.stdout.strip().splitlines()[0] if done.returncode == 0 and done.stdout.strip() else "unknown"


def _env_text(repo_root):
    lines = [
        f"time_utc: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"python: {sys.version.split()[0]}",
        f"platform: {platform.platform()}",
        f"conda_env: {os.environ.get('CONDA_DEFAULT_ENV', 'none')}",
    ]
    try:
        import torch

        lines.append(f"torch: {torch.__version__}")
        lines.append(f"torch_cuda: {torch.version.cuda}")
        lines.append(f"cuda_available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            lines.append(f"gpu: {torch.cuda.get_device_name(0)}")
            lines.append(f"gpu_capability: {torch.cuda.get_device_capability(0)}")
            lines.append(f"nvidia_driver: {_driver_version()}")
    except ImportError:
        lines.append("torch: not installed")
    for name in _PACKAGES:
        try:
            lines.append(f"{name}: {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            lines.append(f"{name}: not installed")
    for rel in _HASHED_FILES:
        path = Path(repo_root) / rel
        lines.append(f"sha256 {rel}: {_sha256(path) if path.is_file() else 'missing'}")
    return "\n".join(lines) + "\n"


class RunLog:
    """Create runs/<run_id>/ and write config.yaml, commit.txt, and env.txt.

    Call write_metrics() when the run ends. Both steps refuse to overwrite a file.
    """

    def __init__(self, run_id, config, root="runs", repo_root=None):
        if not isinstance(run_id, str) or not _RUN_ID.match(run_id):
            raise ValueError("run_id must match [A-Za-z0-9][A-Za-z0-9._-]*")
        self.run_id = run_id
        self.repo_root = Path(repo_root) if repo_root is not None else REPO_ROOT
        root = Path(root)
        if not root.is_absolute():
            root = self.repo_root / root
        self.dir = root / run_id
        self.dir.mkdir(parents=True, exist_ok=False)  # FileExistsError when the run id is used
        plain_config = json.loads(json.dumps(config, default=_json_default))
        (self.dir / "config.yaml").write_text(yaml.safe_dump(plain_config, sort_keys=False))
        try:  # run directories do not make the repository "dirty"
            exclude = root.resolve().relative_to(self.repo_root.resolve()).as_posix()
        except ValueError:
            exclude = None
        (self.dir / "commit.txt").write_text(_commit_text(self.repo_root, None if exclude in ("", ".") else exclude))
        (self.dir / "env.txt").write_text(_env_text(self.repo_root))

    def write_metrics(self, metrics):
        path = self.dir / "metrics.json"
        if path.exists():
            raise FileExistsError(f"{path} exists")
        path.write_text(json.dumps(metrics, indent=2, default=_json_default) + "\n")
        return path
