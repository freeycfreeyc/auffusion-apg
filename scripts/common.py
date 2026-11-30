"""Shared helpers for scripts: metadata, paths, dtype parsing."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_dtype(name: str):
    return {"fp16": torch.float16, "fp32": torch.float32}[name]


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def git_hash(path: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def env_meta() -> dict:
    import diffusers
    import numpy
    import transformers

    meta = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "diffusers": diffusers.__version__,
        "transformers": transformers.__version__,
        "numpy": numpy.__version__,
        "repo_git": git_hash(ROOT),
        "upstream_git": git_hash(ROOT / "third_party" / "Auffusion"),
    }
    if torch.cuda.is_available():
        meta["gpu"] = torch.cuda.get_device_name(0)
        meta["gpu_mem_total_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
    return meta


def config_hash(cfg: dict) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
