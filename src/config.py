"""Configuration loading and run provenance.

Why this module exists at all: a result you cannot trace back to the settings that
produced it is not a result. `config.yaml` holds every knob, `load_config` reads it,
and `run_info` records the config, the seed, the git commit and the installed package
versions into `results/run_info.json` on every run.
"""
from __future__ import annotations

import json
import platform
import random
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRACKED_PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy", "rdkit", "torch", "matplotlib")


@dataclass(frozen=True)
class Paths:
    """Absolute paths, created on demand, so no module has to guess where things live."""

    root: Path
    raw: Path
    processed: Path
    reference: Path
    results: Path

    def ensure(self) -> "Paths":
        for p in (self.raw, self.processed, self.reference, self.results,
                  self.results / "tables", self.results / "figures"):
            p.mkdir(parents=True, exist_ok=True)
        return self


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read config.yaml and attach resolved absolute paths under the key "_paths"."""
    cfg_path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(cfg_path, encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)
    cfg["_config_path"] = str(cfg_path)
    p = cfg["paths"]
    cfg["_paths"] = Paths(
        root=PROJECT_ROOT,
        raw=PROJECT_ROOT / p["raw_dir"],
        processed=PROJECT_ROOT / p["processed_dir"],
        reference=PROJECT_ROOT / p["reference_dir"],
        results=PROJECT_ROOT / p["results_dir"],
    )
    return cfg


def paths(cfg: dict[str, Any]) -> Paths:
    return cfg["_paths"]


def set_seeds(seed: int) -> None:
    """Seed every RNG we use. Torch is seeded lazily so importing it stays optional."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(False)  # CPU kernels here are already deterministic
    except ImportError:  # pragma: no cover - torch is a hard dependency in practice
        pass


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
            capture_output=True, text=True, timeout=10, check=False,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def package_versions() -> dict[str, str]:
    out = {}
    for pkg in TRACKED_PACKAGES:
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = "not installed"
    return out


def write_run_info(cfg: dict[str, Any], extra: dict[str, Any] | None = None) -> Path:
    """Snapshot everything needed to reproduce this run."""
    info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": package_versions(),
        "seed": cfg["seed"],
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
    }
    if extra:
        info.update(extra)
    out = paths(cfg).results / "run_info.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
    return out
