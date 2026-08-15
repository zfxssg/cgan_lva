"""Small runtime helpers shared by commands and training code."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch without changing global paths."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve ``auto``, ``cpu``, ``cuda``, or an explicit torch device."""

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this environment")
    return device


def ensure_new_output(path: str | Path, overwrite: bool = False) -> Path:
    """Create the parent directory and guard against accidental overwrites."""

    output = Path(path).expanduser().resolve()
    if output.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output}. Pass --overwrite to replace it."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def synchronize(device: torch.device) -> None:
    """Synchronize CUDA for correct wall-clock measurement."""

    if device.type == "cuda":
        torch.cuda.synchronize(device)

