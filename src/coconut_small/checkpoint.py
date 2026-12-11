"""Private CPU training checkpoints, written at completed optimizer-step boundaries.

Use a single writer. A checkpoint is never an inference artifact. Resume into fresh
objects and restore before drawing the next batch or initializing data iterators.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

_SCHEMA = 1


@dataclass(frozen=True)
class ResumeProgress:
    """Global completed steps plus the stage-local cursor to the next batch."""

    optimizer_steps: int
    stage: int
    epoch: int
    next_batch: int

    def __post_init__(self) -> None:
        if any(type(v) is not int or v < 0 for v in asdict(self).values()):
            raise ValueError("progress counters must be nonnegative integers")


def resume_fingerprint(contract: Mapping[str, Any]) -> str:
    """Hash JSON-only immutable run inputs; exclude timestamps and output paths."""
    required = {"model", "data", "training", "software"}
    if not required.issubset(contract):
        raise ValueError(f"missing resume identity fields: {sorted(required - set(contract))}")
    canonical = json.dumps(dict(contract), sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _cpu_only(value: Any) -> None:
    if isinstance(value, torch.Tensor) and value.device.type != "cpu":
        raise ValueError("resume checkpoint supports CPU tensors only")
    if isinstance(value, Mapping):
        for item in value.values():
            _cpu_only(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _cpu_only(item)


def _rng_state(generators: Mapping[str, torch.Generator]) -> dict:
    if any(not isinstance(k, str) or g.device.type != "cpu" for k, g in generators.items()):
        raise ValueError("named generators must have string names and be CPU generators")
    try:
        import numpy as np
    except ImportError:
        np_state = None
    else:
        kind, words, pos, has_gaussian, cached = np.random.get_state()
        np_state = (kind, words.tolist(), pos, has_gaussian, cached)
    return {"python": random.getstate(), "torch": torch.random.get_rng_state(),
            "numpy": np_state, "generators": {k: g.get_state() for k, g in generators.items()}}


def _restore_rng(saved: dict, generators: Mapping[str, torch.Generator]) -> None:
    random.setstate(saved["python"])
    torch.random.set_rng_state(saved["torch"])
    if saved["numpy"] is not None:
        import numpy as np
        kind, words, pos, has_gaussian, cached = saved["numpy"]
        np.random.set_state((kind, np.array(words, dtype=np.uint32), pos, has_gaussian, cached))
    for name, generator in generators.items():
        generator.set_state(saved["generators"][name])


def save_resume(path: str | Path, model, optimizer, progress: ResumeProgress,
                contract: Mapping[str, Any], *, scheduler=None,
                generators: Mapping[str, torch.Generator] | None = None) -> None:
    """Save after clearing gradients and before advancing the batch cursor again."""
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise ValueError("save only at optimizer boundaries after zero_grad(set_to_none=True)")
    payload = {
        "schema": _SCHEMA, "kind": "private_cpu_scientific_resume",
        "fingerprint": resume_fingerprint(contract),
        "progress": asdict(progress), "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": None if scheduler is None else scheduler.state_dict(),
        "rng": _rng_state(generators or {}),
    }
    _cpu_only(payload)
    path = Path(path)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", prefix=f".{path.name}.", suffix=".tmp",
                                         dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        if os.name == "posix":
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def load_resume(path: str | Path, model, optimizer, contract: Mapping[str, Any], *,
                scheduler=None, generators: Mapping[str, torch.Generator] | None = None) -> ResumeProgress:
    """Load only a private scientific training checkpoint; RNG is restored last."""
    _cpu_only(model.state_dict())
    _cpu_only(optimizer.state_dict())
    active = _rng_state(generators or {})
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or (saved.get("schema"), saved.get("kind")) != (
            _SCHEMA, "private_cpu_scientific_resume"):
        raise ValueError("not a supported private CPU scientific resume checkpoint")
    if saved["fingerprint"] != resume_fingerprint(contract):
        raise ValueError("resume fingerprint mismatch: model, data, training or software changed")
    progress = ResumeProgress(**saved["progress"])
    if (scheduler is None) != (saved["scheduler"] is None):
        raise ValueError("scheduler presence differs from the checkpoint")
    if set(active["generators"]) != set(saved["rng"]["generators"]):
        raise ValueError("named generators differ from the checkpoint")
    if (active["numpy"] is None) != (saved["rng"]["numpy"] is None):
        raise ValueError("NumPy availability differs from the checkpoint")
    model.load_state_dict(saved["model"], strict=True)
    if scheduler is not None:
        scheduler.load_state_dict(saved["scheduler"])
    optimizer.load_state_dict(saved["optimizer"])
    optimizer.zero_grad(set_to_none=True)
    _restore_rng(saved["rng"], generators or {})
    return progress
