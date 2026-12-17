"""Collusion: combine c fingerprinted copies of one model into a copy that implicates none.

Strategies act weight by weight; where the copies agree the weight is kept (the colluders cannot
see a mark there). Where they differ:

  average     the mean of the copies
  median      the median (the mean of the middle two for an even count)
  interleave  one copy's value, chosen at random per weight
  tensorwise  one copy's whole tensor, chosen at random per tensor
  minority    the value held by fewer copies (two-level differences), else the mean
  majority    the value held by more copies, else the mean
  minmax      the midpoint of the smallest and largest value
  noise       the mean plus Gaussian noise of `noise` times the typical step between copies,
              added to every weight of a tensor that differs (also where the copies agree)

Written through `llmscan.patch.apply_edit`. Peak memory: c + 2 arrays the size of the largest
tensor that differs.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from llmscan import ops
from llmscan.checkpoint import open_checkpoint
from llmscan.patch import apply_edit
from llmscan.safetensors_io import FLOAT_DTYPES, CheckpointError

STRATEGIES = ("average", "median", "interleave", "tensorwise", "minority", "majority", "minmax", "noise")


def combine(x: np.ndarray, strategy: str, rng: np.random.Generator, noise: float = 1.0) -> np.ndarray:
    """x: c x n float32 -> n values."""
    c = x.shape[0]
    lo, hi = x.min(0), x.max(0)
    if strategy == "average":
        return x.mean(0, dtype=np.float64).astype(np.float32)
    if strategy == "median":
        return np.median(x, axis=0).astype(np.float32)
    if strategy == "minmax":
        return ((lo.astype(np.float64) + hi) / 2).astype(np.float32)
    if strategy == "interleave":
        return x[rng.integers(0, c, x.shape[1]), np.arange(x.shape[1])]
    if strategy == "tensorwise":
        return x[int(rng.integers(0, c))]
    if strategy in ("minority", "majority"):
        mid = (lo.astype(np.float64) + hi) / 2
        ones = (x > mid).sum(0)
        pick_high = (ones < c - ones) if strategy == "minority" else (ones > c - ones)
        tie = ones * 2 == c
        out = np.where(pick_high, hi, lo)
        out = np.where(tie, np.where(rng.integers(0, 2, x.shape[1]) == 1, hi, lo), out)
        return np.where(hi == lo, lo, out).astype(np.float32)
    if strategy == "noise":
        mean = x.mean(0, dtype=np.float64)
        differs = hi != lo
        step = float(np.mean((hi - lo)[differs])) if differs.any() else 0.0
        return (mean + rng.standard_normal(x.shape[1]) * noise * step).astype(np.float32)
    raise ops.OperationError(f"unknown strategy {strategy}")


def attack(paths: list[Path], out: Path, strategy: str, seed: int, noise: float, job: ops.Job, dry_run: bool = False) -> dict:
    if strategy not in STRATEGIES:
        raise ops.OperationError(f"strategy must be one of {', '.join(STRATEGIES)}")
    try:
        others = [open_checkpoint(p) for p in paths[1:]]
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None

    def edit(name, info, ckpt):
        if info.dtype not in FLOAT_DTYPES:
            return None
        for k in others:
            if name not in k.tensors or k.tensors[name].shape != info.shape:
                raise ops.OperationError(f"{name}: the copies do not hold the same tensors")
        x = np.stack([ckpt.to_float32(name).ravel()] + [k.to_float32(name).ravel() for k in others])
        if not (x != x[0]).any():
            return None
        s = int.from_bytes(hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8], "little")
        return combine(x, strategy, np.random.default_rng(s), noise).reshape(info.shape)

    try:
        return apply_edit(paths[0], out, edit, {"operation": "watermark.collusion.attack", "strategy": strategy, "seed": seed,
                                                "noise": noise, "copies": [str(p) for p in paths]}, dry_run=dry_run, job=job)
    finally:
        for k in others:
            k.close()
