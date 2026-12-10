"""Bounded-memory reductions over stored matrices (row and column squared norms, block by block)."""

from __future__ import annotations

import numpy as np

from llmscan.safetensors_io import Checkpoint

BLOCK_BYTES = 64 << 20  # float32 bytes decoded at once


def _rows_per_block(width: int) -> int:
    return max(1, BLOCK_BYTES // (4 * max(1, width)))


def row_sq_norms(ckpt: Checkpoint, name: str) -> np.ndarray:
    t = ckpt.tensors[name]
    rows, width = t.shape
    out = np.empty(rows, np.float64)
    step = _rows_per_block(width)
    for a in range(0, rows, step):
        b = min(rows, a + step)
        x = ckpt.matrix_rows(name, a, b, None, np.float32)
        out[a:b] = np.einsum("ij,ij->i", x, x, dtype=np.float64)
    return out


def col_sq_norms(ckpt: Checkpoint, name: str) -> np.ndarray:
    t = ckpt.tensors[name]
    rows, width = t.shape
    out = np.zeros(width, np.float64)
    step = _rows_per_block(width)
    for a in range(0, rows, step):
        x = ckpt.matrix_rows(name, a, min(rows, a + step), None, np.float32)
        out += np.einsum("ij,ij->j", x, x, dtype=np.float64)
    return out


def robust(x: np.ndarray) -> tuple[float, float]:
    """Median and MAD scaled to a Gaussian standard deviation."""
    m = float(np.median(x))
    return m, float(1.4826 * np.median(np.abs(x - m)))
