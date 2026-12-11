"""One-pass measurements of a single stored tensor, for the reference-free weight checks.

Peak memory per tensor: one float32 copy, plus for a matrix whose smaller side is n <= SPECTRAL_MAX_SIDE
an n-by-n float64 Gram matrix and its eigenvectors (3 * 8 * n^2 bytes; 400 MiB at n = 4096). Tensors
above `max_bytes` and token matrices are read in blocks of at most BLOCK_VALUES values instead and
get no spectrum.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np

from llmscan.names import RESIDUAL_WRITERS, TOKEN_MATRICES, canonical_kind, kind_of, layer_of
from llmscan.safetensors_io import FLOAT_DTYPES, Checkpoint

BLOCK_VALUES = 1 << 22  # 16 MiB of float32 per block
SPECTRAL_MAX_SIDE = 8192
GRID_SAMPLE = 1 << 16
TOKEN_NAMES = TOKEN_MATRICES | {"wte", "embed_in", "embed_out", "word_embeddings", "shared"}


def is_token_matrix(name: str, shape: tuple[int, ...]) -> bool:
    return len(shape) == 2 and layer_of(name) is None and canonical_kind(kind_of(name)) in TOKEN_NAMES


class _Moments:
    """Streaming count, non-finite count, zeros, extremes, power sums and storage-precision counts."""

    def __init__(self, dtype: str):
        self.dtype = dtype
        self.n = self.nan = self.inf = self.zeros = self.off_bf16 = self.off_f16 = 0
        self.s1 = self.s2 = self.s4 = self.absmax = 0.0
        self.grid_distinct: int | None = None

    def add(self, x: np.ndarray) -> None:  # x: flat float32, may be modified
        self.n += x.size
        if self.dtype == "F32":  # how many values need more precision than a 16-bit float holds
            self.off_bf16 += int(np.count_nonzero(x.view(np.uint32) & 0xFFFF))
            with np.errstate(over="ignore", invalid="ignore"):
                self.off_f16 += int(np.count_nonzero(x.astype(np.float16).astype(np.float32) != x))
        if self.grid_distinct is None:
            self.grid_distinct = int(np.unique(x[:GRID_SAMPLE]).size)
        finite = np.isfinite(x)
        if not finite.all():
            nan = int(np.isnan(x).sum())
            self.nan += nan
            self.inf += x.size - int(finite.sum()) - nan
            x = x[finite]
        self.zeros += x.size - int(np.count_nonzero(x))
        if x.size:
            d = x.astype(np.float64)
            self.absmax = max(self.absmax, float(np.abs(d).max()))
            self.s1 += float(d.sum())
            d *= d
            self.s2 += float(d.sum())
            d *= d
            self.s4 += float(d.sum())

    def result(self) -> dict:
        m = self.n - self.nan - self.inf
        mean = self.s1 / m if m else 0.0
        ms = self.s2 / m if m else 0.0
        out = {
            "numel": self.n, "nan": self.nan, "inf": self.inf, "zero_fraction": self.zeros / m if m else 0.0,
            "mean": mean, "rms": math.sqrt(ms), "absmax": self.absmax,
            # fourth moment over squared second moment, about zero: 3 for a normal distribution
            "kurtosis": self.s4 / m / ms**2 if ms > 0 else None,
            "grid_distinct": self.grid_distinct, "grid_sample": min(self.n, GRID_SAMPLE),
        }
        if self.dtype == "F32":
            out["beyond_bf16"], out["beyond_f16"] = self.off_bf16, self.off_f16
        return out


def _spectrum(w: np.ndarray, want_vectors: bool) -> dict:
    """Singular values of a matrix from the Gram matrix of its smaller side."""
    rows, cols = w.shape
    small = w if rows <= cols else w.T  # (n, m) with n <= m
    gram = (small.astype(np.float64) @ small.T.astype(np.float64)) if small.shape[0] <= 2048 else \
        (small @ small.T).astype(np.float64)
    values, vectors = np.linalg.eigh(gram)
    s = np.sqrt(np.clip(values[::-1], 0.0, None))  # descending
    total = float(np.sum(s * s))
    out = {
        "sv_max": float(s[0]), "sv_2": float(s[1]) if s.size > 1 else None,
        "sv_median": float(np.median(s)), "sv_min": float(s[-1]), "sv_min_2": float(s[-2]) if s.size > 1 else None,
        "stable_rank": total / float(s[0] ** 2) if s[0] > 0 else None,
        "side": int(small.shape[0]),
    }
    if want_vectors and rows <= cols:  # left singular vectors live in the output (residual) space
        out["_u_min"] = vectors[:, 0].astype(np.float32)
        out["_u_max"] = vectors[:, -1].astype(np.float32)
    return out


def _rows(ck: Checkpoint, name: str, moments: _Moments) -> dict:
    """Row-wise measurements of a token matrix, read in row blocks."""
    t = ck.tensors[name]
    rows, width = t.shape
    norms = np.empty(rows, np.float64)
    off_grid = np.zeros(rows, np.int64) if t.dtype == "F32" else None
    bad = np.zeros(rows, bool)
    digests: dict[bytes, list[int]] = {}
    step = max(1, BLOCK_VALUES // max(width, 1))
    for start in range(0, rows, step):
        block = ck.matrix_rows(name, start, min(start + step, rows), None, np.float32)
        if off_grid is not None:
            off_grid[start:start + len(block)] = np.count_nonzero(block.view(np.uint32) & 0xFFFF, axis=1)
        bad[start:start + len(block)] = ~np.isfinite(block).all(axis=1)
        with np.errstate(over="ignore", invalid="ignore"):
            norms[start:start + len(block)] = np.sqrt(np.einsum("ij,ij->i", block, block, dtype=np.float64))
        for i, row in enumerate(block):
            digests.setdefault(hashlib.blake2b(row.tobytes(), digest_size=12).digest(), []).append(start + i)
        moments.add(block.reshape(-1))
    groups = sorted((g for g in digests.values() if len(g) > 1), key=lambda g: (-len(g), g[0]))
    return {"_row_norms": norms, "_row_off_grid": off_grid, "_row_bad": bad, "_duplicate_groups": groups}


def measure(ck: Checkpoint, name: str, *, spectral: bool = True, max_bytes: int = 4 << 30) -> dict | None:
    """Measurements of one float tensor, or None for a dtype that is not decoded (integers, quantized GGUF)."""
    t = ck.tensors[name]
    if t.dtype not in FLOAT_DTYPES or t.numel == 0:
        return None
    moments = _Moments(t.dtype)
    kind = canonical_kind(kind_of(name))
    out = {"name": name, "dtype": t.dtype, "shape": list(t.shape), "layer": layer_of(name), "kind": kind}
    if is_token_matrix(name, t.shape):
        out.update(_rows(ck, name, moments))
    elif t.numel * 4 > max_bytes:
        for chunk in ck.iter_values(name, BLOCK_VALUES):
            moments.add(chunk.astype(np.float32))
        out["streamed"] = True
    else:
        w = ck.to_float32(name)
        if spectral and w.ndim == 2 and 2 <= min(w.shape) <= SPECTRAL_MAX_SIDE and np.isfinite(w).all():
            out.update(_spectrum(w, kind in RESIDUAL_WRITERS and out["layer"] is not None))
        moments.add(w.reshape(-1))
    out.update(moments.result())
    return out
