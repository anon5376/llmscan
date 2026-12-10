"""Singular-value statistics of one weight matrix (numpy only).

A matrix of independent entries with standard deviation s has singular values inside
[s |sqrt(m) - sqrt(n)|, s (sqrt(m) + sqrt(n))] (Marchenko-Pastur). Trained matrices are not
independent noise, so the edge is used only as a unit: every statistic here is meant to be compared
with the same statistic of peer matrices in the same checkpoint (`peers.py`), not with the law.

Peak memory: the matrix as float32 plus an n x n float64 Gram matrix for the smaller side n.
Matrices whose smaller side exceeds MAX_SIDE are skipped.
"""

from __future__ import annotations

import numpy as np

from llmscan.safetensors_io import Checkpoint

MAX_SIDE = 4096
ROW_BLOCK = 8192
TOP = 8


def singular_values(ckpt: Checkpoint, name: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Descending singular values and the top TOP singular vectors on the smaller side."""
    t = ckpt.tensors[name]
    if len(t.shape) != 2 or min(t.shape) < 16 or min(t.shape) > MAX_SIDE:
        return None
    w = ckpt.to_float32(name)
    if not np.isfinite(w).all():
        return None
    m, n = w.shape
    if n <= m:
        g = np.zeros((n, n))
        for i in range(0, m, ROW_BLOCK):
            b = w[i:i + ROW_BLOCK].astype(np.float64)
            g += b.T @ b
    else:
        b = w.astype(np.float64)
        g = b @ b.T
    vals, vecs = np.linalg.eigh(g)
    return np.sqrt(np.maximum(vals[::-1], 0.0)), vecs[:, ::-1][:, :TOP].T


def spectral_features(ckpt: Checkpoint, name: str) -> dict | None:
    got = singular_values(ckpt, name)
    if got is None:
        return None
    s, vecs = got
    m, n = ckpt.tensors[name].shape
    fro2 = float(np.dot(s, s))
    if fro2 <= 0:
        return None
    sd = np.sqrt(fro2 / (m * n))
    edge = sd * (np.sqrt(m) + np.sqrt(n))
    p = s * s / fro2
    k = len(s)
    ratios = s[:TOP] / np.maximum(s[1:TOP + 1], 1e-300)
    kurt = ((vecs ** 4).sum(1) * vecs.shape[1] - 3.0)  # excess kurtosis of unit vectors' entries
    return {
        "top_edge": float(s[0] / edge),  # largest singular value in Marchenko-Pastur edge units
        "gap1": float(ratios[0]),
        "gap_max": float(ratios[1:].max()),  # largest s_i / s_i+1 for i = 2..TOP
        "outliers": int(np.count_nonzero(s > edge)),
        "stable_rank": float(fro2 / s[0] ** 2),
        "entropy_rank": float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()) / k),
        "floor": float(s[-1] / (sd * np.sqrt(max(m, n)))),
        "median_edge": float(s[k // 2] / edge),
        "vec_kurt_min": float(kurt.min()),  # a planted random direction is Gaussian-like: kurtosis near 0
        "vec_kurt_med": float(np.median(kurt)),
    }
