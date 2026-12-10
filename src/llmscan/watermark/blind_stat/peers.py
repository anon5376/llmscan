"""Cross-layer self-consistency: each tensor is judged against tensors of the same role.

Tensors whose names differ only in their numbers and which share shape and dtype are peers (the
24 `layers.N.mlp.up_proj.weight` matrices of one model). A feature of tensor i is compared with
the median of its nearest neighbours in layer order, so a smooth trend across depth is not an
anomaly, and the spread of those residuals over the group is the noise floor. Nothing outside the
checkpoint is used. Tensors without enough peers (embeddings, heads) get no score.

The profile test is a two-sample test in 128 dimensions: the tensor's distribution of codes over
their low 7 bits against the neighbours' median distribution (chi-square distance).
"""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

MIN_PEERS = 6
NEIGHBOURS = 3  # on each side, in layer order
Z_CAP = 1e6


def role(name: str) -> str:
    return re.sub(r"\d+", "#", name)


def _order(name: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", name))


def groups(rows: list[dict]) -> list[list[dict]]:
    """Peer groups of at least MIN_PEERS rows, each in layer order."""
    by = defaultdict(list)
    for r in rows:
        by[(role(r["name"]), tuple(r["shape"]), r["dtype"])].append(r)
    return [sorted(g, key=lambda r: _order(r["name"])) for g in by.values() if len(g) >= MIN_PEERS]


def _neighbour_index(n: int) -> list[np.ndarray]:
    out = []
    for i in range(n):
        lo, hi = max(0, i - NEIGHBOURS), min(n, i + NEIGHBOURS + 1)
        while hi - lo < min(n, 2 * NEIGHBOURS + 1):  # at the ends, take the same number from one side
            lo, hi = (lo, hi + 1) if lo == 0 else (lo - 1, hi)
        out.append(np.array([j for j in range(lo, hi) if j != i]))
    return out


def residual_z(x: np.ndarray, neigh: list[np.ndarray]) -> np.ndarray:
    """Robust z of each value against its neighbours' median; NaN where undefined."""
    r = np.full(len(x), np.nan)
    for i, idx in enumerate(neigh):
        v = x[idx]
        v = v[np.isfinite(v)]
        if np.isfinite(x[i]) and len(v) >= 3:
            r[i] = x[i] - np.median(v)
    ok = np.isfinite(r)
    if ok.sum() < MIN_PEERS:
        return np.full(len(x), np.nan)
    scale = 1.4826 * np.median(np.abs(r[ok] - np.median(r[ok])))
    # Floor: a group that is constant to the last digit must not turn rounding noise into z = inf.
    scale = max(scale, 1e-6 * max(1.0, float(np.median(np.abs(x[ok])))), 1e-12)
    return np.clip(r / scale, -Z_CAP, Z_CAP)


def profile_distance(group: list[dict], neigh: list[np.ndarray]) -> np.ndarray:
    """log chi-square distance of each tensor's low-bit profile from its neighbours' median."""
    out = np.full(len(group), np.nan)
    prof = [np.asarray(r["bits"].low_profile) for r in group]
    if any(len(p) != 128 for p in prof):
        return out
    p = np.stack(prof)
    for i, idx in enumerate(neigh):
        ref = np.median(p[idx], axis=0)
        ref = np.maximum(ref / ref.sum(), 1e-9)
        out[i] = np.log(max(float((((p[i] - ref) ** 2) / ref).sum()), 1e-300))
    return out


def peer_scores(rows: list[dict]) -> dict[str, dict[str, float]]:
    """{tensor name: {feature: robust z}} for every tensor that has peers."""
    out: dict[str, dict[str, float]] = {}
    for g in groups(rows):
        neigh = _neighbour_index(len(g))
        cols = {k: np.array([r["f"].get(k, np.nan) for r in g], float) for k in g[0]["f"]}
        cols["profile"] = profile_distance(g, neigh)
        for k, x in cols.items():
            z = residual_z(x, neigh)
            for r, v in zip(g, z):
                if np.isfinite(v):
                    out.setdefault(r["name"], {})[k] = float(v)
    return out
