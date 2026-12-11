"""Steering-vector files and the numpy fits that produce them.

A vector file is an `.npz` with `vectors` (float32 [layers, d_model]; row l is a direction in
the output of block l) and `meta` (a JSON string). It holds no code and loads without pickle.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from llmscan import atomic, ops

METHODS = ("mean_diff", "pca", "lda", "probe")

METHOD_NOTES = {
    "mean_diff": "Difference of class means (mean positive activation minus mean negative).",
    "pca": "First principal component of the paired differences (positive_i - negative_i) when the sets are paired, "
           "otherwise of the pooled, centred activations; signed to point from negative to positive.",
    "lda": "Difference of means multiplied by the inverse of the shrunk within-class covariance (Fisher's linear "
           "discriminant): discounts high-variance directions that both classes share.",
    "probe": "Weight vector of an L2-regularised logistic-regression probe separating the two classes. Separates "
             "well by construction; a direction that classifies need not be one the model uses.",
}


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _logistic(x: np.ndarray, y: np.ndarray, l2: float) -> np.ndarray:
    """Logistic regression in the span of the centred data (n << d), by Newton's method."""
    xc = x - x.mean(0)
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    keep = s > s[0] * 1e-9 if len(s) and s[0] > 0 else np.zeros(len(s), bool)
    z = u[:, keep] * s[keep]
    scale = z.std() or 1.0
    z = z / scale
    beta, b = np.zeros(z.shape[1]), 0.0
    for _ in range(50):
        p = 1 / (1 + np.exp(-(z @ beta + b)))
        w = np.maximum(p * (1 - p), 1e-9)
        g = np.concatenate([z.T @ (p - y) + l2 * beta, [np.sum(p - y)]])
        za = np.hstack([z, np.ones((len(z), 1))])
        h = (za * w[:, None]).T @ za + np.diag([l2] * z.shape[1] + [1e-9])
        step = np.linalg.solve(h, g)
        beta, b = beta - step[:-1], b - step[-1]
        if np.abs(step).max() < 1e-8:
            break
    return vt[keep].T @ beta / scale


def fit(pos: np.ndarray, neg: np.ndarray, method: str, paired: bool = False) -> np.ndarray:
    """One direction in activation space, [d], from activations pos [n1, d] and neg [n0, d].

    Every method's result is rescaled to length |delta . unit|, the distance between the class
    means along the direction, so `scale=1` means the same thing for all of them: move by one
    class separation. For mean_diff this is the difference of means itself.
    """
    pos, neg = pos.astype(np.float64), neg.astype(np.float64)
    delta = pos.mean(0) - neg.mean(0)
    if method == "mean_diff":
        w = delta
    elif method == "pca":
        x = pos - neg if paired else np.concatenate([pos, neg])
        w = np.linalg.svd(x - x.mean(0), full_matrices=False)[2][0]
    elif method == "lda":
        xc = np.concatenate([pos - pos.mean(0), neg - neg.mean(0)])
        n, d = xc.shape
        lam = 0.1 * max((xc ** 2).sum() / n / d, 1e-12)  # ridge at 10% of the mean within-class variance
        # (lam I + Xc'Xc/n)^-1 delta by the Woodbury identity, in the n x n sample space
        w = (delta - xc.T @ np.linalg.solve(n * lam * np.eye(n) + xc @ xc.T, xc @ delta)) / lam
    elif method == "probe":
        x = np.concatenate([pos, neg])
        w = _logistic(x, np.concatenate([np.ones(len(pos)), np.zeros(len(neg))]), l2=1.0)
    else:
        raise ops.OperationError(f"unknown method {method}")
    u = _unit(w)
    return (u * (u @ delta)).astype(np.float32)  # also fixes the sign: points from negative to positive


def save(path: Path, vectors: np.ndarray, meta: dict) -> None:
    if path.exists() or path.is_symlink():
        raise ops.OperationError(f"{path} already exists; choose a new name")
    if path.suffix != ".npz":
        raise ops.OperationError("a steering vector file ends in .npz")
    path.parent.mkdir(parents=True, exist_ok=True)

    def writer(tmp: Path) -> None:
        with tmp.open("wb") as f:
            np.savez(f, vectors=np.asarray(vectors, np.float32), meta=np.array(json.dumps(meta)))
    atomic.write(path, writer)


def load(path: str | Path) -> tuple[np.ndarray, dict]:
    try:
        with np.load(path, allow_pickle=False) as z:
            vectors, meta = np.asarray(z["vectors"], np.float32), json.loads(str(z["meta"]))
    except (OSError, KeyError, ValueError) as e:
        raise ops.OperationError(f"{path} is not a steering vector file ({e})") from None
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ops.OperationError(f"{path}: vectors must be a finite [layers, d_model] array")
    return vectors, meta


def at_layer(path: str | Path, layer: int | None) -> tuple[np.ndarray, int, dict]:
    vectors, meta = load(path)
    if layer is None:
        layer = meta.get("suggested_layer")
        if layer is None:
            raise ops.OperationError("layer is required: this vector file suggests none")
    if not 0 <= layer < len(vectors):
        raise ops.OperationError(f"layer {layer} is outside 0..{len(vectors) - 1}")
    if not np.linalg.norm(vectors[layer]) > 0:
        raise ops.OperationError(f"the vector at layer {layer} is zero")
    return vectors[layer], layer, meta


def resolve(specs: object) -> list[dict]:
    """Replace `vector_file` (and optional `vector_layer`) in intervention specs by the vector itself."""
    if not isinstance(specs, list) or not all(isinstance(s, dict) for s in specs):
        raise ops.OperationError("interventions: expected a list of objects")
    out = []
    for spec in specs:
        if "vector_file" in spec:
            spec = dict(spec)
            layer = spec.pop("vector_layer", spec.get("layer"))
            spec["vector"] = at_layer(spec.pop("vector_file"), layer)[0].tolist()
        out.append(spec)
    return out
