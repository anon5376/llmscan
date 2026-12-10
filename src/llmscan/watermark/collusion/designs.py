"""Research designs for per-user weight fingerprints, and the owner's (non-blind) reader.

A design spreads an m-position binary codeword over the 2-D weight tensors. A keyed generator
gives each selected weight a code position and a carrier value; the user's copy is

    W_user = W + delta * std(tensor) * carrier * (2 * bit[position] - 1)

  dense     every weight carries, carrier = +-1          (additive spread spectrum, Cox et al. 1997)
  gaussian  every weight carries, carrier ~ N(0, 1)
  sparse    one weight in `1/density` carries, carrier = +-1, so the same energy sits on fewer weights

These are the published spread-spectrum construction applied to weights, kept here as the
reference adversary for the detection side; none is claimed as new. The reader subtracts the
owner's original and correlates with the carrier, giving one soft symbol in about [0, 1] per
position. The key never leaves the owner, so colluders see only where their copies differ.

Peak memory: about 4 arrays the size of the largest marked tensor (values, positions, carrier).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from llmscan import ops
from llmscan.checkpoint import open_checkpoint
from llmscan.patch import apply_edit
from llmscan.safetensors_io import FLOAT_DTYPES, CheckpointError
from llmscan.watermark.collusion import codes

DESIGNS = ("dense", "gaussian", "sparse")


def carries(name: str, info) -> bool:
    """Marked tensors: 2-D float weights (embeddings and linear maps), not norms or biases."""
    return info.dtype in FLOAT_DTYPES and len(info.shape) == 2 and min(info.shape) >= 16


def layout(key: str, name: str, numel: int, m: int, design: str, density: float):
    """(code position, carrier) for each weight of tensor `name`; carrier 0 = not marked."""
    seed = int.from_bytes(hashlib.sha256(f"carrier:{key}:{name}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    pos = rng.integers(0, m, numel, dtype=np.int32)
    if design == "gaussian":
        car = rng.standard_normal(numel, dtype=np.float32)
    else:
        car = (rng.integers(0, 2, numel, dtype=np.int8) * 2 - 1).astype(np.float32)
        if design == "sparse":
            car[rng.random(numel, dtype=np.float32) >= density] = 0
    return pos, car


def scale(values: np.ndarray) -> float:
    return float(np.std(values.astype(np.float64)))


def embed(source: Path, out: Path, key: str, bits: np.ndarray, design: str, delta: float, density: float,
          job: ops.Job, recipe: dict, dry_run: bool = False) -> dict:
    m = len(bits)
    sym = (2.0 * bits.astype(np.float32) - 1.0)

    def edit(name, info, ckpt):
        if not carries(name, info):
            return None
        w = ckpt.to_float32(name)
        pos, car = layout(key, name, w.size, m, design, density)
        return w + (delta * scale(w)) * (car * sym[pos]).reshape(w.shape)

    return apply_edit(source, out, edit, recipe, dry_run=dry_run, job=job)


def read(original: Path, suspect: Path, key: str, m: int, design: str, delta: float, density: float,
         job: ops.Job) -> dict:
    """Soft symbol per code position from `suspect`, given the owner's original and key.

    y_i = 1/2 + 1/2 * sum(carrier * (W_s - W)) / (delta * std * sum(carrier^2)) over the weights
    of position i: 1 for an untouched bit-1 copy, 0 for bit 0, 1/2 where the mark is gone.
    """
    num = np.zeros(m)
    den = np.zeros(m)
    per_tensor = {}
    try:
        a, b = open_checkpoint(original), open_checkpoint(suspect)
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None
    with a, b:
        names = [n for n, t in a.tensors.items() if carries(n, t)]
        missing = [n for n in names if n not in b.tensors or b.tensors[n].shape != a.tensors[n].shape]
        if missing:
            raise ops.OperationError(f"suspect lacks {len(missing)} marked tensors of the original, e.g. {missing[0]}")
        for i, name in enumerate(names):
            job.report(i / len(names), name)
            w = a.to_float32(name)
            d = (b.to_float32(name) - w).ravel()
            pos, car = layout(key, name, w.size, m, design, density)
            s = max(delta * scale(w), 1e-30)
            tn = np.bincount(pos, weights=car * d, minlength=m) / s
            td = np.bincount(pos, weights=car * car, minlength=m)
            num += tn
            den += td
            per_tensor[name] = float(np.abs(tn).sum() / max(td.sum(), 1e-30))
    y = 0.5 + 0.5 * num / np.maximum(den, 1e-30)
    return {"y": y, "weights_per_position": float(den.mean()), "per_tensor": per_tensor}


def trace(y: np.ndarray, key: str, users: int, kind: str, false_positive: float) -> dict:
    """Score every registered user against the read symbols and accuse those above the threshold."""
    m = len(y)
    p, x = codes.keyed(key, m, users, kind)
    yc = np.clip(y, 0.0, 1.0)
    s = codes.scores(x, p, yc)
    z = codes.threshold(yc, false_positive / users)
    order = np.argsort(-s)
    strength = float(np.mean(np.abs(2 * yc - 1)))
    return {"scores": s, "threshold": z, "accused": [int(u) for u in order if s[u] > z and z > 0],
            "top": [(int(u), float(s[u])) for u in order[:10]], "mark_strength": strength}
