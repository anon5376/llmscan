"""Transformations used to measure robustness. Each writes a new checkpoint through `apply_edit`.

These are measurement tools for the baselines, not the toolkit's compression or merging
operations (those belong to `llmscan.merge`). All process one tensor at a time; peak memory is
one tensor in float32 plus its replacement (two tensors for `merge`).
"""

from __future__ import annotations

import numpy as np

from llmscan import ops, patch
from llmscan.safetensors_io import FLOAT_DTYPES
from llmscan.watermark.schemes import _common as c

KINDS = ("quantize", "prune", "noise", "merge", "permute")


def _matrices(ck, everything: bool) -> set[str]:
    if everything:
        return {n for n, t in ck.tensors.items() if len(t.shape) == 2 and t.dtype in FLOAT_DTYPES}
    return set(c.linear_weights(ck))


def attack(source, out, kind: str, amount: float, other: str | None = None, seed: int = 0,
           include_embeddings: bool = False, dry_run: bool = False, job: ops.Job | None = None) -> dict:
    """`quantize`: amount = bits, symmetric round-to-nearest per row. `prune`: amount = fraction of
    each matrix zeroed by magnitude. `noise`: amount = Gaussian sigma as a fraction of each
    matrix's standard deviation. `merge`: (1 - amount) * source + amount * other, every float
    tensor. `permute`: a random function-preserving permutation of feed-forward neurons in every
    block (amount is ignored)."""
    if kind not in KINDS:
        raise ops.OperationError(f"kind must be one of {', '.join(KINDS)}")
    with c.open_model(source) as ck:
        targets = _matrices(ck, include_embeddings)
        blocks = c.ffn_blocks(ck.tensors)
    plan = {}
    if kind == "permute":
        for prefix, b in blocks.items():
            for axis, names in ((0, b["rows"]), (1, b["cols"])):
                for n in names:
                    plan[n] = (axis, prefix)
    rng = np.random.default_rng(seed)
    perms: dict[str, np.ndarray] = {}
    oth = c.open_model(other) if kind == "merge" else None
    if kind == "merge" and oth is None:
        raise ops.OperationError("merge needs other=<checkpoint>")

    def edit(name, info, ck):
        if kind == "merge":
            if info.dtype not in FLOAT_DTYPES or name not in oth.tensors or oth.tensors[name].shape != info.shape:
                return None
            w = np.array(ck.to_float32(name), dtype=np.float32)
            w *= np.float32(1.0 - amount)
            w += np.float32(amount) * oth.to_float32(name)
            return w
        if kind == "permute":
            if name not in plan:
                return None
            axis, prefix = plan[name]
            if prefix not in perms:
                perms[prefix] = np.random.default_rng([seed, len(perms)]).permutation(info.shape[axis])
            return np.take(ck.to_float32(name), perms[prefix], axis=axis)
        if name not in targets:
            return None
        w = ck.to_float32(name)
        if kind == "quantize":
            q, scale = c.rtn_rows(w, int(amount))
            return (q * scale).astype(np.float32)
        if kind == "prune":
            k = int(w.size * amount)
            if k == 0:
                return None
            cut = np.partition(np.abs(w).ravel(), k - 1)[k - 1]
            w[np.abs(w) <= cut] = 0.0
            return w
        return w + rng.standard_normal(w.shape, dtype=np.float32) * np.float32(amount * w.std())

    recipe = {"op": "watermark.scheme_attack", "kind": kind, "amount": amount, "seed": seed,
              "other": str(other) if other else None, "include_embeddings": include_embeddings}
    try:
        res = patch.apply_edit(source, out, edit, recipe, dry_run, job)
    finally:
        if oth is not None:
            oth.close()
    return {**res, "changed": len(res["changed"]), "kind": kind, "amount": amount}
