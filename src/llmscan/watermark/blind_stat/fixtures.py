"""Controlled watermark fixtures: embed a keyed mark in a copy of a real checkpoint, and verify it.

This is the "owner" side used to develop and score the blind methods. Every embedder writes through
`llmscan.patch.apply_edit` and returns a secret (family, key, parameters, targets). `verify` takes a
checkpoint and that secret and answers as the owner would: a z-score or bit error rate against the
keyed message. The blind detectors never see the secret; removal is judged by `verify`, not by them.

Families (published techniques keep their names):
- lsb_replace / lsb_match: least-significant-bit steganography on the stored float codes.
- qim / dqim: quantisation index modulation (Chen & Wornell 2001), plain and with keyed dither.
- order: the message is the order of the hidden neurons of each MLP block (a keyed permutation
  of the norm-sorted order). No stored value changes and the network function is identical.
- lsb_repeat: a 256-bit identifier written over and over into consecutive least-significant bits.
- spread / spread_gauss: additive spread spectrum (Cox et al. 1997), a keyed +-1 or Gaussian
  carrier at a fraction of the tensor's standard deviation.
- projection: Uchida et al. 2017 style, sign(X w) = bits for a keyed Gaussian X, here applied
  post hoc as the minimum-norm change instead of a training regulariser.
- lowrank: a keyed rank-one term alpha * s_1 * u v^T added to a matrix.

Peak memory: one tensor as float64 plus its carrier (about 20 bytes per element of the largest
marked tensor).
"""

from __future__ import annotations

import hashlib
import re

import numpy as np

from llmscan import ops
from llmscan.checkpoint import open_checkpoint
from llmscan.patch import apply_edit

FAMILIES = ("lsb_replace", "lsb_match", "lsb_repeat", "qim", "dqim", "spread", "spread_gauss", "projection", "lowrank", "order")
REPEAT_BITS = 256
CODE = {"BF16": ("<u2", None), "F16": ("<u2", "<f2"), "F32": ("<u4", "<f4")}
PROJECTION_BITS = 256
PROJECTION_DIM = 8192


def rng_for(key: str, name: str, salt: str = "") -> np.random.Generator:
    seed = hashlib.sha256(f"{key}\0{name}\0{salt}".encode()).digest()
    return np.random.default_rng(np.frombuffer(seed, "<u8"))


def read_codes(ckpt, name: str) -> np.ndarray:
    """Stored bit patterns of a BF16/F16/F32 tensor as unsigned integers (flat copy)."""
    t = ckpt.tensors[name]
    return np.frombuffer(b"".join(ckpt.iter_bytes(name)), CODE[t.dtype][0]).copy()


def codes_to_values(codes: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "BF16":
        return (codes.astype("<u4") << 16).view("<f4")
    return codes.view(CODE[dtype][1])


def default_targets(ckpt, min_numel: int = 100_000) -> list[str]:
    """Every floating matrix of at least `min_numel` elements."""
    return [n for n, t in ckpt.tensors.items() if t.dtype in CODE and len(t.shape) == 2 and t.numel >= min_numel]


def select_targets(ckpt, pattern: str | None, count: int, key: str) -> list[str]:
    names = default_targets(ckpt)
    if pattern:
        names = [n for n in names if re.search(pattern, n)]
    if count and count < len(names):
        pick = rng_for(key, "targets").choice(len(names), count, replace=False)
        names = [names[i] for i in sorted(pick)]
    return names


def _positions(key: str, name: str, n: int, rate: float) -> np.ndarray:
    if rate >= 1:
        return np.arange(n)
    return np.flatnonzero(rng_for(key, name, "pos").random(n) < rate)


def _bits(key: str, name: str, n: int) -> np.ndarray:
    return rng_for(key, name, "msg").integers(0, 2, n, dtype=np.uint8)


def _normal_codes(codes: np.ndarray, dtype: str) -> np.ndarray:
    """Mask of codes whose neighbours one step up and down are finite numbers of the same sign."""
    ebits, mbits = {"BF16": (8, 7), "F16": (5, 10), "F32": (8, 23)}[dtype]
    exp = (codes >> mbits) & ((1 << ebits) - 1)
    return (exp > 0) & (exp < (1 << ebits) - 1)


def _carrier(key: str, name: str, n: int, gauss: bool = False) -> np.ndarray:
    g = rng_for(key, name, "carrier")
    return g.standard_normal(n) if gauss else g.integers(0, 2, n, dtype=np.int8) * 2 - 1


def _bits_for(family: str, key: str, name: str, n: int) -> np.ndarray:
    if family == "lsb_repeat":
        return np.resize(rng_for(key, "", "id").integers(0, 2, REPEAT_BITS, dtype=np.uint8), n)
    return _bits(key, name, n)


def _uv(key: str, name: str, shape) -> tuple[np.ndarray, np.ndarray]:
    g = rng_for(key, name, "uv")
    u, v = g.standard_normal(shape[0]), g.standard_normal(shape[1])
    return u / np.linalg.norm(u), v / np.linalg.norm(v)


def _projection(key: str, name: str, n: int):
    g = rng_for(key, name, "proj")
    idx = g.choice(n, min(n, PROJECTION_DIM), replace=False)
    x = g.standard_normal((PROJECTION_BITS, len(idx)))
    bits = g.integers(0, 2, PROJECTION_BITS) * 2 - 1
    return idx, x, bits


def _top_singular(w: np.ndarray) -> float:
    g = w @ w.T if w.shape[0] <= w.shape[1] else w.T @ w
    return float(np.sqrt(np.linalg.eigvalsh(g)[-1]))


def _order_blocks(ckpt) -> dict[str, dict]:
    """{block prefix: {"members": {tensor: axis}, "anchor": tensor, "width": n}} for MLP blocks."""
    from llmscan.watermark.blind_stat.sanitize import mlp_blocks

    out: dict[str, dict] = {}
    for name, (prefix, axis, width) in sorted(mlp_blocks(dict(ckpt.tensors)).items()):
        b = out.setdefault(prefix, {"members": {}, "width": width})
        b["members"][name] = axis
        if "anchor" not in b and len(ckpt.tensors[name].shape) == 2:
            b["anchor"] = name
    return {p: b for p, b in out.items() if "anchor" in b}


def _neuron_ranks(ckpt, block: dict) -> np.ndarray:
    """Rank of each neuron's weight norm in the anchor matrix, in stored order."""
    w = np.moveaxis(ckpt.to_float64(block["anchor"]), block["members"][block["anchor"]], 0)
    return np.argsort(np.argsort(np.linalg.norm(w, axis=1), kind="stable"), kind="stable")


def _order_edit(key: str):
    cache: dict[str, np.ndarray] = {}

    def edit(name, info, ckpt):
        blocks = cache.get("blocks")
        if blocks is None:
            blocks = cache["blocks"] = {n: (p, b) for p, b in _order_blocks(ckpt).items() for n in b["members"]}
        if name not in blocks or info.dtype not in CODE:
            return None
        prefix, b = blocks[name]
        if prefix not in cache:
            by_rank = np.argsort(_neuron_ranks(ckpt, b), kind="stable")
            cache[prefix] = by_rank[rng_for(key, prefix, "order").permutation(b["width"])]
        return np.take(ckpt.to_float32(name), cache[prefix], axis=b["members"][name])

    return edit


def _verify_order(model: str, key: str, job: ops.Job) -> dict:
    per = {}
    with open_checkpoint(model) as ckpt:
        blocks = _order_blocks(ckpt)
        for i, (prefix, b) in enumerate(blocks.items()):
            job.report(i / len(blocks), prefix)
            want = rng_for(key, prefix, "order").permutation(b["width"])
            rho = float(np.corrcoef(_neuron_ranks(ckpt, b), want)[0, 1])
            per[prefix] = rho * np.sqrt(b["width"] - 1)
    z = sum(per.values()) / np.sqrt(max(1, len(per)))
    return {"family": "order", "tensors": len(per), "z": round(float(z), 2), "detected": bool(z >= 6),
            "per_tensor": {n: round(float(v), 4) for n, v in per.items()}}


def make_edit(secret: dict):
    if secret["family"] == "order":
        return _order_edit(secret["key"])
    family, key = secret["family"], secret["key"]
    rate, strength = secret["rate"], secret["strength"]
    targets = set(secret["targets"])

    def edit(name, info, ckpt):
        if name not in targets:
            return None
        dtype = info.dtype
        if family in ("lsb_replace", "lsb_match", "lsb_repeat"):
            codes = read_codes(ckpt, name)
            pos = _positions(key, name, len(codes), rate)
            pos = pos[_normal_codes(codes[pos], dtype)]
            msg = _bits_for(family, key, name, len(codes))[pos].astype(codes.dtype)
            if family != "lsb_match":
                codes[pos] = (codes[pos] & ~np.array(1, codes.dtype)) | msg
            else:
                wrong = (codes[pos] & 1) != msg
                step = rng_for(key, name, "sign").integers(0, 2, len(pos)) * 2 - 1
                moved = (codes[pos].astype(np.int64) + np.where(wrong, step, 0)).astype(codes.dtype)
                ok = _normal_codes(moved, dtype)  # a step that leaves the normal range goes the other way
                moved[~ok] = (codes[pos][~ok].astype(np.int64) - step[~ok]).astype(codes.dtype)
                codes[pos] = moved
            return codes_to_values(codes, dtype).reshape(info.shape)
        w = ckpt.to_float64(name)
        flat = w.reshape(-1)
        sd = float(flat.std())
        if family in ("qim", "dqim"):
            step = secret.setdefault("steps", {}).setdefault(name, strength * sd)
            pos = _positions(key, name, flat.size, rate)
            shift = _bits(key, name, flat.size)[pos] * (step / 2)
            if family == "dqim":
                shift = shift + rng_for(key, name, "dither").random(flat.size)[pos] * step
            flat[pos] = np.round((flat[pos] - shift) / step) * step + shift
        elif family in ("spread", "spread_gauss"):
            flat += strength * sd * _carrier(key, name, flat.size, family == "spread_gauss")
        elif family == "projection":
            idx, x, bits = _projection(key, name, flat.size)
            margin = strength * sd * np.sqrt(len(idx))  # strength 1 = one typical projection length
            have = x @ flat[idx]
            want = np.where(have * bits >= margin, have, bits * margin)
            flat[idx] += np.linalg.lstsq(x, want - have, rcond=None)[0]
        elif family == "lowrank":
            u, v = _uv(key, name, w.shape)
            w += strength * _top_singular(w) * np.outer(u, v)
        return w.astype(np.float32) if dtype != "F64" else w

    return edit


def embed(model: str, out: str | None, family: str, key: str, strength: float = 0.0, rate: float = 1.0,
          pattern: str | None = None, count: int = 0, dry_run: bool = False, job: ops.Job | None = None) -> dict:
    """Write a marked copy of `model` to `out` and return {"secret": ..., "patch": ...}."""
    if family not in FAMILIES:
        raise ops.OperationError(f"unknown family {family!r}; choose one of {', '.join(FAMILIES)}")
    with open_checkpoint(model) as ckpt:
        targets = sorted(_order_blocks(ckpt)) if family == "order" else select_targets(ckpt, pattern, count, key)
    if not targets:
        raise ops.OperationError("no target tensors match")
    secret = {"family": family, "key": key, "strength": strength, "rate": rate, "targets": targets}
    patch = apply_edit(model, out, make_edit(secret), {"operation": "watermark.fixture_embed", "family": family,
                       "strength": strength, "rate": rate, "targets": len(targets)}, dry_run=dry_run, job=job)
    return {"secret": secret, "patch": patch}


def realign(model: str, reference: str) -> dict[str, tuple[int, np.ndarray]]:
    """Owner-side undo of neuron reordering: match each MLP neuron of `model` to the most similar
    neuron of the owner's `reference` weights. Returns {tensor: (axis, order)} such that
    np.take(tensor, order, axis) is back in the reference order. Memory: two matrices plus a
    width x width similarity table."""
    from llmscan.watermark.blind_stat.sanitize import mlp_blocks

    undo: dict[str, tuple[int, np.ndarray]] = {}
    with open_checkpoint(model) as sus, open_checkpoint(reference) as ref:
        blocks = mlp_blocks(dict(sus.tensors))
        by_prefix: dict[str, list[str]] = {}
        for name, (prefix, _, _) in blocks.items():
            by_prefix.setdefault(prefix, []).append(name)
        for prefix, names in by_prefix.items():
            anchor = next((n for n in names if len(sus.tensors[n].shape) == 2 and n in ref.tensors), None)
            if anchor is None or ref.tensors[anchor].shape != sus.tensors[anchor].shape:
                continue
            axis = blocks[anchor][1]
            a, b = (np.moveaxis(c.to_float32(anchor), axis, 0) for c in (sus, ref))
            a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-30)
            b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-30)
            order = np.argsort(np.argmax(a @ b.T, axis=1), kind="stable")
            for n in names:
                undo[n] = (blocks[n][1], order)
    return undo


def verify(model: str, secret: dict, job: ops.Job | None = None, reference: str | None = None) -> dict:
    """The owner's test. With `reference` (the owner's own unmarked weights) neuron reordering is
    undone first. Returns per-family statistics and `detected` (z >= 6 or bit error <= 0.25
    pooled over the target tensors). `z` is against the hypothesis "this checkpoint is unrelated
    to the key"."""
    job = job or ops.Job()
    family, key, rate, strength = secret["family"], secret["key"], secret["rate"], secret["strength"]
    if family == "order":
        return _verify_order(model, key, job)
    agree = total = 0
    zsum, k = 0.0, 0
    per = {}
    undo = realign(model, reference) if reference else {}

    def back(arr: np.ndarray, name: str, shape) -> np.ndarray:
        if name not in undo:
            return arr
        return np.take(arr.reshape(shape), undo[name][1], axis=undo[name][0]).reshape(-1)

    with open_checkpoint(model) as ckpt:
        for i, name in enumerate(secret["targets"]):
            job.report(i / len(secret["targets"]), name)
            if name not in ckpt.tensors:
                continue
            info = ckpt.tensors[name]
            if family in ("lsb_replace", "lsb_match", "lsb_repeat"):
                codes = back(read_codes(ckpt, name), name, info.shape)
                pos = _positions(key, name, len(codes), rate)
                a = int(((codes[pos] & 1) == _bits_for(family, key, name, len(codes))[pos]).sum())
                agree, total = agree + a, total + len(pos)
                per[name] = a / max(1, len(pos))
                continue
            flat = back(ckpt.to_float64(name).reshape(-1), name, info.shape)
            if family in ("qim", "dqim"):
                step = secret["steps"][name] if "steps" in secret else strength * float(flat.std())
                pos = _positions(key, name, flat.size, rate)
                x = flat[pos]
                if family == "dqim":
                    x = x - rng_for(key, name, "dither").random(flat.size)[pos] * step
                decoded = np.round(x / (step / 2)).astype(np.int64) & 1
                a = int((decoded == _bits(key, name, flat.size)[pos]).sum())
                agree, total = agree + a, total + len(pos)
                per[name] = a / max(1, len(pos))
            elif family in ("spread", "spread_gauss"):
                c = _carrier(key, name, flat.size, family == "spread_gauss")
                z = float(flat @ c / (flat.std() * np.sqrt(flat.size)))
                zsum, k = zsum + z, k + 1
                per[name] = z
            elif family == "projection":
                idx, x, bits = _projection(key, name, flat.size)
                a = int((np.sign(x @ flat[idx]) == bits).sum())
                agree, total = agree + a, total + len(bits)
                per[name] = a / len(bits)
            elif family == "lowrank":
                u, v = _uv(key, name, info.shape)
                w = flat.reshape(info.shape)
                z = float(u @ w @ v / w.std())  # u^T W v ~ N(0, std^2) for an unrelated W
                zsum, k = zsum + z, k + 1
                per[name] = z
    out = {"family": family, "tensors": len(per)}
    if total:
        ber = 1 - agree / total
        z = (agree - total / 2) / np.sqrt(total / 4)
        out.update(bit_error=round(ber, 6), bits=total, z=round(float(z), 2), detected=bool(ber <= 0.25 and z >= 6))
    else:
        z = zsum / np.sqrt(max(1, k))
        out.update(z=round(float(z), 2), detected=bool(z >= 6))
    out["per_tensor"] = {n: round(float(v), 4) for n, v in per.items()}
    return out
