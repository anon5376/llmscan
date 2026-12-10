"""Blind removal attempts: transformations applied without knowing whether or where a mark is.

Three independent steps, each aimed at a class of marks (see `docs/research/31-*.md`):

- permute: reorder the hidden neurons of every MLP block with one random permutation per block.
  The network computes the same function and every moved value is bit-identical, but anything
  addressed by position in those matrices (keyed LSBs, carriers, projections) no longer lines up.
  An owner who holds the original weights can undo it by matching neurons.
- noise: add independent Gaussian noise of `noise` standard deviations of each tensor.
- low_bits: replace the lowest `low_bits` mantissa bits of every stored value by random bits.

Whether a mark is gone is decided by its owner's verifier, never by this module or the detector.
Peak memory: one tensor as float64 plus a same-sized random array.
"""

from __future__ import annotations

import hashlib

import numpy as np

from llmscan import ops
from llmscan.checkpoint import open_checkpoint
from llmscan.io import encode
from llmscan.patch import apply_edit
from llmscan.watermark.blind_stat.fixtures import CODE, codes_to_values

# (suffix of the tensor name, axis that indexes the hidden neurons), per MLP naming scheme.
MLP_SCHEMES = [
    {"mlp.gate_proj.weight": 0, "mlp.up_proj.weight": 0, "mlp.down_proj.weight": 1},  # Llama, Qwen, SmolLM
    {"mlp.dense_h_to_4h.weight": 0, "mlp.dense_h_to_4h.bias": 0, "mlp.dense_4h_to_h.weight": 1},  # GPT-NeoX
    {"mlp.c_fc.weight": 1, "mlp.c_fc.bias": 0, "mlp.c_proj.weight": 0},  # GPT-2 (Conv1D stores in x out)
    {"mlp.fc_in.weight": 0, "mlp.fc_in.bias": 0, "mlp.fc_out.weight": 1},
]
MANTISSA = {"BF16": 7, "F16": 10, "F32": 23}


def _rng(seed: int, name: str, salt: str) -> np.random.Generator:
    return np.random.default_rng(np.frombuffer(hashlib.sha256(f"{seed}\0{name}\0{salt}".encode()).digest(), "<u8"))


def mlp_blocks(tensors: dict) -> dict[str, tuple[str, int, int]]:
    """{tensor name: (block prefix, neuron axis, width)} for every MLP block whose tensors all
    agree on the hidden width. Blocks that do not fit a known scheme are left alone."""
    out = {}
    for scheme in MLP_SCHEMES:
        first = next(iter(scheme))
        for name in tensors:
            if not name.endswith(first):
                continue
            prefix = name[:-len(first)]
            members = {prefix + s: ax for s, ax in scheme.items() if prefix + s in tensors}
            weights = [s for s in scheme if s.endswith(".weight")]
            if any(prefix + s not in tensors for s in weights):
                continue
            widths = {tensors[n].shape[ax] for n, ax in members.items() if len(tensors[n].shape) > ax}
            if len(widths) == 1 and all(len(tensors[n].shape) > ax for n, ax in members.items()):
                for n, ax in members.items():
                    out[n] = (prefix, ax, next(iter(widths)))
    return out


def make_edit(tensors: dict, permute: bool, noise: float, low_bits: int, seed: int, min_numel: int = 4096):
    blocks = mlp_blocks(tensors) if permute else {}

    def edit(name, info, ckpt):
        if info.dtype not in CODE:
            return None
        touch_values = (noise > 0 or low_bits > 0) and info.numel >= min_numel and len(info.shape) >= 2
        if name not in blocks and not touch_values:
            return None
        w = ckpt.to_float64(name) if noise > 0 and touch_values else ckpt.to_float32(name)
        if name in blocks:
            prefix, axis, width = blocks[name]
            w = np.take(w, _rng(seed, prefix, "perm").permutation(width), axis=axis)
        if noise > 0 and touch_values:
            w = w + _rng(seed, name, "noise").standard_normal(w.shape) * (noise * float(w.std()))
        if low_bits > 0 and touch_values:
            utype = CODE[info.dtype][0]
            codes = np.frombuffer(encode(w.astype(np.float32), info.dtype), utype).copy()
            k = min(low_bits, MANTISSA[info.dtype])
            mask = np.array((1 << k) - 1, codes.dtype)
            codes = (codes & ~mask) | _rng(seed, name, "bits").integers(0, 1 << k, codes.size, dtype=codes.dtype)
            w = codes_to_values(codes, info.dtype).reshape(info.shape)
        return np.asarray(w, np.float32)

    return edit


def sanitize(model: str, out: str | None, permute: bool = True, noise: float = 0.0, low_bits: int = 1,
             seed: int = 0, dry_run: bool = False, job: ops.Job | None = None) -> dict:
    with open_checkpoint(model) as ckpt:
        tensors = dict(ckpt.tensors)
    blocks = mlp_blocks(tensors) if permute else {}
    recipe = {"operation": "watermark.blind_stat_sanitize", "permute": permute, "noise": noise, "low_bits": low_bits,
              "seed": seed, "permuted_blocks": len({b[0] for b in blocks.values()})}
    result = apply_edit(model, out, make_edit(tensors, permute, noise, low_bits, seed), recipe, dry_run=dry_run, job=job)
    result["permuted_blocks"] = recipe["permuted_blocks"]
    return result
