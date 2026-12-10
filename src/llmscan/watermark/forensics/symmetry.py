"""The hidden-unit relabelling symmetry as an identifier channel, and its removal.

An MLP block computes down(act(up(x))) (with a gate in LLaMA-style blocks). Reordering the hidden
units (the rows of the input maps together with the columns of the output map) leaves the
function unchanged; only the order of a floating-point sum changes. A block of H units therefore
holds log2(H!) bits that no value-level statistic can see: every tensor keeps exactly the same
multiset of rows. This symmetry is well known (Hecht-Nielsen 1990); using it to carry an
identifier, and sorting it away, is what is tested here.

`permute` writes a copy with an identifier-keyed order (research fixture). `canonical` writes a
copy whose units are sorted by a digest of each unit's own input weights, an order that depends
only on the values, so any two relabelled copies of a model become byte-identical.

Supported block layouts: LLaMA/Qwen/SmolLM (`mlp.gate_proj`, `mlp.up_proj`, `mlp.down_proj`) and
GPT-NeoX/Pythia (`mlp.dense_h_to_4h`, `mlp.dense_4h_to_h`). Peak memory: about 3 arrays the size
of the largest MLP matrix.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

from llmscan import ops
from llmscan.checkpoint import open_checkpoint
from llmscan.patch import apply_edit
from llmscan.safetensors_io import CheckpointError

# (suffix, axis of the hidden dimension); the first entry of a layout supplies the sort key
LAYOUTS = [
    [("mlp.up_proj.weight", 0), ("mlp.gate_proj.weight", 0), ("mlp.up_proj.bias", 0), ("mlp.gate_proj.bias", 0), ("mlp.down_proj.weight", 1)],
    [("mlp.dense_h_to_4h.weight", 0), ("mlp.dense_h_to_4h.bias", 0), ("mlp.dense_4h_to_h.weight", 1)],
]


def blocks(tensors: dict) -> dict[str, list[tuple[str, int]]]:
    """prefix -> [(tensor name, hidden axis)] for every MLP block found; the first is the key tensor."""
    out = {}
    for layout in LAYOUTS:
        key_suffix = layout[0][0]
        for name in tensors:
            if not name.endswith(key_suffix):
                continue
            prefix = name[:-len(key_suffix)]
            members = [(prefix + s, ax) for s, ax in layout if prefix + s in tensors]
            hidden = tensors[name].shape[0]
            if len(members) >= 2 and all(tensors[n].shape[ax] == hidden for n, ax in members) and members[-1][1] == 1:
                out[prefix] = members
    return out


def capacity_bits(tensors: dict) -> float:
    return sum(math.lgamma(tensors[m[0][0]].shape[0] + 1) / math.log(2) for m in blocks(tensors).values())


def _rewrite(source: Path, out: Path, order_for, recipe: dict, job: ops.Job, dry_run: bool = False) -> dict:
    try:
        with open_checkpoint(source) as ck:
            found = blocks(ck.tensors)
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None
    if not found:
        raise ops.OperationError("no supported MLP blocks found (LLaMA-style or GPT-NeoX-style names)")
    member = {name: (prefix, axis) for prefix, ms in found.items() for name, axis in ms}
    cache: dict[str, np.ndarray] = {}

    def edit(name, info, ckpt):
        if name not in member:
            return None
        prefix, axis = member[name]
        if prefix not in cache:
            cache.clear()  # blocks are stored together; keep one order at a time
            cache[prefix] = order_for(prefix, found[prefix][0][0], ckpt)
        order = cache[prefix]
        if np.array_equal(order, np.arange(len(order))):
            return None
        w = ckpt.to_float32(name)
        return w[order] if axis == 0 else w[:, order]

    result = apply_edit(source, out, edit, recipe, dry_run=dry_run, job=job)
    result["blocks"] = len(found)
    result["capacity_bits"] = round(sum(math.lgamma(1 + _hidden(source, ms[0][0])) / math.log(2) for ms in found.values()), 1)
    return result


def _hidden(source: Path, name: str) -> int:
    with open_checkpoint(source) as ck:
        return ck.tensors[name].shape[0]


def permute(source: Path, out: Path, identifier: str, job: ops.Job, dry_run: bool = False) -> dict:
    def order_for(prefix, key_name, ckpt):
        seed = int.from_bytes(hashlib.sha256(f"units:{identifier}:{prefix}".encode()).digest()[:8], "little")
        return np.random.default_rng(seed).permutation(ckpt.tensors[key_name].shape[0])
    return _rewrite(source, out, order_for, {"operation": "watermark.forensics.permute_units", "identifier": identifier}, job, dry_run)


def canonical(source: Path, out: Path, job: ops.Job, dry_run: bool = False) -> dict:
    def order_for(prefix, key_name, ckpt):
        info = ckpt.tensors[key_name]
        stride = info.nbytes // info.shape[0]
        digests = []
        buf = b""
        for chunk in ckpt.iter_bytes(key_name, stride * 256):
            buf += chunk
            usable = len(buf) - len(buf) % stride
            digests += [hashlib.blake2b(buf[i:i + stride], digest_size=16).digest() for i in range(0, usable, stride)]
            buf = buf[usable:]
        return np.array(sorted(range(len(digests)), key=digests.__getitem__))
    return _rewrite(source, out, order_for, {"operation": "watermark.forensics.canonical_units"}, job, dry_run)
