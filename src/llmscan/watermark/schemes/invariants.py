"""Fernandez, Couairon, Furon, Douze: "Functional Invariants to Watermark Large Transformers"
(ICASSP 2024, arXiv:2310.11446). Feed-forward permutation invariant only.

Each feed-forward block carries one byte: the key defines 256 permutations of the block's hidden
neurons, and the byte selects which one is applied (rows of the input-side matrices, columns of
the output matrix). The network function is unchanged. Extraction applies each of the 256
permutations to the owner's original input-side matrix and picks the one with the smallest
squared error against the suspect (Sec. 3.2), so it needs the original as `reference`.

Not implemented: attention-head permutation, layer-norm scaling, QK rotations.

`verify` also reports `aligned_fraction`: the share of hidden neurons whose nearest reference
neuron (cosine) is a one-to-one match. A high value with a failed byte match means the suspect
derives from the reference but its neuron order, and with it the identifier, was changed.

Peak memory: two weight matrices in float32 (suspect and reference), plus a hidden x hidden
float32 similarity matrix for the alignment report.
"""

from __future__ import annotations

import numpy as np

from llmscan import ops, patch
from llmscan.watermark.schemes import _common as c

NAME = "invariants"
CHOICES = 256


def _perm(key: str, block: str, choice: int, n: int) -> np.ndarray:
    return c.keyed_rng(key, NAME, block, choice).permutation(n)


def payload_bytes(key: str, message: str, n: int) -> np.ndarray:
    return np.packbits(c.payload_bits(key, message, 8 * n))


def embed(source, out, key: str, message: str = "", dry_run: bool = False, job: ops.Job | None = None) -> dict:
    with c.open_model(source) as ck:
        blocks = c.ffn_blocks(ck.tensors)
        if not blocks:
            raise ops.OperationError("no feed-forward blocks recognized (Llama and GPT-NeoX names are supported)")
        ident = payload_bytes(key, message, len(blocks))
        plan = {}
        for (prefix, b), byte in zip(blocks.items(), ident):
            pi = _perm(key, prefix, int(byte), ck.tensors[b["rows"][0]].shape[0])
            plan.update({n: (0, pi) for n in b["rows"]})
            plan.update({n: (1, pi) for n in b["cols"]})

    def edit(name, info, ck):
        if name not in plan:
            return None
        axis, pi = plan[name]
        return np.take(ck.to_float32(name), pi, axis=axis)

    recipe = {"op": "watermark.scheme_embed", "scheme": NAME, "key_id": c.key_id(key), "message": message,
              "blocks": len(blocks), "invariant": "ffn-permutation"}
    res = patch.apply_edit(source, out, edit, recipe, dry_run, job)
    return {**res, "blocks": len(blocks), "bytes": len(blocks)}


def verify(model, key: str, message: str = "", reference: str | None = None, **_) -> dict:
    if not reference:
        raise ops.OperationError("invariants verification needs reference=<the owner's original checkpoint>")
    loc, extracted, aligned = {}, [], []
    with c.open_model(model) as ck, c.open_model(reference) as ref:
        blocks = c.ffn_blocks(ref.tensors)
        ident = payload_bytes(key, message, len(blocks))
        for (prefix, b), byte in zip(blocks.items(), ident):
            name = next(n for n in b["rows"] if len(ref.tensors[n].shape) == 2)
            if name not in ck.tensors or ck.tensors[name].shape != ref.tensors[name].shape:
                extracted.append(-1)
                continue
            s, r = ck.to_float32(name), ref.to_float32(name)
            err = [float(((s - r[_perm(key, prefix, ch, r.shape[0])]) ** 2).sum()) for ch in range(CHOICES)]
            extracted.append(int(np.argmin(err)))
            loc[name] = float(extracted[-1] == byte)
            sn = s / np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-12)
            rn = r / np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12)
            aligned.append(len(np.unique((sn @ rn.T).argmax(axis=1))) / s.shape[0])
    ok = int(sum(e == int(b) for e, b in zip(extracted, ident)))
    res = c.match_result(NAME, ok, len(ident), 1 / CHOICES, loc,
                         ["the verifier holds the original weights"], unit="bytes")
    res["aligned_fraction"] = float(np.mean(aligned)) if aligned else 0.0
    return res
