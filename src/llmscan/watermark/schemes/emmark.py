"""Zhang and Koushanfar: "EmMark: Robust Watermarks for IP Protection of Embedded Quantized
Large Language Models" (DAC 2024, arXiv:2402.17938).

Every block weight matrix is quantized to `quant_bits` integers. Each integer weight W_i gets the
score `S = alpha / |W_i| + beta * max(A) / (A_i - min(A))` (Eq. 2-4, lower is better), where A is
the full-precision activation magnitude of the weight's input channel; weights at the extreme
levels are excluded. Of the `ratio * bits` best-scored positions per matrix, `bits` are drawn
with the key and each receives +1 or -1 (Eq. 5). Verification re-derives the positions from the
original weights and compares the integer difference with the signature (Eq. 6-7), so it needs
the owner's original checkpoint as `reference`.

Differences from the paper, stated in the result:
- The quantizer is symmetric round-to-nearest per output row; the paper marks SmoothQuant,
  LLM.int8() and AWQ models. The output stores the dequantized values in the source's float
  dtype, so every block matrix changes, not only the marked positions. `bits=0` writes the
  quantized model without a signature, which is the baseline for capability cost.
- Without `activations` (a .npz from `watermark.scheme_calibrate`) beta is treated as 0.

Peak memory: one weight matrix in float32, its integer levels, and one float64 score array.
"""

from __future__ import annotations

import numpy as np

from llmscan import ops, patch
from llmscan.watermark.schemes import _common as c

NAME = "emmark"


def _plan(w: np.ndarray, name: str, key: str, bits: int, quant_bits: int, ratio: int,
          alpha: float, beta: float, act: np.ndarray | None):
    """Integer levels, row scales, marked flat positions and their +-1 signature."""
    q, scale = c.rtn_rows(w, quant_bits)
    qmax = (1 << (quant_bits - 1)) - 1
    if bits == 0:
        return q, scale, np.zeros(0, np.int64), np.zeros(0, np.int32)
    mag = np.abs(q).astype(np.float64)
    with np.errstate(divide="ignore"):
        score = alpha / mag
        if act is not None and beta > 0:
            score = score + beta * (act.max() / (act - act.min()))[None, :]
    score[(mag == 0) | (mag >= qmax)] = np.inf
    flat = score.ravel()
    pool = min(ratio * bits, int(np.isfinite(flat).sum()))
    if pool < bits:
        raise ops.OperationError(f"{name}: only {pool} usable positions for {bits} bits")
    cand = np.argpartition(flat, pool - 1)[:pool]
    cand = cand[np.lexsort((cand, flat[cand]))]  # deterministic order under score ties
    rng = c.keyed_rng(key, NAME, name)
    where = np.sort(rng.choice(cand, size=bits, replace=False))
    return q, scale, where, rng.choice(np.array([-1, 1], np.int32), size=bits)


def _activations(path: str | None) -> dict[str, np.ndarray]:
    if not path:
        return {}
    with np.load(path) as z:
        return {k: z[k].astype(np.float64) for k in z.files}


def embed(source, out, key: str, message: str = "", bits: int = 300, quant_bits: int = 8, ratio: int = 50,
          alpha: float = 0.5, beta: float = 0.5, activations: str | None = None,
          dry_run: bool = False, job: ops.Job | None = None) -> dict:
    acts = _activations(activations)
    with c.open_model(source) as ck:
        targets = set(c.linear_weights(ck))
    marked = {}

    def edit(name, info, ck):
        if name not in targets:
            return None
        w = ck.to_float32(name)
        q, scale, where, sig = _plan(w, name, key, bits, quant_bits, ratio, alpha, beta, acts.get(name))
        q.ravel()[where] += sig
        marked[name] = int(where.size)
        return (q * scale).astype(np.float32)

    recipe = {"op": "watermark.scheme_embed", "scheme": NAME, "key_id": c.key_id(key), "bits_per_matrix": bits,
              "quant_bits": quant_bits, "ratio": ratio, "alpha": alpha, "beta": beta if acts else 0.0,
              "activations": bool(acts)}
    res = patch.apply_edit(source, out, edit, recipe, dry_run, job)
    return {**res, "changed": len(res["changed"]), "matrices": len(marked), "bits": sum(marked.values()),
            "deviations": ["round-to-nearest per-row quantizer", *([] if acts else ["no activation term (beta = 0)"])]}


def verify(model, key: str, reference: str | None = None, bits: int = 300, quant_bits: int = 8, ratio: int = 50,
           alpha: float = 0.5, beta: float = 0.5, activations: str | None = None, **_) -> dict:
    if not reference:
        raise ops.OperationError("emmark verification needs reference=<the owner's original checkpoint>")
    acts = _activations(activations)
    ok = against = total = 0
    loc = {}
    with c.open_model(model) as ck, c.open_model(reference) as ref:
        for name in c.linear_weights(ref):
            if name not in ck.tensors or ck.tensors[name].shape != ref.tensors[name].shape:
                continue
            q, scale, where, sig = _plan(ref.to_float32(name), name, key, bits, quant_bits, ratio, alpha, beta, acts.get(name))
            seen = np.rint(ck.to_float32(name).ravel()[where] / np.broadcast_to(scale, q.shape).ravel()[where])
            moved = seen - q.ravel()[where]
            hit = int((moved == sig).sum())
            ok, against, total = ok + hit, against + int((moved == -sig).sum()), total + where.size
            loc[name] = hit / max(1, where.size)
    # The paper reports the extraction rate matched / total (WER). For the p-value the null is a
    # model with no payload under this key, whose keyed positions step up or down with equal
    # probability, so among positions that moved one level, matches are Binomial(n, 1/2).
    res = c.match_result(NAME, ok, ok + against, 0.5, loc,
                         ["the verifier holds the original weights", "tensor names and index order are unchanged",
                          "without the payload, a keyed position is as likely to step against the signature as with it"])
    res.update({"total": total, "opposite": against, "match_rate": ok / max(1, total), "error_rate": 1.0 - ok / max(1, total)})
    res["evidence"]["findings"] = [f"{ok} of {total} keyed positions carry the signature step (extraction rate "
                                   f"{ok / max(1, total):.4f}); {against} carry the opposite step"]
    return res
