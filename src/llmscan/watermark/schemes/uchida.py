"""Uchida, Nagai, Sakazawa, Satoh: "Embedding Watermarks into Deep Neural Networks" (ICMR 2017).

The carrier is one weight tensor W. Its mean over the output axis, flattened, is w (length M).
A secret matrix X (T x M, standard normal, drawn from the key) defines the extractor
`bits = (X w > 0)`. The paper trains with the regularizer `BCE(sigmoid(X w), b)` added to the
task loss. Two modes:

- `direct` (numpy): gradient descent on the regularizer alone, starting from the released
  weights, stopping when every logit has the requested margin. This is the paper's loss without
  the task term; each step moves every row of W by the same vector, which is the smallest
  Frobenius change for a given change of w. Rounding to the storage dtype is inside the loop.
- `train` (torch, `schemes.training.embed_regularized`): the paper's fine-tune-to-embed setting,
  task loss plus `lam` times the regularizer.

Peak memory: the carrier tensor in float32 three times, plus X (T x M float32).
"""

from __future__ import annotations

import numpy as np

from llmscan import ops, patch
from llmscan.watermark.schemes import _common as c

NAME = "uchida"


def projection(key: str, tensor: str, bits: int, m: int) -> np.ndarray:
    return c.keyed_rng(key, NAME, tensor).standard_normal((bits, m), dtype=np.float32)


def carrier(w: np.ndarray) -> np.ndarray:
    return w.reshape(w.shape[0], -1).mean(axis=0, dtype=np.float64)


def embed(source, out, key: str, message: str = "", tensor: str | None = None, bits: int = 256,
          strength: float = 0.5, max_iter: int = 5000, dry_run: bool = False, job: ops.Job | None = None) -> dict:
    with c.open_model(source) as ck:
        name = c.resolve_target(ck, tensor)
        info = ck.tensors[name]
        w0 = ck.to_float32(name)
    m = int(np.prod(info.shape[1:]))
    x = projection(key, name, bits, m).astype(np.float64)
    sign = 2.0 * c.payload_bits(key, message, bits) - 1.0
    lr = 4.0 / (np.sqrt(m) + np.sqrt(bits)) ** 2
    delta = np.zeros(m)
    w, steps = w0, 0
    for steps in range(max_iter + 1):
        w = c.stored(w0 + delta.reshape((1,) + info.shape[1:]).astype(np.float32), info.dtype)
        z = x @ carrier(w)
        if (sign * z).min() >= strength or steps == max_iter:
            break
        delta -= lr * (x.T @ (1.0 / (1.0 + np.exp(-z)) - (sign > 0)))
    margin = float((sign * (x @ carrier(w))).min())
    stats = {"tensor": name, "bits": bits, "steps": steps, "min_margin": margin,
             "relative_change": float(np.linalg.norm(w - w0) / np.linalg.norm(w0)),
             "std_before": float(w0.std()), "std_after": float(w.std())}
    recipe = {"op": "watermark.scheme_embed", "scheme": NAME, "mode": "direct", "key_id": c.key_id(key),
              "message": message, "tensor": name, "bits": bits, "strength": strength}
    res = patch.apply_edit(source, out, lambda n, t, ck: w if n == name else None, recipe, dry_run, job)
    return {**res, **stats}


def verify(model, key: str, message: str = "", tensor: str | None = None, bits: int = 256, **_) -> dict:
    with c.open_model(model) as ck:
        name = c.resolve_target(ck, tensor)
        w = ck.to_float32(name)
    z = projection(key, name, bits, w[0].size).astype(np.float64) @ carrier(w)
    want = c.payload_bits(key, message, bits)
    ok = int(((z > 0) == (want == 1)).sum())
    res = c.match_result(NAME, ok, bits, 0.5, {name: ok / bits},
                         ["the carrier tensor keeps its name, shape and index order"])
    res["min_margin"] = float(((2.0 * want - 1.0) * z).min())
    return res


def torch_loss(weight, key: str, message: str, tensor: str, bits: int = 256):
    """The paper's regularizer on a torch parameter (for train-time embedding)."""
    from llmscan import runtime as _runtime
    torch = _runtime._torch()
    x = torch.from_numpy(projection(key, tensor, bits, weight[0].numel())).to(weight.device)
    b = torch.from_numpy(c.payload_bits(key, message, bits).astype(np.float32)).to(weight.device)
    z = x @ weight.float().reshape(weight.shape[0], -1).mean(0)
    return torch.nn.functional.binary_cross_entropy_with_logits(z, b, reduction="sum")
