"""Liu, Weng, Zhu: "Watermarking Deep Neural Networks with Greedy Residuals" (ICML 2021, PMLR 139).

The carrier tensor is flattened (length m), average-pooled to d = b * b' values (Eq. 5-7) and
reshaped to b rows. In each row the floor(b' * eta) entries of largest magnitude are kept and
the residual psi_i is their sum divided by b' (Eq. 8). Bit i is the sign of psi_i. Embedding
minimizes the hinge term `sum_i relu(mu - omega_i psi_i)` (Eq. 2).

Differences from the paper, all stated in the result:
- The signature is HMAC-SHA256(key, message) rather than an RSA signature, so only the key
  holder can verify. Robustness measurements do not depend on this.
- `direct` mode descends the hinge term alone from the released weights (the paper alternates it
  with the task loss during training; `schemes.training.embed_regularized` does that).
- mu is `strength` times the standard deviation of psi over the rows of the unmarked tensor.
  The paper's fixed mu = 0.1 is available as `mu`.

Peak memory: the carrier tensor in float32 and float64, about four copies in total.
"""

from __future__ import annotations

import numpy as np

from llmscan import ops, patch
from llmscan.watermark.schemes import _common as c

NAME = "greedy_residuals"


def _windows(m: int, d: int) -> tuple[np.ndarray, np.ndarray]:
    i = np.arange(1, d + 1, dtype=np.int64)
    lo = (i - 1) * m // d
    hi = -((-i * m) // d)
    return lo, np.maximum(hi, lo + 1)


def _layout(m: int, bits: int, width: int) -> tuple[int, int]:
    bp = min(width, m // bits)
    if bp < 2:
        raise ops.OperationError(f"tensor has {m} values; too few for {bits} bits")
    return bp, bits * bp


def residuals(flat: np.ndarray, bits: int, width: int, eta: float):
    """psi (bits,), the pooled rows gamma (bits, b'), and the selected column indices per row."""
    bp, d = _layout(flat.size, bits, width)
    lo, hi = _windows(flat.size, d)
    cs = np.concatenate([[0.0], np.cumsum(flat, dtype=np.float64)])
    gamma = ((cs[hi] - cs[lo]) / (hi - lo)).reshape(bits, bp)
    keep = max(1, int(bp * eta))
    sel = np.argpartition(-np.abs(gamma), keep - 1, axis=1)[:, :keep]
    psi = np.take_along_axis(gamma, sel, axis=1).sum(axis=1) / bp
    return psi, gamma, sel, (lo, hi)


def embed(source, out, key: str, message: str = "", tensor: str | None = None, bits: int = 256,
          strength: float = 4.0, mu: float | None = None, width: int = 253, eta: float = 0.5,
          max_iter: int = 2000, dry_run: bool = False, job: ops.Job | None = None) -> dict:
    with c.open_model(source) as ck:
        name = c.resolve_target(ck, tensor)
        info = ck.tensors[name]
        w0 = ck.to_float32(name)
    omega = 2.0 * c.payload_bits(key, message, bits) - 1.0
    psi0, gamma0, _, (lo, hi) = residuals(w0.ravel(), bits, width, eta)
    target = float(mu) if mu is not None else strength * float(psi0.std())
    step = 0.02 * float(np.abs(gamma0).mean())
    delta = np.zeros(w0.size)
    w, steps = w0, 0
    for steps in range(max_iter + 1):
        w = c.stored((w0.ravel() + delta).astype(np.float32).reshape(info.shape), info.dtype)
        psi, _, sel, _ = residuals(w.ravel(), bits, width, eta)
        bad = np.flatnonzero(omega * psi < target)
        if bad.size == 0 or steps == max_iter:
            break
        g = np.zeros(gamma0.shape)
        g[bad[:, None], sel[bad]] = (step * omega[bad])[:, None]
        inc = np.zeros(w0.size + 1)
        np.add.at(inc, lo, g.ravel())
        np.add.at(inc, hi, -g.ravel())
        delta += np.cumsum(inc)[:-1]
    psi = residuals(w.ravel(), bits, width, eta)[0]
    stats = {"tensor": name, "bits": bits, "steps": steps, "mu": target, "null_sd": float(psi0.std()),
             "min_margin": float((omega * psi).min()),
             "relative_change": float(np.linalg.norm(w - w0) / np.linalg.norm(w0)),
             "std_before": float(w0.std()), "std_after": float(w.std()),
             "deviations": ["HMAC signature instead of RSA", "hinge term without the task loss"]}
    recipe = {"op": "watermark.scheme_embed", "scheme": NAME, "mode": "direct", "key_id": c.key_id(key),
              "message": message, "tensor": name, "bits": bits, "mu": target, "width": width, "eta": eta}
    res = patch.apply_edit(source, out, lambda n, t, ck: w if n == name else None, recipe, dry_run, job)
    return {**res, **stats}


def verify(model, key: str, message: str = "", tensor: str | None = None, bits: int = 256,
           width: int = 253, eta: float = 0.5, **_) -> dict:
    with c.open_model(model) as ck:
        name = c.resolve_target(ck, tensor)
        w = ck.to_float32(name)
    psi = residuals(w.ravel(), bits, width, eta)[0]
    omega = 2.0 * c.payload_bits(key, message, bits) - 1.0
    ok = int((np.sign(psi) == omega).sum())
    res = c.match_result(NAME, ok, bits, 0.5, {name: ok / bits},
                         ["the carrier tensor keeps its name, shape and index order"])
    res["min_margin"] = float((omega * psi).min())
    return res


def torch_loss(weight, key: str, message: str, tensor: str, bits: int = 256, mu: float = 0.1,
               width: int = 253, eta: float = 0.5):
    """Eq. 2 on a torch parameter, with the selection recomputed each call (no gradient through it)."""
    from llmscan import runtime as _runtime
    torch = _runtime._torch()
    flat = weight.float().reshape(-1)
    bp, d = _layout(flat.numel(), bits, width)
    lo, hi = _windows(flat.numel(), d)
    cs = torch.cat([flat.new_zeros(1), flat.double().cumsum(0)])
    lo_t, hi_t = torch.from_numpy(lo), torch.from_numpy(hi)
    gamma = ((cs[hi_t] - cs[lo_t]) / (hi_t - lo_t)).reshape(bits, bp)
    sel = gamma.detach().abs().topk(max(1, int(bp * eta)), dim=1).indices
    psi = gamma.gather(1, sel).sum(1) / bp
    omega = torch.from_numpy(2.0 * c.payload_bits(key, message, bits) - 1.0)
    return torch.relu(mu - omega * psi).sum().float()
