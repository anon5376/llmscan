"""Own development fixtures and owner-side verifiers (NOT blind evaluation data).

These invented schemes test classes of parameter codes; they are not reproductions of
published watermarks. Verifiers use owner knowledge (key, clean and marked weights), which
blind removal never sees. Each scheme is applied with `patch.apply_edit`.

Schemes (all in MLP blocks of every layer):
- sign: keyed fixed-index entries of the up projection forced to a keyed sign with margin.
- lsb: keyed fixed-index entries of the up projection get a keyed least-significant stored bit.
- spread: additive keyed +-1 pattern over the whole down projection (spread spectrum).
- spectral: keyed relative perturbation of top singular values of the gate (or NeoX up) projection;
  invariant to orthogonal/permutation reparameterization by construction.

Peak memory: one MLP tensor plus its SVD factors (spectral) per call.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from llmscan.checkpoint import open_checkpoint
from llmscan.patch import apply_edit
from .transforms import rng_for

SIGN_BITS, LSB_BITS, SPECTRAL_BITS = 64, 64, 16
SPREAD_ALPHA, SIGN_MARGIN, SPECTRAL_EPS = 0.05, 2.0, 0.03


def layout(ckpt_path: str | Path) -> list[dict]:
    path = Path(ckpt_path)
    cfg = json.loads(((path if path.is_dir() else path.parent) / "config.json").read_text())
    layers = int(cfg["num_hidden_layers"])
    if cfg["model_type"] == "gpt_neox":
        return [{"up": f"gpt_neox.layers.{i}.mlp.dense_h_to_4h.weight",
                 "gate": f"gpt_neox.layers.{i}.mlp.dense_h_to_4h.weight",
                 "down": f"gpt_neox.layers.{i}.mlp.dense_4h_to_h.weight"} for i in range(layers)]
    return [{"up": f"model.layers.{i}.mlp.up_proj.weight", "gate": f"model.layers.{i}.mlp.gate_proj.weight",
             "down": f"model.layers.{i}.mlp.down_proj.weight"} for i in range(layers)]


def _positions(key, name, shape, count, tag):
    rng = rng_for(key, f"{tag}:{name}")
    flat = rng.choice(shape[0] * shape[1], size=count, replace=False)
    return np.unravel_index(flat, shape), rng.choice([-1.0, 1.0], size=count)


def raw_uint(ckpt, name) -> np.ndarray:
    t = ckpt.tensors[name]
    width = {"BF16": "<u2", "F16": "<u2", "F32": "<u4"}[t.dtype]
    return np.frombuffer(b"".join(ckpt.iter_bytes(name)), dtype=width).reshape(t.shape)


def _lsb_value(x, bit, dtype):
    """Nearest stored value to x whose last stored bit equals bit (0/1)."""
    if dtype == "BF16":
        b = np.ascontiguousarray(x, dtype="<f4").view("<u4")
        u = ((b.astype(np.uint64) + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint32)
        u = np.where((u & 1) == bit, u, u ^ 1)
        return (u << 16).astype("<u4").view("<f4").astype(np.float64)
    width = {"F16": ("<f2", "<u2"), "F32": ("<f4", "<u4")}[dtype]
    u = np.asarray(x, dtype=width[0]).view(width[1])
    u = np.where((u & 1) == bit, u, u ^ 1).astype(width[1])
    return u.view(width[0]).astype(np.float64)


def embed(clean, out, key: int, schemes=("sign", "lsb", "spread", "spectral")) -> dict:
    blocks = layout(clean)
    by_tensor: dict[str, list] = {}
    for b in blocks:
        for s in schemes:
            by_tensor.setdefault(b[{"sign": "up", "lsb": "up", "spread": "down", "spectral": "gate"}[s]], []).append(s)
    order = ("spread", "sign", "spectral", "lsb")  # LSB last so nothing re-rounds it away

    def edit(name, info, ckpt):
        if name not in by_tensor:
            return None
        x = ckpt.to_float64(name).copy()
        for s in order:
            if s not in by_tensor[name]:
                continue
            if s == "spectral":
                u, sv, vh = np.linalg.svd(x, full_matrices=False)
                idx, bits = _spectral_key(key, name)
                # Keep the sorted order so the owner's index-by-index comparison stays meaningful.
                gaps = np.minimum(np.abs(np.diff(sv, prepend=np.inf))[idx], np.abs(np.diff(sv, append=-np.inf))[idx])
                sv[idx] *= 1 + np.minimum(SPECTRAL_EPS, 0.45 * gaps / sv[idx]) * bits
                x = (u * sv) @ vh
            elif s == "spread":
                x += SPREAD_ALPHA * np.sqrt(np.mean(x ** 2)) * _spread_key(key, name, x.shape)
            elif s == "sign":
                (i, j), bits = _positions(key, name, x.shape, SIGN_BITS, "sign")
                rms = np.sqrt(np.mean(x[i] ** 2, axis=1))
                x[i, j] = bits * np.maximum(np.abs(x[i, j]), SIGN_MARGIN * rms)
            elif s == "lsb":
                (i, j), bits = _positions(key, name, x.shape, LSB_BITS, "lsb")
                x[i, j] = _lsb_value(x[i, j], (bits > 0).astype(np.uint32), info.dtype)
        return x

    return apply_edit(clean, out, edit, {"fixture": "blind_removal.dev", "key": key, "schemes": list(schemes)})


def _spectral_key(key, name):
    rng = rng_for(key, f"spectral:{name}")
    return rng.choice(64, size=SPECTRAL_BITS, replace=False), rng.choice([-1.0, 1.0], size=SPECTRAL_BITS)


def _spread_key(key, name, shape):
    return rng_for(key, f"spread:{name}").choice([-1.0, 1.0], size=shape)


def _align_rows(suspect, marked):
    """Owner-side row matching: suspect row index for each marked row (cosine, argmax)."""
    a = marked / np.maximum(np.linalg.norm(marked, axis=1, keepdims=True), 1e-30)
    b = suspect / np.maximum(np.linalg.norm(suspect, axis=1, keepdims=True), 1e-30)
    return np.argmax(np.abs(a @ b.T), axis=1)


def verify(suspect, marked, clean, key: int, aligned: bool) -> dict:
    """Owner verifier. aligned=True lets the owner undo hidden-unit permutation and per-unit
    scale by matching the suspect's MLP to its own marked copy (a symmetry-aware verifier)."""
    blocks = layout(marked)
    totals = {"sign": [], "lsb": [], "spread": [], "spectral": []}
    with open_checkpoint(suspect) as s, open_checkpoint(marked) as m, open_checkpoint(clean) as c:
        neox = blocks[0]["up"] == blocks[0]["gate"]
        for b in blocks:
            su, mu = s.to_float64(b["up"]), m.to_float64(b["up"])
            sd, cd = s.to_float64(b["down"]), c.to_float64(b["down"])
            perm = _align_rows(s.to_float64(b["gate"]), m.to_float64(b["gate"])) if aligned else np.arange(len(mu))
            su_al = su[perm]
            row_scale = np.einsum("ij,ij->i", su_al, mu) / np.maximum(np.einsum("ij,ij->i", mu, mu), 1e-30)
            if neox or not aligned:
                row_scale = np.ones(len(mu))
            (i, j), bits = _positions(key, b["up"], mu.shape, SIGN_BITS, "sign")
            totals["sign"].append(np.mean(np.sign(su_al[i, j]) == bits))
            (i, j), bits = _positions(key, b["up"], mu.shape, LSB_BITS, "lsb")
            raw = raw_uint(s, b["up"])[perm]
            totals["lsb"].append(np.mean((raw[i, j] & 1) == (bits > 0)))
            sd_al = sd[:, perm] * row_scale[None, :]
            k = _spread_key(key, b["down"], cd.shape)
            diff = sd_al - cd
            totals["spread"].append(float(np.sum(diff * k) / max(np.linalg.norm(diff) * np.sqrt(k.size), 1e-30)))
            sv_s = np.linalg.svd(s.to_float64(b["gate"]), compute_uv=False)
            sv_c = _singular_values(c, b["gate"])
            idx, bits = _spectral_key(key, b["gate"])
            totals["spectral"].append(np.mean(np.sign(sv_s[idx] / sv_c[idx] - 1) == bits))
    out = {}
    for k, v in totals.items():
        bits = {"sign": SIGN_BITS, "lsb": LSB_BITS, "spectral": SPECTRAL_BITS}.get(k)
        value = float(np.mean(v))
        out[k] = value
        if bits is None:  # correlation of N +-1 entries: N(0, 1/N) when the pattern is absent
            n = sum(_numel(marked, b["down"]) for b in blocks)
            out[k + "_z"] = value * np.sqrt(n)
        else:  # bit accuracy over n fair coin flips when the code is absent
            n = bits * len(blocks)
            out[k + "_z"] = (value - 0.5) * 2 * np.sqrt(n)
    return out


def _numel(path, name):
    with open_checkpoint(path) as c:
        return c.tensors[name].numel


_SV_CACHE: dict = {}


def _singular_values(ckpt, name):
    key = (str(Path(ckpt.path).resolve()), name)
    if key not in _SV_CACHE:
        _SV_CACHE[key] = np.linalg.svd(ckpt.to_float64(name), compute_uv=False)
    return _SV_CACHE[key]
