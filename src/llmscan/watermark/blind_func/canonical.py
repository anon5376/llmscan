"""Move a checkpoint to a canonical point of its function-preserving symmetry orbit.

Every user copy that differs from another only by a gauge transformation (neuron or head
permutation, up/down rescaling, norm-weight folding, V/O change of basis, Q/K RoPE-pair
rotation and rescaling) maps to the same output, up to the rounding of the stored dtype. The
output computes the same function as the input; nothing here looks for a watermark.

Gauges handled, per decoder layer (`llama` layout):
- RMSNorm weights folded into the columns of the linear layers that read them (norm := 1).
  Only for model types known to use plain RMSNorm (`RMS_NORM_TYPES`).
- MLP: up_i -> k up_i, down_:,i -> down_:,i / k with |up_i| = |down_:,i|; neurons sorted by
  |gate_i| (gate has no scale gauge, so the key is gauge-invariant).
- V/O per KV head: V_h -> M V_h (and bias), O_j -> O_j M^-1 for the query heads j of the group,
  with M chosen so V_h V_h^T = sum_j O_j^T O_j, rotated to its eigenbasis, signs fixed.
- Q/K per RoPE pair (i, i + D/2) per KV group: common 2-D rotation and reciprocal scaling,
  chosen so the K pair's Gram matrix is diagonal and |Q pairs| = |K pair|. Skipped with
  per-head q/k norms (Qwen3), which break this symmetry.
- Query heads sorted within their KV group, and KV groups sorted, by |O_j V_h|_F.
`neox` layout: MLP neurons sorted by |dense_h_to_4h row| only (GELU has no scale gauge).

Untreated: the residual-stream rotation that appears once norms are folded (needs untied
embeddings and touches every tensor), and gauges of architectures not listed.

Peak memory: the tensors of one decoder layer as float64, plus their encoded copy.
"""

from __future__ import annotations

import re

import numpy as np

from llmscan.safetensors_io import Checkpoint
from llmscan.watermark.blind_func.arch import Layout

RMS_NORM_TYPES = {"llama", "mistral", "qwen2", "qwen3", "smollm3"}
_LAYER = re.compile(r"^(model|gpt_neox)\.layers\.(\d+)\.")


def _sym_sqrt(a: np.ndarray, inverse: bool = False) -> np.ndarray:
    w, u = np.linalg.eigh((a + a.T) / 2)
    w = np.clip(w, 1e-300, None)
    return (u * (w ** (-0.5 if inverse else 0.5))) @ u.T


def balance_vo(vb: np.ndarray, os_: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Canonical (V, O) for one KV head. vb: D x (hidden [+1 bias]); os_: hidden x D per query head."""
    a = vb @ vb.T
    b = sum(o.T @ o for o in os_)
    if min(np.linalg.eigvalsh(a)[0], np.linalg.eigvalsh(b)[0]) <= 1e-12 * max(np.trace(a), np.trace(b)):
        return vb, os_  # degenerate head: leave it
    ah, ahi = _sym_sqrt(a), _sym_sqrt(a, inverse=True)
    p = ahi @ _sym_sqrt(ah @ b @ ah) @ ahi
    m, mi = _sym_sqrt(p), _sym_sqrt(p, inverse=True)
    v2 = m @ vb
    o2 = [o @ mi for o in os_]
    w, u = np.linalg.eigh(v2 @ v2.T)
    u = u[:, ::-1]
    v3 = u.T @ v2
    o3 = [o @ u for o in o2]
    sign = np.where(v3.sum(1) < 0, -1.0, 1.0)
    return v3 * sign[:, None], [o * sign[None, :] for o in o3]


def balance_qk_pair(kp: np.ndarray, qps: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
    """kp: 2 x (hidden [+1]); qps: 2 x (hidden [+1]) per query head. Rotation + reciprocal scale."""
    g = kp @ kp.T
    w, u = np.linalg.eigh(g)
    r = u[:, ::-1].T
    if np.linalg.det(r) < 0:
        r[1] *= -1
    if (r @ kp)[0].sum() < 0:
        r = -r
    k2 = r @ kp
    q2 = [r @ q for q in qps]
    nk = np.linalg.norm(k2)
    nq = np.sqrt(sum(np.linalg.norm(q) ** 2 for q in q2))
    if nk == 0 or nq == 0:
        return kp, qps
    s = np.sqrt(nk / nq)
    return k2 / s, [q * s for q in q2]


def canonical_llama_layer(t: dict[str, np.ndarray], lay: Layout, fold_norms: bool) -> dict[str, np.ndarray]:
    """t: short name -> float64 array for one layer (e.g. 'mlp.up_proj.weight'). Returns changed tensors."""
    t = {k: v.copy() for k, v in t.items()}
    a = "self_attn."
    fold = fold_norms and lay.config.get("model_type") in RMS_NORM_TYPES
    if fold and "input_layernorm.weight" in t:
        g = t["input_layernorm.weight"]
        for p in ("q", "k", "v"):
            if f"{a}{p}_proj.weight" in t:
                t[f"{a}{p}_proj.weight"] *= g[None, :]
        t["input_layernorm.weight"] = np.ones_like(g)
    if fold and "post_attention_layernorm.weight" in t:
        g = t["post_attention_layernorm.weight"]
        t["mlp.gate_proj.weight"] *= g[None, :]
        t["mlp.up_proj.weight"] *= g[None, :]
        t["post_attention_layernorm.weight"] = np.ones_like(g)

    up, gate, down = t["mlp.up_proj.weight"], t["mlp.gate_proj.weight"], t["mlp.down_proj.weight"]
    nu, nd = np.linalg.norm(up, axis=1), np.linalg.norm(down, axis=0)
    k = np.sqrt(np.where(nu > 0, nd / np.where(nu > 0, nu, 1), 1.0))
    k = np.where((nu > 0) & (nd > 0), k, 1.0)
    up *= k[:, None]
    down /= k[None, :]
    order = np.argsort(-np.linalg.norm(gate, axis=1), kind="stable")
    t["mlp.up_proj.weight"], t["mlp.gate_proj.weight"], t["mlp.down_proj.weight"] = up[order], gate[order], down[:, order]

    if lay.heads and f"{a}q_proj.weight" in t:
        H, KV, D = lay.heads, lay.kv_heads, lay.head_dim
        G = H // KV
        Q, K, V, O = (t[f"{a}{p}_proj.weight"] for p in "qkvo")
        bias = {p: t.get(f"{a}{p}_proj.bias") for p in "qkv"}

        def withb(w, b):
            return w if b is None else np.concatenate([w, b[:, None]], 1)

        Qb, Kb, Vb = withb(Q, bias["q"]), withb(K, bias["k"]), withb(V, bias["v"])
        hs = lambda h: slice(h * D, (h + 1) * D)
        for h in range(KV):
            js = range(h * G, (h + 1) * G)
            v3, o3 = balance_vo(Vb[hs(h)], [O[:, hs(j)] for j in js])
            Vb[hs(h)] = v3
            for j, o in zip(js, o3):
                O[:, hs(j)] = o
            if not lay.qk_norm:
                for i in range(D // 2):
                    rows = [h * D + i, h * D + i + D // 2]
                    kp, qps = balance_qk_pair(Kb[rows], [Qb[[j * D + i, j * D + i + D // 2]] for j in js])
                    Kb[rows] = kp
                    for j, q in zip(js, qps):
                        Qb[[j * D + i, j * D + i + D // 2]] = q
        # permutations: query heads within a group, then groups, by |O_j V_h|_F (gauge-invariant)
        key = np.array([np.linalg.norm(O[:, hs(j)] @ Vb[hs(j // G), :V.shape[1]]) for j in range(H)])
        within = [sorted(range(h * G, (h + 1) * G), key=lambda j: -key[j]) for h in range(KV)]
        groups = sorted(range(KV), key=lambda h: -sum(key[j] for j in within[h]))
        qorder = [j for h in groups for j in within[h]]
        qrows = np.concatenate([np.arange(j * D, (j + 1) * D) for j in qorder])
        kvrows = np.concatenate([np.arange(h * D, (h + 1) * D) for h in groups])
        Qb, Kb, Vb, O = Qb[qrows], Kb[kvrows], Vb[kvrows], O[:, qrows]
        cols = Q.shape[1]
        t[f"{a}q_proj.weight"], t[f"{a}k_proj.weight"], t[f"{a}v_proj.weight"] = Qb[:, :cols], Kb[:, :cols], Vb[:, :cols]
        t[f"{a}o_proj.weight"] = O
        for p, arr in (("q", Qb), ("k", Kb), ("v", Vb)):
            if bias[p] is not None:
                t[f"{a}{p}_proj.bias"] = arr[:, cols]
    return t


def canonical_neox_layer(t: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    w, b, o = t["mlp.dense_h_to_4h.weight"], t.get("mlp.dense_h_to_4h.bias"), t["mlp.dense_4h_to_h.weight"]
    key = np.linalg.norm(w, axis=1) if b is None else np.sqrt(np.linalg.norm(w, axis=1) ** 2 + b ** 2)
    order = np.argsort(-key, kind="stable")
    out = dict(t)
    out["mlp.dense_h_to_4h.weight"], out["mlp.dense_4h_to_h.weight"] = w[order], o[:, order]
    if b is not None:
        out["mlp.dense_h_to_4h.bias"] = b[order]
    return out


LLAMA_PARTS = ("input_layernorm.weight", "post_attention_layernorm.weight", "mlp.gate_proj.weight",
               "mlp.up_proj.weight", "mlp.down_proj.weight") + tuple(
    f"self_attn.{p}_proj.{w}" for p in "qkvo" for w in ("weight", "bias"))
NEOX_PARTS = ("mlp.dense_h_to_4h.weight", "mlp.dense_h_to_4h.bias", "mlp.dense_4h_to_h.weight")


class CanonicalEdit:
    """An `llmscan.io` edit: computes each layer's canonical tensors once and hands them out."""

    def __init__(self, ckpt: Checkpoint, lay: Layout, fold_norms: bool = True):
        self.lay, self.fold = lay, fold_norms
        self.parts = LLAMA_PARTS if lay.kind == "llama" else NEOX_PARTS
        self.cache: dict[int, dict[str, np.ndarray]] = {}
        self.layers_done: list[int] = []

    def _compute(self, layer: int, ckpt: Checkpoint) -> dict[str, np.ndarray]:
        prefix = self.lay.name(layer, "")
        t = {p: ckpt.to_float64(prefix + p) for p in self.parts if prefix + p in ckpt.tensors}
        new = canonical_llama_layer(t, self.lay, self.fold) if self.lay.kind == "llama" else canonical_neox_layer(t)
        self.layers_done.append(layer)
        return {prefix + p: v for p, v in new.items()}

    def __call__(self, name, info, ckpt):
        m = _LAYER.match(name)
        if not m or int(m.group(2)) not in self.lay.layers or name[m.end():] not in self.parts:
            return None
        layer = int(m.group(2))
        if layer not in self.cache:
            self.cache[layer] = self._compute(layer, ckpt)
        out = self.cache[layer].pop(name, None)
        if not self.cache[layer]:
            del self.cache[layer]
        return out
