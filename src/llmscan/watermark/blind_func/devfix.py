"""Development fixtures for Team D2: watermark embedders with their own verifiers (research only).

These are *our* fixtures, built to develop and stress the blind methods. They are not the sealed
evaluation set, and a method tuned on them proves nothing about unseen schemes. Each embedder
returns an `llmscan.io` edit plus a `Truth` record (what was changed, the key, the bits); each
verifier reads a suspect checkpoint with the owner's knowledge (key, and the issued or clean
weights where the scheme needs them) and returns the decoded bits.

Schemes:
- `perm`   (invented here, gauge channel): bits as swaps of keyed MLP neuron pairs.
- `scale`  (invented here, gauge channel): bits as up/down rescaling exp(+/-eps) of keyed neurons.
- `uchida` (Uchida et al. 2017, applied post hoc): sign(X vec(W)) = bits, minimal-norm edit.
- `spread` (Cox et al. 1997 style spread spectrum): W += alpha * std(W) * keyed +/-1 pattern.
- `inert`  (invented here, inert channel): bits written into unreachable token rows.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np

from llmscan.safetensors_io import Checkpoint
from llmscan.watermark.blind_func.arch import Layout


@dataclass
class Truth:
    scheme: str
    key: int
    bits: list[int]
    params: dict = field(default_factory=dict)
    tensors: list[str] = field(default_factory=list)


def _rng(key: int, *salt) -> np.random.Generator:
    return np.random.default_rng([key, *[zlib.crc32(s.encode()) if isinstance(s, str) else s for s in salt]])


def _bits(key: int, m: int) -> list[int]:
    return [int(b) for b in _rng(key, 99).integers(0, 2, m)]


class _MapEdit:
    def __init__(self, new: dict[str, np.ndarray]):
        self.new = new

    def __call__(self, name, info, ckpt):
        return self.new.get(name)


# ---- gauge channel: permutation -------------------------------------------------------------

def perm_pairs(lay: Layout, ckpt: Checkpoint, key: int, m: int, layers: list[int]):
    inter = ckpt.tensors[lay.mlp(layers[0])["up"]].shape[0]
    pairs = []
    per = int(np.ceil(m / len(layers)))
    for L in layers:
        idx = _rng(key, "perm", L).permutation(inter)[: 2 * per]
        pairs += [(L, int(idx[2 * k]), int(idx[2 * k + 1])) for k in range(per)]
    return pairs[:m]


def embed_perm(ckpt: Checkpoint, lay: Layout, key: int, m: int = 64, layers: list[int] | None = None, bits=None):
    layers = layers or lay.layers[:: max(1, len(lay.layers) // 4)][:4]
    bits = bits if bits is not None else _bits(key, m)
    pairs = perm_pairs(lay, ckpt, key, m, layers)
    new = {}
    for L in layers:
        names = lay.mlp(L)
        order = np.arange(ckpt.tensors[names["up"]].shape[0])
        for (l2, a, b), bit in zip(pairs, bits):
            if l2 == L and bit:
                order[a], order[b] = order[b], order[a]
        g, u, d = (ckpt.to_float64(names[k]) for k in ("gate", "up", "down"))
        new[names["gate"]], new[names["up"]], new[names["down"]] = g[order], u[order], d[:, order]
    return _MapEdit(new), Truth("perm", key, bits, {"layers": layers, "m": m}, sorted(new))


def match_neurons(ref_gate: np.ndarray, sus_gate: np.ndarray) -> np.ndarray:
    """perm such that sus_gate[perm[i]] ~ ref_gate[i]; gate rows carry no scale gauge."""
    a = ref_gate / np.linalg.norm(ref_gate, axis=1, keepdims=True)
    b = sus_gate / np.linalg.norm(sus_gate, axis=1, keepdims=True)
    perm = np.empty(len(a), int)
    for s in range(0, len(a), 2048):
        perm[s:s + 2048] = np.argmax(a[s:s + 2048] @ b.T, axis=1)
    return perm


def verify_perm(sus: Checkpoint, ref: Checkpoint, lay: Layout, truth: Truth, ref_lay: Layout | None = None) -> list[int]:
    """ref = the clean weights the owner holds. Bit = whether the keyed pair appears swapped."""
    pairs = perm_pairs(ref_lay or lay, ref, truth.key, truth.params["m"], truth.params["layers"])
    out = []
    cache = {}
    for (L, a, b) in pairs:
        if L not in cache:
            cache[L] = match_neurons(ref.to_float32(lay.mlp(L)["gate"]), sus.to_float32(lay.mlp(L)["gate"]))
        perm = cache[L]
        out.append(int((perm[a] - perm[b]) * (a - b) < 0))
    return out


# ---- gauge channel: up/down scale -------------------------------------------------------------

def scale_sets(lay: Layout, ckpt: Checkpoint, key: int, m: int, rep: int, layers: list[int]):
    inter = ckpt.tensors[lay.mlp(layers[0])["up"]].shape[0]
    sets = []
    per = int(np.ceil(m / len(layers)))
    for L in layers:
        idx = _rng(key, "scale", L).permutation(inter)[: per * rep]
        sets += [(L, idx[k * rep:(k + 1) * rep]) for k in range(per)]
    return sets[:m]


def embed_scale(ckpt: Checkpoint, lay: Layout, key: int, eps: float, m: int = 64, rep: int = 8,
                layers: list[int] | None = None, bits=None):
    layers = layers or lay.layers[:: max(1, len(lay.layers) // 4)][:4]
    bits = bits if bits is not None else _bits(key, m)
    sets = scale_sets(lay, ckpt, key, m, rep, layers)
    new = {}
    for L in layers:
        names = lay.mlp(L)
        u, d = ckpt.to_float64(names["up"]), ckpt.to_float64(names["down"])
        for (l2, idx), bit in zip(sets, bits):
            if l2 == L:
                c = np.exp(eps if bit else -eps)
                u[idx] *= c
                d[:, idx] /= c
        new[names["up"]], new[names["down"]] = u, d
    return _MapEdit(new), Truth("scale", key, bits, {"layers": layers, "m": m, "rep": rep, "eps": eps}, sorted(new))


def verify_scale(sus: Checkpoint, ref: Checkpoint, lay: Layout, truth: Truth) -> list[int]:
    sets = scale_sets(lay, ref, truth.key, truth.params["m"], truth.params["rep"], truth.params["layers"])
    out, cache = [], {}
    for L, idx in sets:
        if L not in cache:
            n = lay.mlp(L)
            perm = match_neurons(ref.to_float32(n["gate"]), sus.to_float32(n["gate"]))
            r_ref = np.log(np.linalg.norm(ref.to_float64(n["up"]), axis=1))
            r_sus = np.log(np.linalg.norm(sus.to_float64(n["up"]), axis=1))[perm]
            cache[L] = r_sus - r_ref
        out.append(int(np.mean(cache[L][idx]) > 0))
    return out


# ---- Uchida-style projection (post hoc) ---------------------------------------------------------

def _uchida_X(key: int, m: int, n: int, tensor: str) -> np.ndarray:
    return _rng(key, "uchida", tensor).standard_normal((m, n), dtype=np.float32)


def embed_uchida(ckpt: Checkpoint, tensors: list[str], key: int, m: int = 64, margin: float = 1.0, bits=None):
    """margin: target |X w| in units of the projection's natural std (|w| * 1)."""
    bits = bits if bits is not None else _bits(key, m)
    s = 2 * np.array(bits) - 1
    new = {}
    per = int(np.ceil(m / len(tensors)))
    for i, name in enumerate(tensors):
        sl = s[i * per:(i + 1) * per]
        w = ckpt.to_float64(name)
        x = _uchida_X(key, len(sl), w.size, name).astype(np.float64)
        y = x @ w.ravel()
        unit = np.linalg.norm(w) # std of x.w for Gaussian x
        t = sl * np.maximum(sl * y, margin * unit)
        delta = x.T @ np.linalg.solve(x @ x.T, t - y)
        new[name] = (w.ravel() + delta).reshape(w.shape)
    return _MapEdit(new), Truth("uchida", key, bits, {"tensors": tensors, "m": m, "margin": margin}, tensors)


def verify_uchida(sus: Checkpoint, truth: Truth, align_to: Checkpoint | None = None, lay: Layout | None = None) -> list[int]:
    """Positional verifier (key only). With align_to (the issued copy) and lay, MLP tensors are first
    re-aligned to the issued neuron order and scale (the owner's defense against gauge attacks)."""
    m, tensors = truth.params["m"], truth.params["tensors"]
    per = int(np.ceil(m / len(tensors)))
    out = []
    for name in tensors:
        w = sus.to_float64(name)
        if align_to is not None and lay is not None and ".mlp." in name:
            w = _align_mlp(sus, align_to, lay, name)
        x = _uchida_X(truth.key, min(per, m - len(out)), w.size, name).astype(np.float64)
        out += [int(v > 0) for v in x @ w.ravel()]
    return out


def _align_mlp(sus: Checkpoint, ref: Checkpoint, lay: Layout, name: str) -> np.ndarray:
    L = int(name.split(".layers.")[1].split(".")[0])
    n = lay.mlp(L)
    perm = match_neurons(ref.to_float32(n["gate"]), sus.to_float32(n["gate"]))
    w = sus.to_float64(name)
    if name == n["down"]:
        w = w[:, perm]
        scale = np.linalg.norm(ref.to_float64(n["down"]), axis=0) / np.linalg.norm(w, axis=0)
        return w * scale[None, :]
    w = w[perm]
    if name == n["up"]:
        w = w * (np.linalg.norm(ref.to_float64(n["up"]), axis=1) / np.linalg.norm(w, axis=1))[:, None]
    return w


# ---- spread spectrum ----------------------------------------------------------------------------

def _pattern(key: int, name: str, shape) -> np.ndarray:
    return np.where(_rng(key, "spread", name).random(shape) < 0.5, -1.0, 1.0)


def embed_spread(ckpt: Checkpoint, tensors: list[str], key: int, alpha: float):
    new = {}
    for name in tensors:
        w = ckpt.to_float64(name)
        new[name] = w + alpha * w.std() * _pattern(key, name, w.shape)
    return _MapEdit(new), Truth("spread", key, [1], {"tensors": tensors, "alpha": alpha}, tensors)


def verify_spread(sus: Checkpoint, clean: Checkpoint, truth: Truth, lay: Layout | None = None, align: bool = False) -> float:
    """Owner's non-blind detector: z-score of <W_sus - W_clean, pattern>. z > 4 means detected."""
    num = den = 0.0
    for name in truth.params["tensors"]:
        w = _align_mlp(sus, clean, lay, name) if (align and lay is not None and ".mlp." in name) else sus.to_float64(name)
        d = w - clean.to_float64(name)
        p = _pattern(truth.key, name, d.shape)
        num += float((d * p).sum())
        den += float((d ** 2).sum())
    return num / np.sqrt(den) if den > 0 else 0.0


# ---- inert channel: unreachable token rows ------------------------------------------------------

def embed_inert(ckpt: Checkpoint, reachable: int, key: int, m: int = 64, rows: int = 8, beta: float = 0.5,
                name: str = "model.embed_tokens.weight", bits=None):
    """Write m bits into `rows` unreachable rows: row = centroid + beta*|centroid|*pattern, renormalized."""
    bits = bits if bits is not None else _bits(key, m)
    e = ckpt.to_float64(name)
    pool = np.arange(reachable, e.shape[0])
    chosen = np.sort(_rng(key, "inert").choice(pool, rows, replace=False))
    cen = np.median(e[pool], axis=0)
    per = int(np.ceil(m / rows))
    s = 2 * np.array(bits) - 1
    for i, r in enumerate(chosen):
        p = _rng(key, "inert-pattern", int(r)).standard_normal((per, e.shape[1]))
        v = (s[i * per:(i + 1) * per, None] * p).sum(0) if len(s[i * per:(i + 1) * per]) else np.zeros(e.shape[1])
        row = cen + beta * np.linalg.norm(cen) * v / np.linalg.norm(v)
        e[r] = row * np.linalg.norm(cen) / np.linalg.norm(row)
    return _MapEdit({name: e}), Truth("inert", key, bits, {"rows": [int(r) for r in chosen], "m": m, "name": name,
                                                          "reachable": reachable}, [name])


def verify_inert(sus: Checkpoint, truth: Truth) -> list[int]:
    e = sus.to_float64(truth.params["name"])
    pool = np.arange(truth.params["reachable"], e.shape[0])
    cen = np.median(e[pool], axis=0)
    rows, m = truth.params["rows"], truth.params["m"]
    per = int(np.ceil(m / len(rows)))
    out = []
    for i, r in enumerate(rows):
        k = min(per, m - len(out))
        p = _rng(truth.key, "inert-pattern", int(r)).standard_normal((per, e.shape[1]))[:k]
        out += [int(v > 0) for v in p @ (e[r] - cen)]
    return out


def ber(a: list[int], b: list[int]) -> float:
    return float(np.mean(np.array(a) != np.array(b)))
