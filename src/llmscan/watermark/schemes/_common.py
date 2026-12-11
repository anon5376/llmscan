"""Shared pieces of the baseline schemes: keyed randomness, payloads, storage rounding, tests."""

from __future__ import annotations

import hashlib
import hmac
import math
import re

import numpy as np

from llmscan import ops
from llmscan.checkpoint import open_checkpoint
from llmscan.io import encode
from llmscan.safetensors_io import FLOAT_DTYPES, CheckpointError
from llmscan.watermark import Evidence

ALPHA = 1e-6  # a verifier reports watermark evidence below this p-value


def open_model(path):
    try:
        return open_checkpoint(path)
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None


def keyed_rng(key: str, *labels) -> np.random.Generator:
    digest = hashlib.sha256("\x1f".join([key, *map(str, labels)]).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], "little"))


def key_id(key: str) -> str:
    """A short public identifier of a key, safe to store in a manifest."""
    return hashlib.sha256(b"llmscan-key-id\x1f" + key.encode()).hexdigest()[:16]


def payload_bits(key: str, message: str, n: int) -> np.ndarray:
    """`n` bits of HMAC-SHA256(key, message) in counter mode, as 0/1 uint8."""
    out = b""
    counter = 0
    while len(out) * 8 < n:
        out += hmac.new(key.encode(), f"{message}\x1f{counter}".encode(), hashlib.sha256).digest()
        counter += 1
    return np.unpackbits(np.frombuffer(out, np.uint8))[:n].copy()


def stored(values: np.ndarray, dtype: str) -> np.ndarray:
    """`values` as float32 after a round trip through the checkpoint's storage dtype."""
    raw = encode(np.asarray(values, np.float32), dtype)
    if dtype == "BF16":
        return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4").reshape(values.shape).copy()
    return np.frombuffer(raw, FLOAT_DTYPES[dtype]).astype(np.float32).reshape(values.shape)


def binom_log10_tail(k: int, n: int, p: float = 0.5) -> float:
    """log10 P[Binomial(n, p) >= k], summed in log space so tiny tails do not underflow."""
    if k <= 0:
        return 0.0
    if k > n:
        return -math.inf
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
            + i * math.log(p) + (n - i) * math.log1p(-p) for i in range(k, n + 1)]
    top = max(logs)
    return min(0.0, (top + math.log(sum(math.exp(v - top) for v in logs))) / math.log(10))


def binom_tail(k: int, n: int, p: float = 0.5) -> float:
    """P[Binomial(n, p) >= k]; 0.0 when below the float range (use `binom_log10_tail` then)."""
    lp = binom_log10_tail(k, n, p)
    return 10.0 ** lp if lp > -323 else 0.0


def match_result(method: str, matched: int, total: int, chance: float, localization: dict[str, float],
                 assumptions: list[str], unit: str = "bits") -> dict:
    """The common verifier result: counts, a binomial p-value against a random key, and Evidence."""
    log10_p = binom_log10_tail(matched, total, chance) if total else 0.0
    p = 10.0 ** log10_p if log10_p > -323 else 0.0
    rate = matched / total if total else 0.0
    ev = Evidence(
        method=f"schemes.{method}", version="1",
        verdict="watermark-evidence" if p < ALPHA else "no-evidence",
        score=-log10_p, p_value=p, localization=localization,
        findings=[f"{matched} of {total} payload {unit} match (chance rate {chance:.4g})"],
        alternatives=["no payload was embedded with this key", "the payload was removed or the weights were re-indexed"],
        assumptions=["the verifier holds the embedding key", *assumptions],
    )
    return {"matched": matched, "total": total, "match_rate": rate, "error_rate": 1.0 - rate, "p_value": p,
            "log10_p_value": log10_p, "evidence": ev.to_dict()}


_FFN = (
    # (rows pattern: hidden dim is axis 0, columns pattern: hidden dim is axis 1)
    (re.compile(r"^(.*layers\.\d+\.mlp\.)(gate_proj|up_proj)\.weight$"), re.compile(r"^(.*layers\.\d+\.mlp\.)down_proj\.weight$")),
    (re.compile(r"^(.*layers\.\d+\.mlp\.)dense_h_to_4h\.(weight|bias)$"), re.compile(r"^(.*layers\.\d+\.mlp\.)dense_4h_to_h\.weight$")),
)


def ffn_blocks(names) -> dict[str, dict[str, list[str]]]:
    """Feed-forward blocks by prefix: tensors indexed by hidden neuron on axis 0 (`rows`) or axis 1 (`cols`).

    Recognizes Llama-style (gate_proj/up_proj/down_proj) and GPT-NeoX-style (dense_h_to_4h/dense_4h_to_h) names.
    """
    blocks: dict[str, dict[str, list[str]]] = {}
    for name in names:
        for rows, cols in _FFN:
            for kind, pat in (("rows", rows), ("cols", cols)):
                if m := pat.match(name):
                    blocks.setdefault(m.group(1), {"rows": [], "cols": []})[kind].append(name)
    return {k: v for k, v in sorted(blocks.items(), key=lambda kv: _layer_index(kv[0])) if v["rows"] and v["cols"]}


def _layer_index(prefix: str) -> int:
    return int(re.search(r"layers\.(\d+)\.", prefix).group(1))


def linear_weights(ckpt) -> list[str]:
    """2-D float weight matrices inside transformer blocks (no embeddings, norms or biases)."""
    return [n for n, t in ckpt.tensors.items()
            if len(t.shape) == 2 and t.dtype in FLOAT_DTYPES and re.search(r"layers\.\d+\.", n)]


def default_target(ckpt) -> str:
    """The FFN output matrix of the middle block: the default carrier for single-tensor schemes."""
    blocks = list(ffn_blocks(ckpt.tensors).values())
    if not blocks:
        raise ops.OperationError("no feed-forward blocks recognized; name the tensor to mark with tensor=...")
    return blocks[len(blocks) // 2]["cols"][0]


def resolve_target(ckpt, tensor: str | None) -> str:
    name = tensor or default_target(ckpt)
    if name not in ckpt.tensors:
        raise ops.OperationError(f"{name}: no such tensor")
    if ckpt.tensors[name].dtype not in FLOAT_DTYPES or len(ckpt.tensors[name].shape) < 2:
        raise ops.OperationError(f"{name}: need a floating-point tensor with at least two dimensions")
    return name


def rtn_rows(w: np.ndarray, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric round-to-nearest per output row: integer levels in [-qmax, qmax] and the row scales."""
    qmax = (1 << (bits - 1)) - 1
    scale = np.abs(w).max(axis=1, keepdims=True).astype(np.float64) / qmax
    scale[scale == 0] = 1.0
    q = np.clip(np.rint(w / scale), -qmax, qmax).astype(np.int32)
    return q, scale
