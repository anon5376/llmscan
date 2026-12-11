"""Translate tensor names between GGUF and Hugging Face for the architectures whose layout is known.

llama.cpp renames weights on conversion (`model.layers.3.self_attn.q_proj.weight` becomes
`blk.3.attn_q.weight`). Readers keep the stored names as keys so byte-level work stays faithful
to the file; `gguf_to_hf` gives the Hugging Face name of each tensor so that results, comparisons
and exports use one vocabulary. Only architectures listed in `ARCHITECTURES` are translated;
names of other architectures are left as stored.

For qwen2 and qwen3 the conversion is a pure rename. For `llama` (Llama, Mistral, TinyLlama,
SmolLM2, ...) llama.cpp also reorders the rows of every q_proj and k_proj: Hugging Face keeps
the two halves of each head's rotary pairs apart, GGUF interleaves them. `qk_row_order` gives
that permutation so values can be read or written in either layout.
"""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np

# GGUF `general.architecture` values whose tensors are a pure rename of the HF llama-style layout
ARCHITECTURES = ("llama", "qwen2", "qwen3")
# config.json `model_type` -> GGUF architecture
MODEL_TYPES = {"llama": "llama", "mistral": "llama", "qwen2": "qwen2", "qwen3": "qwen3"}

TOP = {
    "token_embd": "model.embed_tokens",
    "output_norm": "model.norm",
    "output": "lm_head",
}
BLOCK = {
    "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm",
    "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm",
    "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
}
_TOP_HF = {v: k for k, v in TOP.items()}
_BLOCK_HF = {v: k for k, v in BLOCK.items()}
_GGUF_BLOCK = re.compile(r"blk\.(\d+)\.(\w+)\.(weight|bias)")
_HF_BLOCK = re.compile(r"model\.layers\.(\d+)\.([\w.]+)\.(weight|bias)")


def gguf_name_to_hf(name: str) -> str | None:
    if m := _GGUF_BLOCK.fullmatch(name):
        part = BLOCK.get(m[2])
        return f"model.layers.{m[1]}.{part}.{m[3]}" if part else None
    stem, _, leaf = name.rpartition(".")
    return f"{TOP[stem]}.{leaf}" if stem in TOP and leaf in ("weight", "bias") else None


def hf_name_to_gguf(name: str) -> str | None:
    if m := _HF_BLOCK.fullmatch(name):
        part = _BLOCK_HF.get(m[2])
        return f"blk.{m[1]}.{part}.{m[3]}" if part else None
    stem, _, leaf = name.rpartition(".")
    return f"{_TOP_HF[stem]}.{leaf}" if stem in _TOP_HF and leaf in ("weight", "bias") else None


def gguf_to_hf(names: Iterable[str], architecture: str | None) -> dict[str, str]:
    """Stored GGUF name -> Hugging Face name, for the tensors that have one."""
    if architecture not in ARCHITECTURES:
        return {}
    return {n: hf for n in names if (hf := gguf_name_to_hf(n)) is not None}


def hf_to_gguf(names: Iterable[str], architecture: str | None) -> dict[str, str]:
    """Hugging Face name -> GGUF name, for the tensors that have one."""
    if architecture not in ARCHITECTURES:
        return {}
    return {n: g for n in names if (g := hf_name_to_gguf(n)) is not None}


def qk_row_order(rows: int, heads: int, to: str) -> np.ndarray:
    """Row permutation of a llama q_proj/k_proj weight or bias between layouts.

    With to="hf", entry i is the GGUF row that holds Hugging Face row i; with to="gguf", entry
    r is the Hugging Face row that holds GGUF row r. Mirrors `LlamaModel.permute` in
    llama.cpp's convert_hf_to_gguf.py."""
    if heads <= 0 or rows % (2 * heads):
        raise ValueError(f"{rows} rows cannot be split into {heads} heads of rotary pairs")
    half = rows // heads // 2
    # position [h, pair, side] in GGUF holds Hugging Face row [h, side, pair]
    hf_rows = np.arange(rows).reshape(heads, 2, half).swapaxes(1, 2).reshape(-1)
    if to == "gguf":
        return hf_rows
    if to != "hf":
        raise ValueError("to must be 'hf' or 'gguf'")
    inverse = np.empty(rows, dtype=np.int64)
    inverse[hf_rows] = np.arange(rows)
    return inverse


def _qk_heads(hf_name: str, heads: int | None, kv_heads: int | None) -> int | None:
    stem = hf_name.rsplit(".", 1)[0]
    if stem.endswith("self_attn.q_proj"):
        return heads
    if stem.endswith("self_attn.k_proj"):
        return kv_heads or heads
    return None


def row_orders(hf_names: dict[str, str], rows: dict[str, int], architecture: str | None,
               heads: int | None, kv_heads: int | None, to: str) -> dict[str, np.ndarray]:
    """Tensor name (a key of `hf_names`) -> row permutation into layout `to`, for the tensors
    whose rows differ between GGUF and Hugging Face. Empty unless the architecture is llama."""
    if architecture != "llama":
        return {}
    out = {}
    for name, hf in hf_names.items():
        n = _qk_heads(hf, heads, kv_heads)
        if isinstance(n, int) and n > 0 and rows[name] % (2 * n) == 0:
            out[name] = qk_row_order(rows[name], n, to)
    return out
