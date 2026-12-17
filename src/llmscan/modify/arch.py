"""Find a transformer's attention and MLP matrices from tensor names and `config.json`.

Two layouts are recognised: Llama-style (`self_attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj`;
Llama, Qwen, SmolLM2, Mistral, TinyLlama, Gemma) and GPT-NeoX (`attention.query_key_value`,
`attention.dense`, `mlp.dense_h_to_4h`, `mlp.dense_4h_to_h`; Pythia). All matrices are stored
[out, in], so a tensor name without `.weight` is also the torch module path.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from llmscan import ops
from llmscan.safetensors_io import Checkpoint

_PARTS = {
    "llama": {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
              "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"},
    "neox": {"qkv": "attention.query_key_value", "o": "attention.dense",
             "up": "mlp.dense_h_to_4h", "down": "mlp.dense_4h_to_h"},
}
_ANCHOR = {"llama": r"^(.*layers\.)(\d+)\.self_attn\.o_proj\.weight$", "neox": r"^(.*layers\.)(\d+)\.attention\.dense\.weight$"}


@dataclass(frozen=True)
class Arch:
    family: str
    prefix: str  # e.g. "model.layers."
    layers: int
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    mlp: int
    embed: str | None  # input embedding tensor
    unembed: str | None  # output head tensor, None when tied to the embedding or absent
    tied: bool

    def module(self, layer: int, part: str) -> str:
        try:
            return f"{self.prefix}{layer}.{_PARTS[self.family][part]}"
        except KeyError:
            raise ops.OperationError(f"{self.family} models have no separate {part} matrix") from None

    def weight(self, layer: int, part: str) -> str:
        return self.module(layer, part) + ".weight"

    def bias(self, layer: int, part: str) -> str:
        return self.module(layer, part) + ".bias"

    def group(self, head: int) -> int:
        """The key/value head that query head `head` reads (grouped-query attention)."""
        return head // (self.heads // self.kv_heads)

    def check_layer(self, layer: int) -> int:
        if not 0 <= layer < self.layers:
            raise ops.OperationError(f"layer {layer} is outside 0..{self.layers - 1}")
        return layer

    def describe(self) -> dict:
        return {k: getattr(self, k) for k in ("family", "layers", "hidden", "heads", "kv_heads", "head_dim", "mlp", "tied")}


def detect(ckpt: Checkpoint, heads: int | None = None) -> Arch:
    """Peak memory: none beyond the already-parsed header."""
    for family, pattern in _ANCHOR.items():
        hits = [m for m in (re.match(pattern, n) for n in ckpt.tensors) if m]
        if hits:
            break
    else:
        raise ops.OperationError("unrecognised layout: expected Llama-style (self_attn.o_proj) or GPT-NeoX (attention.dense) tensor names")
    prefix = min((m.group(1) for m in hits), key=len)
    layers = 1 + max(int(m.group(2)) for m in hits if m.group(1) == prefix)
    parts = _PARTS[family]
    hidden = ckpt.tensors[f"{prefix}0.{parts['o']}.weight"].shape[0]
    mlp = ckpt.tensors[f"{prefix}0.{parts['up']}.weight"].shape[0]
    root = ckpt.path if ckpt.path.is_dir() else ckpt.path.parent
    try:
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        config = {**(config.get("text_config") or {}), **config}
    except (OSError, ValueError):
        config = {}
    heads = heads or config.get("num_attention_heads")
    if not isinstance(heads, int) or heads < 1 or hidden % heads:
        raise ops.OperationError(f"cannot tell the number of attention heads (hidden size {hidden}); pass heads=N or keep config.json beside the weights")
    head_dim = config.get("head_dim") if isinstance(config.get("head_dim"), int) else hidden // heads
    if family == "llama":
        q, k = (ckpt.tensors[f"{prefix}0.{parts[x]}.weight"].shape[0] for x in "qk")
        if q != heads * head_dim or k % head_dim or heads % (k // head_dim):
            raise ops.OperationError(f"q_proj/k_proj row counts {q}/{k} do not fit {heads} heads of width {head_dim}")
        kv_heads = k // head_dim
    else:
        kv_heads = heads
    stem = prefix[:-len("layers.")]
    embed = next((n for n in (stem + "embed_tokens.weight", stem + "embed_in.weight") if n in ckpt.tensors), None)
    unembed = next((n for n in ("lm_head.weight", "embed_out.weight") if n in ckpt.tensors), None)
    return Arch(family, prefix, layers, hidden, heads, kv_heads, head_dim, mlp, embed, unembed, unembed is None)


def vocabulary(path: Path) -> dict[int, str] | None:
    """Token id -> raw vocabulary string from a `tokenizer.json` beside the weights, if there is one."""
    root = path if path.is_dir() else path.parent
    try:
        t = json.loads((root / "tokenizer.json").read_text(encoding="utf-8"))
        vocab = t["model"]["vocab"]
        out = {int(i): s for s, i in vocab.items()} if isinstance(vocab, dict) else {i: v[0] for i, v in enumerate(vocab)}
        out.update({int(a["id"]): a["content"] for a in t.get("added_tokens", [])})
        return out
    except (OSError, ValueError, KeyError, TypeError):
        return None
