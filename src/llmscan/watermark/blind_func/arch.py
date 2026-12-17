"""Find the repeated units of a decoder checkpoint (layers, MLP neurons, heads) from tensor names and config.json.

Supported layouts:
- `llama`: Llama, Mistral, Qwen2/Qwen3, SmolLM, TinyLlama, OLMo-style names
  (`model.layers.N.self_attn.{q,k,v,o}_proj`, `model.layers.N.mlp.{gate,up,down}_proj`).
- `neox`: GPT-NeoX / Pythia (`gpt_neox.layers.N.mlp.dense_h_to_4h` ...); MLP only, GELU, so it has
  a permutation gauge but no scale gauge.
Anything else is reported as unsupported, never guessed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from llmscan.safetensors_io import Checkpoint


@dataclass
class Layout:
    kind: str  # "llama" | "neox"
    layers: list[int]
    config: dict = field(default_factory=dict)
    heads: int | None = None
    kv_heads: int | None = None
    head_dim: int | None = None
    qk_norm: bool = False
    tied: bool = False

    def name(self, layer: int, part: str) -> str:
        if self.kind == "llama":
            return f"model.layers.{layer}.{part}"
        return f"gpt_neox.layers.{layer}.{part}"

    def mlp(self, layer: int) -> dict[str, str]:
        if self.kind == "llama":
            return {k: self.name(layer, f"mlp.{k}_proj.weight") for k in ("gate", "up", "down")}
        return {"in": self.name(layer, "mlp.dense_h_to_4h.weight"), "in_bias": self.name(layer, "mlp.dense_h_to_4h.bias"),
                "out": self.name(layer, "mlp.dense_4h_to_h.weight")}

    @property
    def gated(self) -> bool:
        return self.kind == "llama"


def config_of(path: Path) -> dict:
    p = path if path.is_dir() else path.parent
    try:
        return json.loads((p / "config.json").read_text())
    except (OSError, ValueError):
        return {}


def layout(ckpt: Checkpoint) -> Layout | None:
    names = ckpt.tensors
    cfg = config_of(Path(ckpt.path))
    tc = cfg.get("text_config", cfg)
    llama = sorted({int(m.group(1)) for n in names if (m := re.match(r"model\.layers\.(\d+)\.mlp\.up_proj\.weight$", n))})
    if llama and all(f"model.layers.{i}.mlp.{k}_proj.weight" in names for i in llama for k in ("gate", "down")):
        lay = Layout("llama", llama, cfg)
        h, kv = tc.get("num_attention_heads"), tc.get("num_key_value_heads") or tc.get("num_attention_heads")
        q = names.get(f"model.layers.{llama[0]}.self_attn.q_proj.weight")
        if h and q is not None:
            lay.heads, lay.kv_heads = int(h), int(kv)
            lay.head_dim = int(tc.get("head_dim") or q.shape[0] // int(h))
            if lay.head_dim * lay.heads != q.shape[0]:
                lay.heads = None  # config disagrees with the tensors: do not guess head boundaries
        lay.qk_norm = f"model.layers.{llama[0]}.self_attn.q_norm.weight" in names
        lay.tied = bool(tc.get("tie_word_embeddings", cfg.get("tie_word_embeddings", False))) or "lm_head.weight" not in names
        return lay
    neox = sorted({int(m.group(1)) for n in names if (m := re.match(r"gpt_neox\.layers\.(\d+)\.mlp\.dense_h_to_4h\.weight$", n))})
    if neox:
        return Layout("neox", neox, cfg, tied=False)
    return None
