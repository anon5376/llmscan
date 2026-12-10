"""Where the residual stream is read and written in a decoder-only transformer.

Recognised by module names, so one code path serves Llama-style models (Llama, Qwen, SmolLM,
Mistral, Gemma, Phi-3), GPT-NeoX (Pythia) and GPT-2. `names.py` holds the same suffixes without
torch, so weight edits can find the matching tensors in a checkpoint that is never loaded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from llmscan.runtime.names import ATTN_OUT, FINAL_NORM, MLP_OUT


@dataclass
class Arch:
    blocks: list[str]  # module name of every decoder block
    attn_out: list[str]  # per block: the projection that writes attention output to the residual stream
    mlp_out: list[str]  # per block: the projection that writes MLP output; its input is the MLP "neurons"
    embed: str
    pos_embed: str | None
    final_norm: str | None
    n_layers: int
    d_model: int
    d_mlp: int
    n_heads: int
    head_dim: int
    conv1d: bool  # GPT-2 stores projections as [in, out]
    tied: bool  # the unembedding shares the embedding matrix
    weight_bytes: int

    def describe(self) -> dict:
        return {k: getattr(self, k) for k in ("n_layers", "d_model", "d_mlp", "n_heads", "head_dim", "tied",
                                              "weight_bytes", "embed", "pos_embed", "final_norm")} | {
            "block": self.blocks[0].rsplit(".", 1)[0] + ".{layer}",
            "attn_out": self.attn_out[0].replace(self.blocks[0], "{block}"),
            "mlp_out": self.mlp_out[0].replace(self.blocks[0], "{block}")}


def detect(model: Any) -> Arch:
    import torch

    names = dict(model.named_modules())
    found = None
    for name, mod in names.items():
        if isinstance(mod, torch.nn.ModuleList) and len(mod):
            attn = next((s for s in ATTN_OUT if f"{name}.0.{s}" in names), None)
            mlp = next((s for s in MLP_OUT if f"{name}.0.{s}" in names), None)
            if attn and mlp and (found is None or len(mod) > found[1]):
                found = (name, len(mod), attn, mlp)
    if found is None:
        raise ValueError("unrecognised architecture: no decoder blocks with a known attention and MLP output projection")
    base, n, attn, mlp = found
    module_name = {id(m): k for k, m in names.items()}
    emb = model.get_input_embeddings()
    out = model.get_output_embeddings()
    parent = base.rsplit(".", 1)[0] if "." in base else ""
    join = lambda s: f"{parent}.{s}" if parent else s
    mlp0 = names[f"{base}.0.{mlp}"]
    conv1d = type(mlp0).__name__ == "Conv1D"
    d_model, d_mlp = (mlp0.weight.shape[1], mlp0.weight.shape[0]) if conv1d else mlp0.weight.shape
    cfg = model.config
    heads = getattr(cfg, "num_attention_heads", None) or getattr(cfg, "n_head")
    return Arch(
        blocks=[f"{base}.{i}" for i in range(n)],
        attn_out=[f"{base}.{i}.{attn}" for i in range(n)],
        mlp_out=[f"{base}.{i}.{mlp}" for i in range(n)],
        embed=module_name[id(emb)],
        pos_embed=join("wpe") if join("wpe") in names else None,
        final_norm=next((join(s) for s in FINAL_NORM if join(s) in names), None),
        n_layers=n, d_model=int(d_model), d_mlp=int(d_mlp), n_heads=int(heads), head_dim=int(d_model) // int(heads),
        conv1d=conv1d, tied=out is not None and out.weight is emb.weight,
        weight_bytes=sum(p.numel() * p.element_size() for p in model.parameters()),
    )
