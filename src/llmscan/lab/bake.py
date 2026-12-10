"""Make a runtime intervention permanent, where that is exactly possible.

The same intervention specs the runtime applies as hooks are turned into weight edits and written
through `llmscan.patch.apply_edit`. Only edits that reproduce the hook exactly (up to rounding to
the stored dtype) are accepted:

- neuron zero / scale: scale that neuron's column of the MLP output projection.
- neuron set / add: needs the projection to have a bias (the constant moves into it).
- head zero / scale: scale that head's columns of the attention output projection.
- ablate: W <- (I - v v') W and b <- (I - v v') b for the attention and MLP output projections of
  the listed layers, and for the embeddings when asked and they are not tied to the unembedding.
- steer (all tokens): add scale * v to the bias of that layer's MLP output projection. A model
  without that bias (Llama, Qwen, SmolLM, Mistral, Gemma) has no weight that adds a constant to
  the residual stream, so this is refused rather than approximated.

Refused: anything limited to token positions, and patches. This module needs only numpy; the
checkpoint is read and written one tensor at a time, so the peak is about three float32 copies
of the largest edited tensor (the embedding matrix, when embeddings are ablated).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from llmscan import ops, patch
from llmscan.checkpoint import open_checkpoint
from llmscan.runtime import interventions as iv
from llmscan.runtime.names import ATTN_OUT, MLP_OUT
from llmscan.safetensors_io import CheckpointError

EMBED = ("embed_tokens.weight", "wte.weight", "embed_in.weight")
UNEMBED = ("lm_head.weight", "embed_out.weight")


@dataclass
class Layout:
    """Tensor names of the residual-stream writers in a checkpoint, found without loading it."""

    attn: list[str]
    mlp: list[str]
    embed: str | None
    pos_embed: str | None
    tied: bool
    transposed: bool  # projections stored [in, out] (GPT-2)
    d_model: int
    d_mlp: int
    n_heads: int
    names: set

    @property
    def arch(self):  # what runtime.interventions.validate needs
        return SimpleNamespace(n_layers=len(self.mlp), d_model=self.d_model, d_mlp=self.d_mlp, n_heads=self.n_heads)


def layout(ckpt, model_dir: Path) -> Layout:
    names = ckpt.tensors

    def per_layer(suffixes):
        for s in suffixes:
            rx = re.compile(r"^(.*?)(\d+)\." + re.escape(s) + r"\.weight$")
            found = {}
            for n in names:
                if mt := rx.match(n):
                    found.setdefault(mt.group(1), {})[int(mt.group(2))] = n
            for group in sorted(found.values(), key=len, reverse=True):
                if sorted(group) == list(range(len(group))):
                    return [group[i] for i in range(len(group))]
        return []

    attn, mlp = per_layer(ATTN_OUT), per_layer(MLP_OUT)
    if not attn or len(attn) != len(mlp):
        raise ops.OperationError("unrecognised architecture: cannot find the attention and MLP output projections")
    try:
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ops.OperationError(f"{model_dir} has no readable config.json") from None
    heads = cfg.get("num_attention_heads") or cfg.get("n_head")
    shape = names[mlp[0]].shape
    square = names[attn[0]].shape
    if len(shape) != 2 or len(square) != 2 or square[0] != square[1] or square[0] not in shape or not heads \
            or square[0] % heads:
        raise ops.OperationError("unrecognised architecture: unexpected projection shapes")
    d = square[0]
    find = lambda ends: next((n for n in sorted(names) for e in ends if n == e or n.endswith("." + e)), None)
    return Layout(attn, mlp, find(EMBED), find(("wpe.weight",)), find(UNEMBED) is None, shape[1] == d and shape[0] != d,
                  d, shape[0] if shape[1] == d and shape[0] != d else shape[1], int(heads), set(names))


def plan(lay: Layout, specs: list[dict]) -> dict[str, list]:
    """tensor name -> ordered list of float32 array transforms that reproduce the specs."""
    refuse = lambda why: ops.OperationError(f"cannot be written into the weights exactly: {why}")
    if not isinstance(specs, list) or not specs:
        raise ops.OperationError("interventions: expected a non-empty list")
    if any(isinstance(s, dict) and s.get("type") == "patch" for s in specs):
        raise refuse("a patch applies to one token position, and weights act on every position")
    try:
        iv.validate(lay.arch, specs)
    except ValueError as e:
        raise ops.OperationError(str(e)) from None
    seen: dict[tuple, int] = {}
    for s in specs:
        if s["type"] == "neuron":
            for n in s["neurons"]:
                seen[(s["layer"], n)] = seen.get((s["layer"], n), 0) + (1 if s.get("mode", "zero") in ("zero", "scale") else 100)
    if any(v > 100 for v in seen.values()):
        raise refuse("a neuron that is set or shifted appears in more than one intervention; combine them into one")
    # Stages follow the order in which the hooks act inside one block: inputs of a projection,
    # then constants added to its output, then projections of its output, then the block output.
    columns, consts, projections, steers = [], [], [], []

    def bias_of(weight: str, what: str) -> str:
        bias = weight[:-len("weight")] + "bias"
        if bias not in lay.names:
            raise refuse(f"{what} needs a bias on {weight[:-7]}, and this architecture has none")
        return bias

    def scale_inputs(idx, factor):  # scale input coordinates idx of a projection
        return (lambda w: _set(w, (idx, slice(None)) if lay.transposed else (slice(None), idx), factor))

    def write_of(idx, values):  # the constant output W[:, idx] @ values, as a vector [d_model]
        return (lambda w: (values @ w[idx]) if lay.transposed else (w[:, idx] @ values))

    for spec in specs:
        kind = spec["type"]
        if kind == "patch" or spec.get("positions", "all") not in ("all", None):
            raise refuse("it applies to particular token positions, and weights act on every position")
        if kind == "neuron":
            w, idx, mode = lay.mlp[spec["layer"]], spec["neurons"], spec.get("mode", "zero")
            if mode in ("zero", "scale"):
                columns.append((w, scale_inputs(idx, 0.0 if mode == "zero" else float(spec["value"]))))
            else:
                values = np.broadcast_to(np.asarray(spec.get("value", 0.0), np.float32), (len(idx),))
                consts.append((bias_of(w, f"setting a neuron to a constant"), w, write_of(idx, values)))
                if mode == "set":
                    columns.append((w, scale_inputs(idx, 0.0)))
        elif kind == "head":
            hd = lay.d_model // lay.n_heads
            idx = np.concatenate([np.arange(h * hd, (h + 1) * hd) for h in spec["heads"]])
            columns.append((lay.attn[spec["layer"]], scale_inputs(idx, 0.0 if spec.get("mode", "zero") == "zero" else float(spec.get("value", 0.0)))))
        elif kind == "steer":
            w = lay.mlp[spec["layer"]]
            vec = np.asarray(spec["vector"], np.float32) * np.float32(spec.get("scale", 1.0))
            steers.append((bias_of(w, "adding a steering vector"), lambda b, vec=vec: b + vec))
        else:
            v = np.asarray(spec["vector"], np.float64)
            u = (v / np.linalg.norm(v)).astype(np.float32)
            rows = lambda w, u=u: w - np.outer(w @ u, u)  # outputs along the last axis
            cols = lambda w, u=u: w - np.outer(u, u @ w)  # outputs along the first axis
            for layer in iv.ablate_layers(lay.arch, spec):
                for w in (lay.attn[layer], lay.mlp[layer]):
                    projections.append((w, rows if lay.transposed else cols))
                    if w[:-6] + "bias" in lay.names:
                        projections.append((w[:-6] + "bias", lambda b, u=u: b - u * (b @ u)))
            if spec.get("embeddings"):
                if lay.tied:
                    raise refuse("the embedding matrix is also the unembedding, so removing a direction from it would "
                                 "also change how logits are read; set embeddings to false")
                if lay.embed is None:
                    raise refuse("the embedding matrix was not found")
                projections.extend((n, rows) for n in (lay.embed, lay.pos_embed) if n)

    out: dict[str, list] = {}
    # Constants read the projection's original columns, so they are computed from the source weight.
    pending = [(bias, weight, fn) for bias, weight, fn in consts]
    for name, fn in columns:
        out.setdefault(name, []).append(fn)
    for bias, weight, fn in pending:
        out.setdefault(bias, []).append(("from", weight, fn))
    for name, fn in projections + steers:
        out.setdefault(name, []).append(fn)
    return out


def _set(w: np.ndarray, index, factor: float) -> np.ndarray:
    w[index] = w[index] * np.float32(factor)
    return w


def bake(model: str | Path, specs: list[dict], out: str | Path | None, dry_run: bool, job: ops.Job, recipe: dict) -> dict:
    model = Path(model)
    if not model.is_dir():
        raise ops.OperationError(f"{model} is not a model directory")
    try:
        with open_checkpoint(model) as ckpt:
            lay = layout(ckpt, model)
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None
    todo = plan(lay, specs)

    def edit(name, info, ckpt):
        if name not in todo:
            return None
        w = ckpt.to_float32(name).copy()
        for step in todo[name]:
            if isinstance(step, tuple):
                w = w + step[2](ckpt.to_float32(step[1])).astype(np.float32)
            else:
                w = step(w)
        return w

    result = patch.apply_edit(model, out, edit, recipe, dry_run=dry_run, job=job)
    result["tensors_edited"] = len(todo)
    return result


def verify(p: dict, original: str, baked: str, specs: list[dict], prompts: list[dict], job: ops.Job) -> dict:
    """Run the original model with the hooks and the written model without; compare logits."""
    from llmscan.lab import common as c

    rows, logits = [], []
    m = c.get_model(p)
    for item in prompts:
        try:
            logits.append((m.trace(item["prompt"], interventions=specs, resid=False).logits,
                           m.trace(item["prompt"], resid=False).logits))
        except ValueError as e:
            raise c.fail(e) from None
    b = c.get_model({**p, "model": baked}, cache=False)
    for item, (hooked, plain) in zip(prompts, logits):
        got = b.trace(item["prompt"], resid=False).logits
        rows.append({"prompt": item["prompt"], "max_abs_logit_difference": c.rnd(np.abs(got - hooked).max(), 6),
                     "max_abs_logit_change_from_original": c.rnd(np.abs(got - plain).max(), 6),
                     "same_top_token": int(got.argmax()) == int(hooked.argmax())})
    worst = max(r["max_abs_logit_difference"] for r in rows)
    return {"prompts": rows, "max_abs_logit_difference": worst,
            "note": "Compares the written model with the original model running the same intervention as hooks. "
                    "A difference near float rounding (and bf16/f16 storage rounding) means the edit is the intervention."}
