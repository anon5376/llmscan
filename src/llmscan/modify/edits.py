"""Tensor, neuron, attention-head and layer edits.

Every operation here writes a modified copy through `patch.apply_edit` and takes `dry_run`.
Peak memory is one edited tensor as float32 plus its encoded bytes; untouched tensors are copied
in 1 MiB chunks. Inspection operations read one layer's matrices at a time.
"""

from __future__ import annotations

import re
import zlib

import numpy as np

from llmscan import ops
from llmscan.modify import arch as archmod
from llmscan.modify.common import HEADS, MODEL, indices, open_model, recipe, write_operation
from llmscan.safetensors_io import FLOAT_DTYPES

FACTOR = ops.Param("factor", "float", "multiplier: 0 removes, below 1 suppresses, above 1 amplifies", default=0.0)
LAYERS = ops.Param("layers", "str", "layers: all, 3, 0-5 or 1,4,7-9", default="all")


def _scaled(ckpt, name: str, factor: float, rows=None, cols=None) -> np.ndarray:
    w = ckpt.to_float32(name)
    if rows is None and cols is None:
        w *= factor
    elif cols is None:
        w[rows] *= factor
    else:
        w[:, cols] *= factor
    return w


@write_operation(
    "modify.tensor",
    "Edit the values of every tensor whose name matches a pattern: scale, add, set, zero, clamp or add noise.",
    [ops.Param("select", "str", "regular expression searched in tensor names", required=True),
     ops.Param("action", "choice", "what to do with the selected values", default="scale",
               choices=("scale", "add", "set", "zero", "clamp", "noise")),
     ops.Param("value", "float", "factor, addend, constant, clamp magnitude, or noise std as a fraction of the tensor's std", default=1.0),
     ops.Param("rows", "str", "restrict to these indices of the first axis", advanced=True),
     ops.Param("cols", "str", "restrict to these indices of the second axis", advanced=True),
     ops.Param("seed", "int", "seed for action=noise", default=0, advanced=True)],
)
def tensor(ckpt, p):
    """Peak memory: one selected tensor as float32 (plus a same-size noise array for action=noise)."""
    try:
        pattern = re.compile(p["select"])
    except re.error as e:
        raise ops.OperationError(f"select: {e}") from None
    action, value = p["action"], p["value"]
    if action == "clamp" and value < 0:
        raise ops.OperationError("value: a clamp magnitude cannot be negative")
    selected = [n for n, t in ckpt.tensors.items() if pattern.search(n)]
    bad = [n for n in selected if ckpt.tensors[n].dtype not in FLOAT_DTYPES]
    if bad:
        raise ops.OperationError(f"{bad[0]} is {ckpt.tensors[bad[0]].dtype}; only float tensors can be edited")
    if not selected:
        raise ops.OperationError(f"select: no tensor name matches {p['select']!r}")
    for n in selected:
        shape = ckpt.tensors[n].shape
        if p["rows"] is not None:
            if not shape:
                raise ops.OperationError(f"{n} is a scalar; rows does not apply")
            indices(p["rows"], shape[0], f"rows of {n}")
        if p["cols"] is not None:
            if len(shape) < 2:
                raise ops.OperationError(f"{n} has {len(shape)} axes; cols does not apply")
            indices(p["cols"], shape[1], f"cols of {n}")
    chosen = set(selected)

    def edit(name, info, source):
        if name not in chosen:
            return None
        w = source.to_float32(name)
        index: tuple = ()
        if p["rows"] is not None:
            index = (indices(p["rows"], info.shape[0], "rows"),)
        if p["cols"] is not None:
            index = np.ix_(index[0] if index else range(info.shape[0]), indices(p["cols"], info.shape[1], "cols"))
        view = w[index] if index else w
        if action == "scale":
            view = view * value
        elif action == "add":
            view = view + value
        elif action == "set":
            view = np.full_like(view, value)
        elif action == "zero":
            view = np.zeros_like(view)
        elif action == "clamp":
            view = np.clip(view, -value, value)
        else:
            rng = np.random.default_rng([p["seed"], zlib.crc32(name.encode())])
            view = view + rng.standard_normal(view.shape, dtype=np.float32) * np.float32(value * float(w.std()))
        if index:
            w[index] = view
            return w
        return view.astype(np.float32, copy=False)

    return edit, recipe("modify.tensor", p, tensors=len(selected))


@write_operation(
    "modify.neuron",
    "Amplify or suppress individual MLP neurons in one or more layers.",
    [LAYERS, ops.Param("neurons", "str", "neuron indices: 7, 0-15 or 1,4,7-9", required=True), FACTOR,
     ops.Param("side", "choice", "output: scale what the neuron writes (exact). input: scale its pre-activation", default="output",
               choices=("output", "input")), HEADS],
)
def neuron(ckpt, p):
    """side=output scales the neuron's column of the MLP output matrix, which scales its
    contribution to the residual stream by exactly `factor`. side=input scales its row of the
    input matrix (and bias): `gate_proj` in gated MLPs, so the effect passes through the
    activation function and is not linear in `factor`. Peak memory: one MLP matrix as float32."""
    a = archmod.detect(ckpt, p["heads"])
    layers = indices(p["layers"], a.layers, "layers")
    neurons = indices(p["neurons"], a.mlp, "neurons")
    targets: dict[str, str] = {}
    for layer in layers:
        if p["side"] == "output":
            targets[a.weight(layer, "down")] = "cols"
        else:
            part = "gate" if a.family == "llama" else "up"
            targets[a.weight(layer, part)] = "rows"
            if a.bias(layer, part) in ckpt.tensors:
                targets[a.bias(layer, part)] = "rows"

    def edit(name, info, source):
        axis = targets.get(name)
        if axis is None:
            return None
        return _scaled(source, name, p["factor"], rows=neurons if axis == "rows" else None, cols=neurons if axis == "cols" else None)

    return edit, recipe("modify.neuron", p, layers=layers, neurons=len(neurons))


def _head_rows(a: archmod.Arch, part: str, heads: list[int]) -> list[int]:
    """Row indices of `heads` in the q, k or v projection (interleaved per head in GPT-NeoX)."""
    if a.family == "neox":
        offset = "qkv".index(part) * a.head_dim
        return [h * 3 * a.head_dim + offset + i for h in heads for i in range(a.head_dim)]
    return [h * a.head_dim + i for h in heads for i in range(a.head_dim)]


@write_operation(
    "modify.head",
    "Scale or remove individual attention heads in one or more layers (grouped-query aware).",
    [LAYERS, ops.Param("select", "str", "head indices: 3, 0-5 or 1,4,7-9", required=True), FACTOR,
     ops.Param("target", "choice", "output: scale what the head writes (exact). query: scale its attention logits. value: scale its value vectors",
               default="output", choices=("output", "query", "value")), HEADS],
)
def head(ckpt, p):
    """target=output scales the head's columns of the attention output matrix, so the head's
    contribution scales by exactly `factor` (0 removes it); this is per query head and safe under
    grouped-query attention. target=query scales the head's query rows and bias, which multiplies
    its attention logits by `factor` (above 1 sharpens, below 1 flattens, 0 gives uniform
    attention). target=value scales value rows; with grouped-query attention a value head is
    shared, so every query head of the group must be selected. Peak memory: one attention matrix."""
    a = archmod.detect(ckpt, p["heads"])
    layers = indices(p["layers"], a.layers, "layers")
    heads = indices(p["select"], a.heads, "select")
    cols = [h * a.head_dim + i for h in heads for i in range(a.head_dim)]
    part = {"output": "o", "query": "q", "value": "v"}[p["target"]]
    rows: list[int] = []
    if p["target"] == "query":
        rows = _head_rows(a, "q", heads)
    elif p["target"] == "value":
        per = a.heads // a.kv_heads
        groups = sorted({a.group(h) for h in heads})
        missing = [h for g in groups for h in range(g * per, (g + 1) * per) if h not in heads]
        if missing:
            raise ops.OperationError(f"target=value: heads {missing} share a value head with the selection (grouped-query attention); select the whole group or use target=output")
        rows = _head_rows(a, "v", groups)
    module_part = "qkv" if a.family == "neox" and part != "o" else part
    targets: dict[str, str] = {}
    for layer in layers:
        targets[a.weight(layer, module_part)] = "cols" if part == "o" else "rows"
        if part != "o" and a.bias(layer, module_part) in ckpt.tensors:
            targets[a.bias(layer, module_part)] = "rows"

    def edit(name, info, source):
        axis = targets.get(name)
        if axis is None:
            return None
        return _scaled(source, name, p["factor"], rows=rows if axis == "rows" else None, cols=cols if axis == "cols" else None)

    return edit, recipe("modify.head", p, layers=layers, heads=heads)


@write_operation(
    "modify.layer",
    "Scale what whole layers write to the residual stream: attention, MLP or both (0 skips the sublayer).",
    [LAYERS, ops.Param("component", "choice", "which sublayer", default="both", choices=("attention", "mlp", "both")),
     FACTOR, HEADS],
)
def layer(ckpt, p):
    """Scales the output matrix (and bias) of the chosen sublayers, so each sublayer's residual
    contribution scales by exactly `factor`. Peak memory: one output matrix as float32."""
    a = archmod.detect(ckpt, p["heads"])
    layers = indices(p["layers"], a.layers, "layers")
    parts = {"attention": ("o",), "mlp": ("down",), "both": ("o", "down")}[p["component"]]
    targets = {n for layer in layers for part in parts for n in (a.weight(layer, part), a.bias(layer, part)) if n in ckpt.tensors}

    def edit(name, info, source):
        return _scaled(source, name, p["factor"]) if name in targets else None

    return edit, recipe("modify.layer", p, layers=layers)


def _norms(w: np.ndarray, axis: int, width: int) -> np.ndarray:
    """Frobenius norm of consecutive `width`-wide blocks along `axis`."""
    sq = np.einsum("ij,ij->i" if axis == 0 else "ij,ij->j", w, w, dtype=np.float64)
    return np.sqrt(sq.reshape(-1, width).sum(1))


@ops.operation(
    "modify.head_inspect",
    "Per-head weight statistics: query, key, value and output norms and the size of each head's OV and QK circuits.",
    [MODEL, LAYERS, HEADS],
)
def head_inspect(job: ops.Job, p: dict) -> dict:
    """Weight-only (no model run). `ov_norm` is ||O_h V_g||_F, the size of the map from what the
    head reads to what it writes; `qk_norm` is ||Q_h^T K_g||_F. With grouped-query attention several
    query heads share key/value head `kv_head`. Peak memory: one layer's four attention matrices."""
    with open_model(p["model"]) as ckpt:
        a = archmod.detect(ckpt, p["heads"])
        layers = indices(p["layers"], a.layers, "layers")
        rows = []
        for n, layer in enumerate(layers):
            job.report(n / len(layers), f"layer {layer}")
            o = ckpt.to_float32(a.weight(layer, "o"))
            if a.family == "neox":
                qkv = ckpt.to_float32(a.weight(layer, "qkv")).reshape(a.heads, 3, a.head_dim, a.hidden)
                q, k, v = (qkv[:, i].reshape(-1, a.hidden) for i in range(3))
            else:
                q, k, v = (ckpt.to_float32(a.weight(layer, x)) for x in "qkv")
            qn, kn, vn, on = _norms(q, 0, a.head_dim), _norms(k, 0, a.head_dim), _norms(v, 0, a.head_dim), _norms(o, 1, a.head_dim)
            for h in range(a.heads):
                g = a.group(h)
                hs, gs = slice(h * a.head_dim, (h + 1) * a.head_dim), slice(g * a.head_dim, (g + 1) * a.head_dim)
                # ||A B||_F^2 = trace((A^T A)(B B^T)), on head_dim x head_dim Gram matrices.
                ov = np.sqrt(max(0.0, float(np.sum((o[:, hs].T @ o[:, hs]) * (v[gs] @ v[gs].T), dtype=np.float64))))
                qk = np.sqrt(max(0.0, float(np.sum((q[hs] @ q[hs].T) * (k[gs] @ k[gs].T), dtype=np.float64))))
                rows.append({"layer": layer, "head": h, "kv_head": g, "q_norm": float(qn[h]), "k_norm": float(kn[g]),
                             "v_norm": float(vn[g]), "o_norm": float(on[h]), "ov_norm": ov, "qk_norm": qk})
        return {"architecture": a.describe(), "heads": rows}


@ops.operation(
    "modify.neuron_inspect",
    "Weight statistics of one layer's MLP neurons, and the tokens each neuron's output most promotes and suppresses.",
    [MODEL, ops.Param("layer", "int", "layer index", required=True, minimum=0),
     ops.Param("neurons", "str", "neuron indices; default: the `top` neurons by output norm"),
     ops.Param("top", "int", "how many neurons to list when `neurons` is not given", default=10, minimum=1),
     ops.Param("tokens", "int", "tokens to list per neuron and direction (0 skips the output-head projection)", default=0, minimum=0, maximum=50),
     HEADS],
)
def neuron_inspect(job: ops.Job, p: dict) -> dict:
    """Weight-only. `tokens` projects each listed neuron's output column through the output head
    directly, ignoring later layers and the final norm, so it is a first-order reading and not a
    measured effect. Peak memory: the layer's MLP matrices, plus the output head when tokens > 0."""
    with open_model(p["model"]) as ckpt:
        a = archmod.detect(ckpt, p["heads"])
        layer = a.check_layer(p["layer"])
        down = ckpt.to_float32(a.weight(layer, "down"))
        out_norm = np.sqrt(np.einsum("ij,ij->j", down, down, dtype=np.float64))
        in_norm = {}
        for part in ("gate", "up") if a.family == "llama" else ("up",):
            w = ckpt.to_float32(a.weight(layer, part))
            in_norm[part] = np.sqrt(np.einsum("ij,ij->i", w, w, dtype=np.float64))
            del w
        chosen = indices(p["neurons"], a.mlp, "neurons") if p["neurons"] is not None else \
            [int(i) for i in np.argsort(-out_norm)[:p["top"]]]
        rows = [{"neuron": j, "out_norm": float(out_norm[j]), **{f"{k}_norm": float(v[j]) for k, v in in_norm.items()}} for j in chosen]
        result = {"architecture": a.describe(), "layer": layer,
                  "out_norm_median": float(np.median(out_norm)), "out_norm_max": float(out_norm.max()), "neurons": rows}
        if p["tokens"]:
            head = a.unembed or a.embed
            if head is None:
                raise ops.OperationError("no output head or embedding tensor found for the token projection")
            job.report(0.5, head)
            scores = ckpt.to_float32(head) @ down[:, chosen]  # vocab x neurons
            vocab = archmod.vocabulary(ckpt.path)
            label = lambda i: {"id": int(i), "token": vocab.get(int(i))} if vocab else {"id": int(i)}
            for c, row in enumerate(rows):
                order = np.argsort(scores[:, c])
                row["promotes"] = [label(i) for i in order[::-1][:p["tokens"]]]
                row["suppresses"] = [label(i) for i in order[:p["tokens"]]]
            result["token_head"] = head
        return result
