"""Read-only views of one forward pass: activations, attention, neurons, prompt comparisons, PCA.

Peak memory for every operation here: the loaded model plus the captured activations of one
prompt (layers x tokens x width float32), or prompts x layers x width for the set statistics.
"""

from __future__ import annotations

import numpy as np

from llmscan import ops
from llmscan.lab import common as c


def _trace(m, prompt: str, p: dict, **kw):
    try:
        return m.trace(prompt, chat=p.get("chat", False), **kw)
    except ValueError as e:
        raise c.fail(e) from None


def _layer(m, value, name="layer"):
    if value is not None and not 0 <= value < m.arch.n_layers:
        raise ops.OperationError(f"{name}: {value} is outside 0..{m.arch.n_layers - 1}")
    return value


def _position(trace, value: int) -> int:
    n = len(trace.ids)
    if not -n <= value < n:
        raise ops.OperationError(f"position: {value} is outside the {n}-token prompt")
    return value % n


@ops.operation("lab.devices", "List the devices this machine can run a model on.", [], requires=c.REQUIRES)
def devices(job: ops.Job, p: dict) -> dict:
    from llmscan import runtime

    try:
        return {"devices": runtime.devices(), "default": runtime.pick_device()}
    except ImportError as e:
        raise c.fail(e) from None


@ops.operation("lab.model", "Describe a model's layers, widths and heads, as the lab addresses them.",
               [c.MODEL, *c.RUN], requires=c.REQUIRES)
def model(job: ops.Job, p: dict) -> dict:
    m = c.get_model(p)
    return {"model": str(m.path), "device": m.device, "dtype": str(m.model.dtype).replace("torch.", ""),
            **m.arch.describe(), "chat_template": bool(getattr(m.tokenizer, "chat_template", None))}


@ops.operation(
    "lab.trace",
    "Run one prompt and show what happens at every layer and token: residual norms, the token each layer would "
    "predict, the most active neurons and the strongest attention heads.",
    [c.MODEL, ops.Param("prompt", "str", "text to run", required=True), c.CHAT,
     ops.Param("position", "int", "token whose neurons and heads are listed (negative counts from the end)", default=-1),
     ops.Param("layer", "int", "also return a neuron x token activation grid for this layer", minimum=0),
     c.TOP, *c.RUN],
    requires=c.REQUIRES,
)
def trace(job: ops.Job, p: dict) -> dict:
    m = c.get_model(p)
    layer = _layer(m, p["layer"])
    t = _trace(m, p["prompt"], p, neurons="all", heads="all", lens=1)
    pos, k = _position(t, p["position"]), p["top"]
    out = {
        "model": str(m.path), "prompt": p["prompt"], "tokens": t.tokens, "position": pos,
        "layers": m.arch.n_layers,
        "residual_norm": c.rnd(np.linalg.norm(t.resid.astype(np.float64), axis=-1), 3),  # [layers + 1][tokens]
        "layer_prediction": [[{"token": m.tokenizer.decode([int(t.lens_ids[l, i, 0])]),
                               "prob": round(float(t.lens_probs[l, i, 0]), 4)} for i in range(len(t.ids))]
                             for l in range(len(t.lens_ids))],  # [layers + 1][tokens]
        "next_tokens": c.top_tokens(m, t.logits, k),
        "top_neurons": [[{"neuron": int(n), "activation": c.rnd(t.neurons[l][pos, n])}
                         for n in np.argsort(-np.abs(t.neurons[l][pos]))[:k]] for l in range(m.arch.n_layers)],
        "head_write_norm": c.rnd(np.stack([t.head_writes[l][pos] for l in range(m.arch.n_layers)]), 4),  # [layers][heads]
        "notes": ["residual_norm and layer_prediction row 0 is the embedding output; row l + 1 is the output of block l.",
                  "layer_prediction reads each layer through the final norm and unembedding (logit lens). It shows "
                  "what is linearly readable there, not what the model has decided.",
                  "A neuron is one input of the MLP output projection. Its activation is an observation; "
                  "use lab.causal to test whether it matters."],
    }
    if layer is not None:
        acts = t.neurons[layer]
        ids = np.argsort(-np.abs(acts).max(0))[:max(k, 32)]
        out["layer_grid"] = {"layer": layer, "neurons": ids.tolist(), "activations": c.rnd(acts[:, ids].T, 4)}  # [neurons][tokens]
    return out


@ops.operation(
    "lab.attention",
    "Show where each attention head looks: attention maps per layer and head, and how concentrated each head is.",
    [c.MODEL, ops.Param("prompt", "str", "text to run", required=True), c.CHAT,
     ops.Param("layer", "int", "return only this layer's maps (all layers if omitted)", minimum=0), *c.RUN],
    requires=c.REQUIRES,
)
def attention(job: ops.Job, p: dict) -> dict:
    m = c.get_model(p, attention=True)
    layer = _layer(m, p["layer"])
    t = _trace(m, p["prompt"], p, resid=False, heads="all", attention=True)
    a = t.attention.astype(np.float64)
    entropy = -(a * np.log(np.maximum(a, 1e-30))).sum(-1)[:, :, -1]  # of the last token's attention
    layers = list(range(m.arch.n_layers)) if layer is None else [layer]
    return {
        "model": str(m.path), "prompt": p["prompt"], "tokens": t.tokens, "layers": layers, "heads": m.arch.n_heads,
        "attention": c.rnd(t.attention[layers], 4),  # [layers][heads][query token][key token]
        "last_token_entropy": c.rnd(entropy, 4),  # [all layers][heads], nats
        "last_token_head_write_norm": c.rnd(np.stack([t.head_writes[l][-1] for l in range(m.arch.n_layers)]), 4),
        "notes": ["attention[l][h][q][k] is the weight token q puts on token k. A high weight shows where "
                  "information can flow from, not that it was used; use lab.causal with heads to test a head."],
    }


@ops.operation(
    "lab.neuron",
    "Follow one neuron token by token over one or more prompts, and list the tokens its output weights favour.",
    [c.MODEL, ops.Param("prompts", "json", "a prompt, a list of prompts, or a file of prompts", required=True),
     ops.Param("layer", "int", "layer of the neuron", required=True, minimum=0),
     ops.Param("neuron", "int", "index of the neuron in that layer's MLP", required=True, minimum=0),
     c.CHAT, c.TOP, *c.RUN],
    requires=c.REQUIRES,
)
def neuron(job: ops.Job, p: dict) -> dict:
    m = c.get_model(p)
    layer, n = _layer(m, p["layer"]), p["neuron"]
    if n >= m.arch.d_mlp:
        raise ops.OperationError(f"neuron: {n} is outside 0..{m.arch.d_mlp - 1}")
    items = c.prompt_list(p["prompts"])
    rows, allv = [], []
    for i, item in enumerate(items):
        job.report(i / len(items), "running prompts")
        t = _trace(m, item["prompt"], p, resid=False, neurons=[layer])
        acts = t.neurons[layer]
        rank = int((np.abs(acts) > np.abs(acts[:, n:n + 1])).sum(1).min())
        rows.append({"prompt": item["prompt"], "tokens": t.tokens, "activation": c.rnd(acts[:, n]),
                     "best_rank_in_layer": rank + 1})
        allv.append(acts[:, n])
    v = np.concatenate(allv)
    return {"model": str(m.path), "layer": layer, "neuron": n, "prompts": rows,
            "summary": {"tokens": int(v.size), "mean": c.rnd(v.mean()), "max": c.rnd(v.max()), "min": c.rnd(v.min())},
            "output_weights": m.neuron_logits(layer, n, p["top"]),
            "notes": ["activation is observed on these prompts only.",
                      "output_weights lists tokens the neuron's output vector points toward or away from in the "
                      "unembedding. It is a property of the weights that ignores every later layer, not a "
                      "measured effect and not a description of what the neuron means."]}


@ops.operation(
    "lab.compare_prompts",
    "Run two prompts and show where their internal activations differ, layer by layer.",
    [c.MODEL, ops.Param("prompt_a", "str", "first prompt", required=True),
     ops.Param("prompt_b", "str", "second prompt", required=True), c.CHAT, c.TOP, *c.RUN],
    requires=c.REQUIRES,
)
def compare_prompts(job: ops.Job, p: dict) -> dict:
    m = c.get_model(p)
    a = _trace(m, p["prompt_a"], p, neurons="all")
    b = _trace(m, p["prompt_b"], p, neurons="all")
    out = {"model": str(m.path),
           "a": {"prompt": p["prompt_a"], "tokens": a.tokens, "next_tokens": c.top_tokens(m, a.logits, p["top"])},
           "b": {"prompt": p["prompt_b"], "tokens": b.tokens, "next_tokens": c.top_tokens(m, b.logits, p["top"])},
           "last_token": c.changes(m, a, b, p["top"]),
           "notes": ["Compared at the last token of each prompt. Rows of the per-layer arrays: 0 is the embedding "
                     "output, l + 1 the output of block l.", c.CORRELATION]}
    if len(a.ids) == len(b.ids):
        out["per_token_resid_cosine"] = c.rnd(c.cosine(a.resid, b.resid), 4)  # [layers + 1][tokens]
    return out


@ops.operation(
    "lab.features",
    "Find the main directions along which a layer's activations vary over a set of prompts (PCA), with each "
    "prompt's coordinates and, when labels are given, how well each direction separates them.",
    [c.MODEL, ops.Param("prompts", "json", "a list of prompts, or a file of prompts", required=True),
     ops.Param("layer", "int", "block whose output is analysed", required=True, minimum=0),
     ops.Param("labels", "json", "one label per prompt, to measure separation (optional)"),
     ops.Param("components", "int", "number of directions", default=4, minimum=1, maximum=64),
     ops.Param("position", "choice", "which token represents a prompt", default="last", choices=("last", "mean")),
     c.CHAT, c.TOP, *c.RUN],
    requires=c.REQUIRES, experimental=True,
)
def features(job: ops.Job, p: dict) -> dict:
    m = c.get_model(p)
    layer = _layer(m, p["layer"])
    items = c.prompt_list(p["prompts"], minimum=3)
    labels = p["labels"]
    if labels is not None and (not isinstance(labels, list) or len(labels) != len(items)):
        raise ops.OperationError("labels: expected one label per prompt")
    x = []
    for i, item in enumerate(items):
        job.report(i / len(items), "running prompts")
        r = _trace(m, item["prompt"], p).resid[layer + 1]
        x.append(r[-1] if p["position"] == "last" else r.mean(0))
    x = np.stack(x).astype(np.float64)
    xc = x - x.mean(0)
    u, s, vt = np.linalg.svd(xc, full_matrices=False)
    k = min(p["components"], len(s))
    var = s ** 2 / max((s ** 2).sum(), 1e-30)
    comps = []
    for j in range(k):
        row = {"explained_variance": c.rnd(var[j]), "projection": c.rnd(u[:, j] * s[j], 4),
               "unembedding": m.direction_logits(vt[j], p["top"])}
        if labels is not None:
            sep = {}
            for lab in sorted(set(map(str, labels))):
                mask = np.array([str(l) == lab for l in labels])
                if mask.any() and (~mask).any():
                    sep[lab] = c.rnd(float(c.auroc((u[:, j] * s[j])[mask], (u[:, j] * s[j])[~mask])), 4)
            row["label_auroc"] = sep
        comps.append(row)
    return {"model": str(m.path), "layer": layer, "position": p["position"], "prompts": [i["prompt"] for i in items],
            "labels": labels, "components": comps,
            "notes": ["Principal components of this prompt set's activations: they describe variation in these "
                      "prompts and change with the prompt set. The sign of a component is arbitrary.",
                      "unembedding lists tokens aligned with the direction in the output embedding; it ignores the "
                      "final norm and later layers. label_auroc is in-sample: 0.5 is chance, 0 or 1 is full "
                      "separation.", c.CORRELATION]}
