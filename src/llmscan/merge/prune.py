"""Pruning: set weights to zero by magnitude, by a calibrated score, or by whole neurons and heads.

`compress.prune` zeroes individual weights of the selected matrices:
  method=magnitude  smallest |w| (Han et al. 2015), compared within each tensor, each output
                    row, or across all selected tensors (`scope`).
  method=wanda      smallest |w| * ||x_j||, compared within each output row (Sun et al. 2024);
                    ||x_j|| are input-feature norms from `compress.calibrate`.
`compress.prune_structured` zeroes whole MLP neurons (their input rows, biases and output
columns) or whole attention heads (their columns of the output projection), lowest score first.

The output keeps every tensor's shape and dtype, so it loads everywhere the source loads; zeros
make it compressible and sparse-friendly but the file is not smaller. Embeddings and the output
head are left alone unless named with `include` or `kinds`.

Peak memory: one tensor as float32, a float32 score array of the same size, and the encoded
bytes. `scope=global` adds two streaming passes and two 65536-bin histograms. Structured pruning
adds one pass that holds one matrix at a time.
"""

from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from llmscan import names, ops
from llmscan.merge import _common as c
from llmscan.patch import apply_edit
from llmscan.safetensors_io import Checkpoint


def _global_threshold(ck, todo: list[str], sparsity: float, job) -> float:
    """Exact magnitude below which `sparsity` of all selected entries fall, by a two-pass radix select
    on the float32 bit patterns of |w| (which sort like the values)."""
    total = sum(ck.tensors[n].numel for n in todo)
    k = int(round(sparsity * total))
    if k <= 0:
        return 0.0
    if k >= total:
        return float("inf")

    def bits(block):
        return np.abs(block).astype(np.float32).view(np.uint32)

    hi = np.zeros(1 << 16, np.int64)
    for i, name in enumerate(todo):
        job.report(0.0, f"histogram {i + 1}/{len(todo)}")
        for (block,) in c.chunks([ck], name):
            hi += np.bincount(bits(block) >> 16, minlength=1 << 16)
    cum = np.cumsum(hi)
    top = int(np.searchsorted(cum, k, side="right"))
    below = int(cum[top - 1]) if top else 0
    lo = np.zeros(1 << 16, np.int64)
    for i, name in enumerate(todo):
        job.report(0.0, f"refine {i + 1}/{len(todo)}")
        for (block,) in c.chunks([ck], name):
            b = bits(block)
            lo += np.bincount(b[(b >> 16) == top] & 0xFFFF, minlength=1 << 16)
    low = int(np.searchsorted(np.cumsum(lo), k - below, side="right"))
    return float(np.array([(top << 16) | low], np.uint32).view(np.float32)[0])


def _row_threshold(score: np.ndarray, sparsity: float) -> np.ndarray:
    k = int(round(sparsity * score.shape[1]))
    if k <= 0:
        return np.full((score.shape[0], 1), -1.0, np.float32)
    if k >= score.shape[1]:
        return np.full((score.shape[0], 1), np.inf, np.float32)
    return np.partition(score, k, axis=1)[:, k:k + 1]


@ops.operation("compress.prune", "Prune individual weights to zero by magnitude or by a calibrated score", (
    ops.Param("model", "path", "model to prune", required=True),
    ops.Param("sparsity", "float", "fraction of the selected weights set to zero", required=True, minimum=0.0, maximum=1.0),
    ops.Param("method", "choice", "how weights are scored", default="magnitude", choices=("magnitude", "wanda")),
    ops.Param("scope", "choice", "weights are compared within each tensor, each output row, or across all selected tensors",
              default="tensor", choices=("tensor", "row", "global")),
    ops.Param("calibration", "path", "input-norm file from compress.calibrate (needed by method=wanda)"),
    *c.SELECT_PARAMS, *c.WRITE_PARAMS), writes=True)
def prune(job, p):
    select = c.Selector(p, matrices_only=True, skip_token_matrices=True)
    sparsity, method, scope = p["sparsity"], p["method"], p["scope"]
    zeros: dict[str, float] = {}
    skipped: dict[str, str] = {}
    with ExitStack() as stack:
        path = c.resolve(p["model"])
        norms = None
        if method == "wanda":
            if not p.get("calibration"):
                raise ops.OperationError("method=wanda needs calibration=<file from compress.calibrate>")
            norms = stack.enter_context(c.open_model(p["calibration"]))
            scope = "row"
            with c.open_model(str(path)) as ck:
                if not any(select(n, t) and n in norms.tensors and norms.tensors[n].shape == (t.shape[1],)
                           for n, t in ck.tensors.items()):
                    raise ops.OperationError(f"calibration {p['calibration']} has input norms for none of the selected tensors of "
                                             f"{path}; calibrate the same checkpoint (tensor names must match)")
        threshold = None
        if scope == "global":
            with c.open_model(str(path)) as ck:
                threshold = _global_threshold(ck, [n for n, t in ck.tensors.items() if select(n, t)], sparsity, job)

        def edit(name, info, source):
            if not select(name, info):
                return None
            w = source.to_float32(name)
            score = np.abs(w)
            if norms is not None:
                t = norms.tensors.get(name)
                if t is None or t.shape != (info.shape[1],):
                    skipped[name] = "no calibration norms for this tensor"
                    return None
                score *= norms.to_float32(name)[None, :]
            if scope == "global":
                mask = score < np.float32(threshold)
            elif scope == "row":
                mask = score < _row_threshold(score, sparsity)
            else:
                k = int(round(sparsity * score.size))
                if k <= 0:
                    return None
                thr = np.inf if k >= score.size else np.partition(score.reshape(-1), k)[k]
                mask = score < thr
            del score
            if not (mask & (w != 0)).any():
                zeros[name] = float(np.count_nonzero(w == 0)) / w.size
                return None
            w[mask] = 0.0
            zeros[name] = float(np.count_nonzero(w == 0)) / w.size
            return w

        recipe = {"op": "compress.prune", "params": {k: v for k, v in p.items() if k not in ("out", "dry_run")},
                  "inputs": {"model": str(path)}, "global_threshold": threshold}
        result = apply_edit(path, p.get("out"), edit, recipe, dry_run=p["dry_run"], job=job)
        with c.open_model(str(path)) as ck:
            sizes = {n: ck.tensors[n].numel for n in zeros}
            all_float = sum(t.numel for t in ck.tensors.values() if t.dtype in c.FLOAT_DTYPES)
    pruned = sum(zeros[n] * sizes[n] for n in zeros)
    result.update({
        "method": method, "scope": scope, "global_threshold": threshold, "tensors_selected": len(zeros),
        "sparsity_of_selected": c.rel(pruned, sum(sizes.values())), "sparsity_of_model": c.rel(pruned, all_float),
        "skipped": skipped,
    })
    return result


# (kinds whose rows are the neurons, kind whose columns are the neurons)
MLP_LAYOUTS = (
    (("gate_proj", "up_proj"), "down_proj"),  # Llama, Qwen, SmolLM, Mistral, Gemma
    (("dense_h_to_4h",), "dense_4h_to_h"),  # GPT-NeoX / Pythia
    (("fc1",), "fc2"),  # Phi, OPT
    (("fc_in",), "fc_out"),  # GPT-J, CodeGen
)


def _mlp_groups(ck: Checkpoint) -> list[dict]:
    """Per layer, the tensors that hold one MLP's neurons."""
    by_prefix: dict[str, dict[str, str]] = {}
    for name, t in ck.tensors.items():
        if name.endswith(".weight") and len(t.shape) == 2 and names.layer_of(name) is not None:
            prefix, _, kind = name[:-len(".weight")].rpartition(".")
            by_prefix.setdefault(prefix, {})[kind] = name
    groups = []
    for prefix, kinds in by_prefix.items():
        for ins, out in MLP_LAYOUTS:
            if out in kinds and all(k in kinds for k in ins):
                width = ck.tensors[kinds[out]].shape[1]
                if all(ck.tensors[kinds[k]].shape[0] == width for k in ins):
                    biases = [f"{prefix}.{k}.bias" for k in ins if f"{prefix}.{k}.bias" in ck.tensors]
                    groups.append({"prefix": prefix, "rows": [kinds[k] for k in ins], "biases": biases,
                                   "columns": kinds[out], "width": width})
    return groups


def _head_groups(ck: Checkpoint, path: Path) -> list[dict]:
    cfg_file = (path if path.is_dir() else path.parent) / "config.json"
    try:
        heads = int(json.loads(cfg_file.read_text())["num_attention_heads"])
    except (OSError, ValueError, KeyError):
        raise ops.OperationError(f"target=heads needs num_attention_heads in {cfg_file}") from None
    groups = []
    for name, t in ck.tensors.items():
        if name.endswith(".o_proj.weight") and len(t.shape) == 2 and t.shape[1] % heads == 0:
            q = name[:-len("o_proj.weight")] + "q_proj.weight"
            groups.append({"prefix": name[:-len(".o_proj.weight")], "columns": name, "heads": heads,
                           "head_dim": t.shape[1] // heads,
                           "q": q if q in ck.tensors and ck.tensors[q].shape[0] == t.shape[1] else None})
    return groups


@ops.operation("compress.prune_structured", "Prune whole MLP neurons or attention heads with the lowest weight norms", (
    ops.Param("model", "path", "model to prune", required=True),
    ops.Param("target", "choice", "what to remove", default="mlp", choices=("mlp", "heads")),
    ops.Param("fraction", "float", "fraction of the neurons (or heads) removed in each selected layer", required=True,
              minimum=0.0, maximum=1.0),
    ops.Param("layers", "str", "layer indices to prune, e.g. '0-3,7' (default: all)", advanced=True),
    ops.Param("calibration", "path", "input-norm file from compress.calibrate: score units by activation, not weights alone"),
    *c.WRITE_PARAMS), writes=True)
def prune_structured(job, p):
    """Without calibration, the score of an MLP neuron is |its input rows| * |its output column| and
    the score of a head is |its output projection columns| * |its query rows|. With calibration,
    the score is the norm of what the unit writes on the calibration text: for a neuron
    |activation| * |output column|, for a head the root sum of squares of that over its columns.
    Removed units are zeroed in place, which removes their contribution exactly
    (act(0) * 0 = 0 for gated MLPs, gelu(0) = 0 with the bias zeroed)."""
    path = c.resolve(p["model"])
    layers = c._layer_set(p.get("layers"))
    plan: dict[str, tuple[str, np.ndarray]] = {}  # tensor -> ("rows" | "columns" | "entries", indices)
    report = []
    with ExitStack() as stack:
        ck = stack.enter_context(c.open_model(str(path)))
        norms = stack.enter_context(c.open_model(p["calibration"])) if p.get("calibration") else None
        groups = _mlp_groups(ck) if p["target"] == "mlp" else _head_groups(ck, path)
        groups = [g for g in groups if layers is None or names.layer_of(g["columns"]) in layers]
        if not groups:
            raise ops.OperationError(f"no {p['target']} groups recognised in {path} for the selected layers")
        for i, g in enumerate(groups):
            job.report(0.0, f"scoring {i + 1}/{len(groups)}")
            out = ck.to_float32(g["columns"]).astype(np.float64)
            written = None
            if norms is not None:
                t = norms.tensors.get(g["columns"])
                if t is None or t.shape != (out.shape[1],):
                    raise ops.OperationError(f"calibration has no input norms for {g['columns']}")
                written = np.sqrt((out ** 2).sum(0)) * norms.to_float32(g["columns"]).astype(np.float64)
            if p["target"] == "mlp":
                if written is not None:
                    score = written
                else:
                    score = np.sqrt((out ** 2).sum(0))
                    rows = np.zeros(g["width"])
                    for name in g["rows"]:
                        rows += (ck.to_float32(name).astype(np.float64) ** 2).sum(1)
                    score *= np.sqrt(rows)
                k = int(round(p["fraction"] * g["width"]))
                idx = np.sort(np.argsort(score, kind="stable")[:k])
                for name in g["rows"]:
                    plan[name] = ("rows", idx)
                for name in g["biases"]:
                    plan[name] = ("entries", idx)
                plan[g["columns"]] = ("columns", idx)
                report.append({"layer": names.layer_of(g["columns"]), "group": g["prefix"], "units": g["width"],
                               "removed": int(k)})
            else:
                h, dim = g["heads"], g["head_dim"]
                score = np.sqrt(((out ** 2).sum(0) if written is None else written ** 2).reshape(h, dim).sum(1))
                if g["q"] and written is None:
                    score *= np.sqrt((ck.to_float32(g["q"]).astype(np.float64) ** 2).sum(1).reshape(h, dim).sum(1))
                k = int(round(p["fraction"] * h))
                heads = np.sort(np.argsort(score, kind="stable")[:k])
                plan[g["columns"]] = ("columns", (heads[:, None] * dim + np.arange(dim)[None, :]).reshape(-1))
                report.append({"layer": names.layer_of(g["columns"]), "group": g["prefix"], "units": h,
                               "removed": [int(x) for x in heads]})

    def edit(name, info, source):
        if name not in plan or plan[name][1].size == 0:
            return None
        axis, idx = plan[name]
        w = source.to_float32(name)
        if axis == "columns":
            w[:, idx] = 0.0
        else:
            w[idx] = 0.0
        return w

    recipe = {"op": "compress.prune_structured", "params": {k: v for k, v in p.items() if k not in ("out", "dry_run")},
              "inputs": {"model": str(path)}}
    result = apply_edit(path, p.get("out"), edit, recipe, dry_run=p["dry_run"], job=job)
    result.update({"target": p["target"], "score": "activation x weight" if p.get("calibration") else "weight norm",
                   "groups": report})
    return result


@ops.operation("compress.calibrate", "Record input-feature norms of every linear layer on sample text (for Wanda pruning)", (
    ops.Param("model", "path", "model directory to run", required=True),
    ops.Param("text", "path", "UTF-8 text file used as calibration data", required=True),
    ops.Param("out", "path", "output .safetensors file of norms", required=True),
    ops.Param("tokens", "int", "number of tokens read from the start of the text", default=8192, minimum=16),
    ops.Param("window", "int", "tokens per forward pass", default=512, minimum=8, advanced=True),
    ops.Param("device", "str", "auto, cpu, cuda or mps", default="auto", advanced=True),
), writes=True, requires=("torch", "transformers"))
def calibrate(job, p):
    """For each linear layer, sqrt(sum over tokens of x_j^2) per input feature j, stored under the
    name of the layer's weight tensor. Peak memory: the loaded model plus one window of activations."""
    from llmscan import runtime

    out = Path(p["out"])
    if out.exists():
        raise ops.OperationError(f"{out} already exists; llmscan never overwrites a file")
    m = runtime.load(c.resolve(p["model"]), device=p["device"])
    ids = m.tokenizer(Path(p["text"]).read_text(encoding="utf-8")[:p["tokens"] * 16], return_tensors="pt").input_ids[:, :p["tokens"]]
    sums: dict[str, object] = {}

    def hook(name):
        def fn(module, inputs, output):
            x = inputs[0].detach().float()
            sq = x.reshape(-1, x.shape[-1]).pow(2).sum(0)
            sums[name] = sq if name not in sums else sums[name] + sq
        return fn

    linear = {n: hook(n) for n, mod in m.model.named_modules()
              if type(mod).__name__ == "Linear" and n and not n.endswith("lm_head")}
    count = 0
    with m.hooks(linear), runtime._torch().no_grad():
        for i in range(0, ids.shape[1], p["window"]):
            job.report(i / ids.shape[1], "calibrating")
            block = ids[:, i:i + p["window"]].to(m.device)
            m.model(block)
            count += block.shape[1]
    tensors = {f"{n}.weight": np.sqrt(v.cpu().numpy().astype(np.float64)).astype(np.float32) for n, v in sums.items()}
    c.write_safetensors(out, tensors, {"llmscan": "compress.calibrate", "tokens": str(count), "model": str(p["model"])})
    return {"output": str(out), "layers": len(tensors), "tokens": count}
