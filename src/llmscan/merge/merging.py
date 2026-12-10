"""Merge two or more checkpoints of one architecture, one tensor at a time.

Methods (all established; names follow the papers and mergekit):

- linear          weighted average (Wortsman et al. 2022, "Model soups").
- slerp           spherical interpolation between two models, per tensor (as in mergekit).
- task_arithmetic base + lambda * sum_i w_i (model_i - base) (Ilharco et al. 2023).
- ties            trim each task vector to its largest-magnitude entries, elect a sign per
                  parameter, average the agreeing entries (Yadav et al. 2023).
- dare            drop task-vector entries at random and rescale the rest by 1/density
                  (Yu et al. 2024); `consensus=true` adds TIES sign election (DARE-TIES).
- breadcrumbs     drop both the smallest and the largest-magnitude task-vector entries
                  (Davari & Belilovsky 2023).

Every input is read through the memory-mapped readers in blocks of 2^20 elements, so peak memory
does not grow with the number of models: one output tensor (float32, or float64 for F64), its
encoded bytes inside the writer, 8 MiB per input model for the current block, and for the
magnitude-trimmed methods (ties, breadcrumbs) one extra float32 copy of the tensor. For the
largest tensor of N elements that is about 4N + (stored bytes) [+ 4N] bytes.

Tensors that are not floats, are not selected, or do not have the same shape in every input are
copied unchanged from the layout model (`like`, default the first model) and listed in the result.
"""

from __future__ import annotations

from contextlib import ExitStack
from typing import Callable

import numpy as np

from llmscan import names, ops
from llmscan.merge import _common as c
from llmscan.patch import apply_edit

Combine = Callable[[np.ndarray | None, list[np.ndarray], int], np.ndarray]  # (base block, model blocks, offset) -> block


def _streamed(cks, base, like, name, info, combine: Combine) -> tuple[np.ndarray | None, dict]:
    """Run `combine` over aligned blocks. Returns (values or None when equal to `like`, stats)."""
    out = np.empty(info.numel, c.out_dtype(info))
    readers = list(cks) + ([base] if base is not None else []) + [like]
    same = True
    change = ref = 0.0
    pos = 0
    for blocks in c.chunks(readers, name):
        src = blocks[-1]
        b = blocks[len(cks)] if base is not None else None
        merged = combine(b, list(blocks[:len(cks)]), pos)
        n = merged.size
        out[pos:pos + n] = merged
        stored = out[pos:pos + n]
        finite = np.isfinite(src)
        if not finite.all():
            # a constant such as GPT-NeoX's masked_bias = -inf: inf - inf is NaN in every delta-based method.
            # Where all inputs hold the same non-finite value, that value is the merge.
            agreed = ~finite
            for other in blocks[:-1]:
                agreed &= (other == src) | (np.isnan(other) & np.isnan(src))
            stored[agreed] = src[agreed]
        if same and not np.array_equal(stored, src.astype(out.dtype), equal_nan=True):
            same = False
        with np.errstate(invalid="ignore"):
            d = np.where(finite, stored - src, 0.0)
        d[~np.isfinite(d)] = 0.0
        change += float(d @ d)
        ref += float(np.where(finite, src, 0.0) @ np.where(finite, src, 0.0))
        pos += n
    stats = {"rel_change_vs_like": c.rel(change ** 0.5, ref ** 0.5)}
    return (None if same else out.reshape(info.shape)), stats


def _weights(p: dict, n: int) -> np.ndarray:
    w = c.as_list(p.get("weights"), "weights", float) or [1.0] * n
    if len(w) != n:
        raise ops.OperationError(f"weights: {len(w)} values for {n} models")
    if not all(np.isfinite(w)):
        raise ops.OperationError("weights: values must be finite")
    return np.asarray(w, np.float64)


def _threshold(models, base, name, n: int, lo_frac: float, hi_frac: float) -> list[tuple[float, float]]:
    """Per model, the magnitudes bounding the kept band of |model - base|: ranks [lo_frac*n, hi_frac*n)."""
    out = []
    lo_k, hi_k = int(round(lo_frac * n)), int(round(hi_frac * n))
    for ck in models:
        mag = np.empty(n, np.float32)
        pos = 0
        for m, b in c.chunks([ck, base], name):
            mag[pos:pos + m.size] = np.abs(m - b)
            pos += m.size
        ks = sorted({k for k in (lo_k, hi_k) if 0 < k < n})
        if ks:
            mag.partition(ks)
        lo = float(mag[lo_k]) if 0 < lo_k < n else (-1.0 if lo_k <= 0 else np.inf)
        hi = float(mag[hi_k]) if 0 < hi_k < n else (np.inf if hi_k >= n else -1.0)
        out.append((lo, hi))
        del mag
    return out


def _delta_combiner(p: dict, method: str, models, base, name: str, info, w: np.ndarray) -> Combine:
    lam = p["lambda"]
    normalize = p["normalize"]
    density = p.get("density", 1.0)
    consensus = method == "ties" or (method == "dare" and p["consensus"])
    bands = None
    if method == "ties" and density < 1:
        bands = _threshold(models, base, name, info.numel, 1 - density, 1.0)
    elif method == "breadcrumbs":
        gamma = p["gamma"]
        if density + gamma > 1:
            raise ops.OperationError("breadcrumbs: density + gamma must not exceed 1")
        bands = _threshold(models, base, name, info.numel, 1 - density - gamma, 1 - gamma)
    rngs = None
    if method == "dare" and density < 1:
        rngs = [np.random.Generator(np.random.PCG64(c.stable_seed(p["seed"], name, i))) for i in range(len(models))]

    def combine(b, blocks, pos):
        deltas = []
        for i, m in enumerate(blocks):
            d = m - b
            if bands is not None:
                lo, hi = bands[i]
                mag = np.abs(d).astype(np.float32)
                d[(mag < lo) | (mag >= hi)] = 0.0
            if rngs is not None:
                keep = rngs[i].random(d.size) < density
                d *= keep
                if p["rescale"]:
                    d /= density
            deltas.append(d)
        if consensus:
            total = np.zeros_like(b)
            for wi, d in zip(w, deltas):
                total += wi * d
            sign = np.sign(total)
            mixed = np.zeros_like(b)
            div = np.zeros_like(b)
            for wi, d in zip(w, deltas):
                agree = (np.sign(d) == sign) & (d != 0)
                mixed += wi * d * agree
                div += wi * agree
        else:
            mixed = np.zeros_like(b)
            for wi, d in zip(w, deltas):
                mixed += wi * d
            div = None
        if normalize:
            if div is None:
                s = float(w.sum())
                if abs(s) > 1e-8:
                    mixed /= s
            else:
                div[np.abs(div) < 1e-8] = 1.0
                mixed /= div
        return b + lam * mixed

    return combine


def _slerp_combiner(a, b, name: str, t: float) -> tuple[Combine, dict]:
    dot = na = nb = 0.0
    for x, y in c.chunks([a, b], name):
        dot += float(x @ y)
        na += float(x @ x)
        nb += float(y @ y)
    cos = dot / (na * nb) ** 0.5 if na > 0 and nb > 0 else 1.0
    cos = max(-1.0, min(1.0, cos))
    if abs(cos) > 0.9995 or na == 0 or nb == 0:  # nearly (anti)parallel or a zero tensor: fall back to linear
        wa, wb = 1 - t, t
    else:
        theta = np.arccos(cos)
        wa, wb = np.sin((1 - t) * theta) / np.sin(theta), np.sin(t * theta) / np.sin(theta)
    return (lambda _b, blocks, pos: wa * blocks[0] + wb * blocks[1]), {"cosine": cos, "t": t}


def _t_for(name: str, t, depth: int) -> float:
    """`t` is a number, or a list read as a piecewise-linear gradient from the first layer to the last."""
    if not isinstance(t, (list, tuple)):
        return float(t)
    grid = [float(v) for v in t]
    layer = names.layer_of(name)
    if layer is None or depth <= 1 or len(grid) == 1:
        return float(np.mean(grid))
    return float(np.interp(layer / (depth - 1) * (len(grid) - 1), np.arange(len(grid)), grid))


def merge(job: ops.Job, p: dict, method: str) -> dict:
    specs = c.as_list(p["models"], "models")
    need_base = method in ("task_arithmetic", "ties", "dare", "breadcrumbs")
    if method == "slerp" and len(specs) != 2:
        raise ops.OperationError("slerp interpolates exactly two models")
    if len(specs) < (1 if need_base else 2):
        raise ops.OperationError(f"{method}: give at least {'one model and a base' if need_base else 'two models'}")
    if need_base and not p.get("base"):
        raise ops.OperationError(f"{method}: base is required")
    select = c.Selector(p)
    skipped: dict[str, str] = {}
    stats: dict[str, dict] = {}
    with ExitStack() as stack:
        cks = c.open_models(stack, specs)
        base = stack.enter_context(c.open_model(p["base"])) if need_base else None
        like_spec = p.get("like") or specs[0]
        like_path = c.resolve(like_spec)
        w = _weights(p, len(cks)) if method != "slerp" else None
        if method == "linear" and abs(float(w.sum())) < 1e-8 and p["normalize"]:
            raise ops.OperationError("linear: weights sum to zero; pass normalize=false to use them as given")
        t = p.get("t")
        if method == "slerp":
            try:
                ts = [float(v) for v in (t if isinstance(t, list) else [t])]
            except (TypeError, ValueError):
                raise ops.OperationError("t: expected a number or a list of numbers") from None
            if not ts or not all(0 <= v <= 1 for v in ts):
                raise ops.OperationError("t: values must lie in [0, 1]")
        depth = 1 + max((names.layer_of(n) or 0 for n in cks[0].tensors), default=0)
        others = cks + ([base] if base is not None else [])

        def edit(name, info, source):
            if not select(name, info):
                return None
            why = c.comparable(name, info, others)
            if why:
                skipped[name] = why
                return None
            if method == "linear":
                ww = w / w.sum() if p["normalize"] else w
                combine = lambda _b, blocks, pos: sum(wi * m for wi, m in zip(ww, blocks))
                extra = {}
            elif method == "slerp":
                combine, extra = _slerp_combiner(cks[0], cks[1], name, _t_for(name, t, depth))
            else:
                combine, extra = _delta_combiner(p, method, cks, base, name, info, w), {}
            values, st = _streamed(cks, base, source, name, info, combine)
            stats[name] = {**st, **extra}
            return values

        recipe = {"op": f"merge.{method}", "params": {k: v for k, v in p.items() if k not in ("out", "dry_run")},
                  "inputs": {"models": [str(k.path) for k in cks], "base": str(base.path) if base else None,
                             "like": str(like_path)}}
        result = apply_edit(like_path, p.get("out"), edit, recipe, dry_run=p["dry_run"], job=job)
    rels = [s["rel_change_vs_like"] for s in stats.values()]
    result.update({
        "method": method, "tensors_merged": len(stats), "tensors_changed": len(result["changed"]),
        "skipped": skipped,
        "rel_change_vs_like": {"median": float(np.median(rels)) if rels else 0.0, "max": max(rels, default=0.0)},
    })
    if method == "slerp":
        cos = [s["cosine"] for s in stats.values()]
        result["cosine"] = {"min": min(cos, default=1.0), "median": float(np.median(cos)) if cos else 1.0}
    if p.get("per_tensor"):
        result["per_tensor"] = stats
    return result


_MODELS = ops.Param("models", "json", "models to merge: a JSON list of paths (or cached Hugging Face ids)", required=True)
_WEIGHTS = ops.Param("weights", "json", "one weight per model (default: all 1)")
_BASE = ops.Param("base", "path", "the common ancestor the models were fine-tuned from", required=True)
_LIKE = ops.Param("like", "path", "model whose files, dtypes, config and tokenizer the output copies (default: the first model)",
                  advanced=True)
_LAMBDA = ops.Param("lambda", "float", "scale applied to the combined task vector", default=1.0)
_PER = ops.Param("per_tensor", "bool", "include per-tensor statistics in the result", default=False, advanced=True)
_TAIL = (_LIKE, *c.SELECT_PARAMS, _PER, *c.WRITE_PARAMS)


def _density(default: float) -> ops.Param:
    return ops.Param("density", "float", "fraction of each task vector's entries kept", default=default,
                     minimum=0.0, maximum=1.0)


@ops.operation("merge.linear", "Weighted average of two or more models", (
    _MODELS, _WEIGHTS,
    ops.Param("normalize", "bool", "divide by the sum of the weights", default=True, advanced=True), *_TAIL), writes=True)
def linear(job, p):
    return merge(job, p, "linear")


@ops.operation("merge.slerp", "Spherical interpolation between two models", (
    _MODELS,
    ops.Param("t", "json", "0 gives the first model, 1 the second; a list is a gradient from the first layer to the last",
              default=0.5), *_TAIL), writes=True)
def slerp(job, p):
    return merge(job, p, "slerp")


@ops.operation("merge.task_arithmetic", "Add weighted task vectors (model - base) to the base", (
    _MODELS, _BASE, _WEIGHTS, _LAMBDA,
    ops.Param("normalize", "bool", "divide by the sum of the weights", default=False, advanced=True), *_TAIL), writes=True)
def task_arithmetic(job, p):
    return merge(job, p, "task_arithmetic")


@ops.operation("merge.ties", "TIES: trim task vectors, elect signs, average the agreeing entries", (
    _MODELS, _BASE, _WEIGHTS, _density(0.2), _LAMBDA,
    ops.Param("normalize", "bool", "average over the models that agree with the elected sign (else sum)", default=True,
              advanced=True), *_TAIL), writes=True)
def ties(job, p):
    return merge(job, p, "ties")


@ops.operation("merge.dare", "DARE: randomly drop task-vector entries and rescale the rest", (
    _MODELS, _BASE, _WEIGHTS, _density(0.5), _LAMBDA,
    ops.Param("consensus", "bool", "also elect signs as TIES does (DARE-TIES)", default=False),
    ops.Param("rescale", "bool", "divide kept entries by the density", default=True, advanced=True),
    ops.Param("normalize", "bool", "divide by the (agreeing) weights", default=False, advanced=True),
    ops.Param("seed", "int", "seed of the drop masks", default=0), *_TAIL), writes=True)
def dare(job, p):
    return merge(job, p, "dare")


@ops.operation("merge.breadcrumbs", "Model Breadcrumbs: drop the smallest and the largest task-vector entries", (
    _MODELS, _BASE, _WEIGHTS, _density(0.9),
    ops.Param("gamma", "float", "fraction of the largest-magnitude entries dropped", default=0.01, minimum=0.0, maximum=1.0),
    _LAMBDA,
    ops.Param("normalize", "bool", "divide by the sum of the weights", default=False, advanced=True), *_TAIL), writes=True)
def breadcrumbs(job, p):
    return merge(job, p, "breadcrumbs")
