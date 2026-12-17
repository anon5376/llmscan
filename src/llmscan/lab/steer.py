"""Steering vectors: extract, combine, try at runtime, and write into the weights.

A steering vector is a direction in the residual stream. Adding it to a layer's output while the
model runs ("activation addition") or removing it from what layers write ("directional ablation")
are temporary. `steer.bake` makes either permanent when the weights can express it exactly.

Peak memory: the loaded model plus prompts x layers x d_model float64 during extraction.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from llmscan import ops
from llmscan.lab import bake as bk
from llmscan.lab import common as c
from llmscan.lab import intervene, vectors

VECTOR = ops.Param("vector", "path", "steering vector file (.npz) from steer.extract", required=True)
LAYER = ops.Param("layer", "int", "block whose output is steered (default: the layer the vector file suggests)", minimum=0)
MODE = ops.Param("mode", "choice", "add the vector to the layer's output, or remove its direction from what layers write",
                 default="add", choices=("add", "ablate"))
OUT = ops.Param("out", "path", "where to write the result (must not exist)")
DRY = ops.Param("dry_run", "bool", "report what would be written without writing", default=False)


def _split_stats(pos: np.ndarray, neg: np.ndarray, method: str, paired: bool) -> dict:
    """Fit on even-numbered prompts, score the projections of odd-numbered prompts."""
    if len(pos) < 4 or len(neg) < 4:
        return {}
    w = vectors.fit(pos[0::2], neg[0::2], method, paired)
    n = np.linalg.norm(w)
    if not n > 0:
        return {"held_out_auroc": 0.5, "held_out_d": 0.0}
    a, b = pos[1::2] @ (w / n), neg[1::2] @ (w / n)
    pooled = np.sqrt((a.var(ddof=1) * (len(a) - 1) + b.var(ddof=1) * (len(b) - 1)) / max(len(a) + len(b) - 2, 1))
    return {"held_out_auroc": float(c.auroc(a, b)), "held_out_d": float((a.mean() - b.mean()) / max(pooled, 1e-9))}


@ops.operation(
    "steer.extract",
    "Extract a steering vector at every layer from two sets of prompts (with and without a behaviour), and "
    "report how well it separates held-out prompts.",
    [c.MODEL, ops.Param("positive", "json", "prompts showing the behaviour (list or file)", required=True),
     ops.Param("negative", "json", "prompts without it (list or file)", required=True),
     ops.Param("method", "choice", "mean_diff: difference of means; pca: main axis of variation; lda: difference of "
               "means corrected for shared variance; probe: logistic-regression direction",
               default="mean_diff", choices=vectors.METHODS),
     ops.Param("position", "choice", "which token represents a prompt", default="last", choices=("last", "mean")),
     ops.Param("paired", "bool", "positive[i] and negative[i] are matched pairs (used by pca)", default=False, advanced=True),
     OUT, DRY, c.CHAT, *c.RUN],
    requires=c.REQUIRES, writes=True, experimental=True,
)
def extract(job: ops.Job, p: dict) -> dict:
    if not p["dry_run"] and not p["out"]:
        raise ops.OperationError("out is required unless dry_run is set")
    if p["out"] and (Path(p["out"]).exists() or Path(p["out"]).suffix != ".npz"):
        raise ops.OperationError(f"out: {p['out']} must be a new .npz file")
    m = c.get_model(p)
    pos, neg = (c.prompt_list(p[k], k, 2) for k in ("positive", "negative"))
    if p["paired"] and len(pos) != len(neg):
        raise ops.OperationError("paired needs the same number of positive and negative prompts")
    acts = []
    for i, item in enumerate(pos + neg):
        job.report(0.9 * i / (len(pos) + len(neg)), "recording activations")
        try:
            r = m.trace(item["prompt"], chat=p["chat"]).resid[1:]
        except ValueError as e:
            raise c.fail(e) from None
        acts.append(r[:, -1] if p["position"] == "last" else r.mean(1))
    x = np.stack(acts).astype(np.float64)  # [prompts, layers, d_model]
    xp, xn = x[:len(pos)], x[len(pos):]
    vecs, rows = [], []
    for l in range(m.arch.n_layers):
        job.report(0.9 + 0.1 * l / m.arch.n_layers, "fitting")
        v = vectors.fit(xp[:, l], xn[:, l], p["method"], p["paired"])
        vecs.append(v)
        delta = xp[:, l].mean(0) - xn[:, l].mean(0)
        row = {"layer": l, "norm": c.rnd(np.linalg.norm(v), 4),
               "relative_norm": c.rnd(np.linalg.norm(v) / np.linalg.norm(x[:, l], axis=-1).mean(), 4),
               "cosine_to_mean_diff": c.rnd(float(c.cosine(v.astype(np.float64), delta)), 4)}
        row |= {k: c.rnd(val, 4) for k, val in _split_stats(xp[:, l], xn[:, l], p["method"], p["paired"]).items()}
        rows.append(row)
    scored = [r for r in rows if "held_out_d" in r]
    # Suggest a layer in the middle half of the network with the largest held-out separation;
    # the last layers separate almost anything and steer poorly.
    mid = [r for r in scored if m.arch.n_layers // 4 <= r["layer"] < max(m.arch.n_layers * 3 // 4, m.arch.n_layers // 4 + 1)]
    suggested = max(mid, key=lambda r: r["held_out_d"])["layer"] if mid else m.arch.n_layers // 2
    meta = {"kind": "llmscan steering vector", "model": str(m.path), "method": p["method"], "position": p["position"],
            "chat": p["chat"], "paired": p["paired"], "positive": len(pos), "negative": len(neg),
            "d_model": m.arch.d_model, "layers": m.arch.n_layers, "suggested_layer": suggested}
    out = {"model": str(m.path), "method": p["method"], "method_note": vectors.METHOD_NOTES[p["method"]],
           "position": p["position"], "prompts": {"positive": len(pos), "negative": len(neg)},
           "suggested_layer": suggested, "layers": rows, "dry_run": p["dry_run"],
           "notes": ["vector length is the distance between the two class means along the direction, so scale 1 "
                     "moves an activation by one class separation. relative_norm compares it with the typical "
                     "activation norm at that layer.",
                     "held_out_* are fitted on even-numbered prompts and scored on odd-numbered ones. They measure "
                     "how well the direction separates the two prompt sets (a correlation). Whether adding it changes "
                     "behaviour is a separate, causal question: test it with steer.apply.",
                     "suggested_layer is the middle-half layer with the largest held-out separation, a starting "
                     "point only."]}
    if not p["dry_run"]:
        vectors.save(Path(p["out"]), np.stack(vecs), meta)
        out["output"] = p["out"]
    return out


def _same_space(files: list[str]) -> list[tuple[np.ndarray, dict]]:
    loaded = [vectors.load(f) for f in files]
    if len({v.shape for v, _ in loaded}) != 1:
        raise ops.OperationError("the vectors come from models of different shape: "
                                 + ", ".join(f"{f} {list(v.shape)}" for f, (v, _) in zip(files, loaded)))
    return loaded


def _cos_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return c.cosine(a.astype(np.float64), b.astype(np.float64))


@ops.operation(
    "steer.compose",
    "Combine steering vectors into one: a weighted sum, optionally after making each orthogonal to the earlier ones.",
    [ops.Param("vectors", "json", "list of steering vector files", required=True),
     ops.Param("weights", "json", "one weight per vector (default: all 1)"),
     ops.Param("orthogonalize", "bool", "remove from each vector its component along the earlier ones first",
               default=False, advanced=True), OUT, DRY],
    writes=True,
)
def compose(job: ops.Job, p: dict) -> dict:
    files = p["vectors"]
    if not isinstance(files, list) or len(files) < 1 or not all(isinstance(f, str) for f in files):
        raise ops.OperationError("vectors: expected a list of files")
    w = p["weights"] if p["weights"] is not None else [1.0] * len(files)
    if not isinstance(w, list) or len(w) != len(files) or not all(isinstance(x, (int, float)) and np.isfinite(x) for x in w):
        raise ops.OperationError("weights: expected one finite number per vector")
    if not p["dry_run"] and not p["out"]:
        raise ops.OperationError("out is required unless dry_run is set")
    loaded = _same_space(files)
    vs = [v.astype(np.float64) for v, _ in loaded]
    cos = [[c.rnd(float(np.mean(_cos_rows(a, b))), 4) for b in vs] for a in vs]
    if p["orthogonalize"]:
        basis: list[np.ndarray] = []
        for i, v in enumerate(vs):
            for u in basis:
                v = v - (v * u).sum(-1, keepdims=True) * u
            vs[i] = v
            basis.append(v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-30))
    total = sum(x * v for x, v in zip(w, vs))
    meta = {**loaded[0][1], "method": "compose", "parts": [{"file": f, "weight": x, "method": mt.get("method")}
                                                           for f, x, (_, mt) in zip(files, w, loaded)],
            "orthogonalize": p["orthogonalize"]}
    out = {"vectors": files, "weights": w, "mean_cosine_between_vectors": cos,
           "norm_per_layer": c.rnd(np.linalg.norm(total, axis=-1), 4), "dry_run": p["dry_run"],
           "notes": ["Vectors add linearly in the residual stream, but their effects on behaviour need not: "
                     "check the combination with steer.apply."]}
    if not p["dry_run"]:
        vectors.save(Path(p["out"]), total, meta)
        out["output"] = p["out"]
    return out


@ops.operation(
    "steer.interpolate",
    "Blend two steering vectors: t=0 gives the first, t=1 the second.",
    [ops.Param("a", "path", "first steering vector file", required=True),
     ops.Param("b", "path", "second steering vector file", required=True),
     ops.Param("t", "float", "blend position; outside 0..1 extrapolates", default=0.5),
     ops.Param("mode", "choice", "lerp: straight line; slerp: rotate the direction and blend the length",
               default="lerp", choices=("lerp", "slerp")), OUT, DRY],
    writes=True,
)
def interpolate(job: ops.Job, p: dict) -> dict:
    if not p["dry_run"] and not p["out"]:
        raise ops.OperationError("out is required unless dry_run is set")
    (a, ma), (b, _) = _same_space([p["a"], p["b"]])
    a, b, t = a.astype(np.float64), b.astype(np.float64), p["t"]
    if p["mode"] == "lerp":
        v = (1 - t) * a + t * b
    else:
        na, nb = np.linalg.norm(a, axis=-1, keepdims=True), np.linalg.norm(b, axis=-1, keepdims=True)
        ua, ub = a / np.maximum(na, 1e-30), b / np.maximum(nb, 1e-30)
        omega = np.arccos(np.clip((ua * ub).sum(-1, keepdims=True), -1, 1))
        so = np.sin(omega)
        flat = so < 1e-6  # (anti)parallel: the rotation is undefined, fall back to a straight line
        direction = np.where(flat, (1 - t) * ua + t * ub,
                             (np.sin((1 - t) * omega) * ua + np.sin(t * omega) * ub) / np.where(flat, 1, so))
        v = direction * ((1 - t) * na + t * nb)
    out = {"a": p["a"], "b": p["b"], "t": t, "mode": p["mode"], "cosine_a_b_per_layer": c.rnd(_cos_rows(a, b), 4),
           "norm_per_layer": c.rnd(np.linalg.norm(v, axis=-1), 4), "dry_run": p["dry_run"]}
    if not p["dry_run"]:
        vectors.save(Path(p["out"]), v, {**ma, "method": "interpolate", "parts": [p["a"], p["b"]], "t": t, "mode": p["mode"]})
        out["output"] = p["out"]
    return out


def _spec(p: dict, vec: np.ndarray, layer: int, scale: float) -> dict:
    if p["mode"] == "add":
        return {"type": "steer", "layer": layer, "vector": vec.tolist(), "scale": scale}
    return {"type": "ablate", "vector": vec.tolist(), "layers": "all"}


def _projection(m, item, p, specs, unit, layer):
    try:
        t = m.trace(item["prompt"], chat=p["chat"], interventions=specs)
    except ValueError as e:
        raise c.fail(e) from None
    return t, float(t.resid[layer + 1, -1] @ unit)


@ops.operation(
    "steer.apply",
    "Try a steering vector at runtime: ask the same questions with and without it at one or more strengths, and "
    "compare with random directions of the same length. No weights are changed.",
    [c.MODEL, VECTOR, intervene.PROMPTS, LAYER, MODE,
     ops.Param("scale", "float", "strength: multiples of the vector (add mode)", default=4.0),
     ops.Param("scales", "json", "list of strengths to sweep (overrides scale)"),
     ops.Param("controls", "int", "random directions of the same length to compare with", default=5, minimum=0, maximum=1000),
     c.TARGET, c.FOIL, c.CHAT, c.TOKENS, c.TOP, intervene.SEED, *c.RUN],
    requires=c.REQUIRES, experimental=True,
)
def apply(job: ops.Job, p: dict) -> dict:
    m = c.get_model(p)
    vec, layer, meta = vectors.at_layer(p["vector"], p["layer"])
    if vec.shape != (m.arch.d_model,) or layer >= m.arch.n_layers:
        raise ops.OperationError(f"the vector has width {vec.shape[0]} and this model has {m.arch.d_model}")
    scales = p["scales"] if p["scales"] is not None else [p["scale"]]
    if not isinstance(scales, list) or not scales or not all(isinstance(s, (int, float)) and np.isfinite(s) for s in scales):
        raise ops.OperationError("scales: expected a list of finite numbers")
    if p["mode"] == "ablate":
        scales = [1.0]
    items = c.with_targets(c.prompt_list(p["prompts"]), p)
    unit = vec / np.linalg.norm(vec)
    rng = np.random.default_rng(p["seed"])
    randoms = [r / np.linalg.norm(r) * np.linalg.norm(vec) for r in rng.standard_normal((p["controls"], len(vec)))]
    use_target = all(i.get("target") for i in items)
    steps = len(scales) * len(items)
    sweeps = []
    base = {}
    for si, scale in enumerate(scales):
        rows, eff, ctrl = [], [], [[] for _ in randoms]
        for i, item in enumerate(items):
            job.report((si * len(items) + i) / steps, f"strength {scale:g}")
            if i not in base:
                t0, p0 = _projection(m, item, p, [], unit, layer)
                base[i] = (t0, p0, intervene._answer(m, item, p, []))
            t0, p0, a0 = base[i]
            spec = [_spec(p, vec, layer, scale)]
            t1, p1 = _projection(m, item, p, spec, unit, layer)
            measure = (lambda t: c.behaviour(m, item, t.logits) - c.behaviour(m, item, t0.logits)) if use_target \
                else (lambda t: c.kl(t0.logits, t.logits))
            eff.append(measure(t1))
            for j, r in enumerate(randoms):
                ctrl[j].append(measure(_projection(m, item, p, [_spec(p, r.astype(np.float32), layer, scale)], unit, layer)[0]))
            rows.append({"prompt": item["prompt"], "before": c.side(m, t0, a0, item, p["top"]),
                         "after": c.side(m, t1, intervene._answer(m, item, p, spec), item, p["top"]),
                         "measurements": {**c.changes(m, t0, t1, p["top"]),
                                          "projection_on_vector": {"layer": layer, "before": c.rnd(p0, 4), "after": c.rnd(p1, 4)}}})
        e = float(np.mean(eff))
        row = {"scale": scale, "results": rows, "summary": intervene.summary(rows),
               "effect": {"measurement": ("change in " + c.behaviour_name(items[0])) if use_target
                          else "KL(before || after) of the next token, nats", "vector": c.rnd(e)}}
        if randoms:
            cm = [float(np.mean(x)) for x in ctrl]
            sd = float(np.std(cm, ddof=1)) if len(cm) > 1 else 0.0
            row["effect"] |= {"random_directions": {"count": len(cm), "mean": c.rnd(np.mean(cm)), "sd": c.rnd(sd), "effects": c.rnd(cm)},
                              "z_vs_random": c.rnd((e - np.mean(cm)) / sd) if sd > 0 else None,
                              "p_empirical": c.rnd((1 + sum(abs(x) >= abs(e) for x in cm)) / (len(cm) + 1))}
        sweeps.append(row)
    return {"model": str(m.path), "vector": p["vector"], "vector_method": meta.get("method"), "layer": layer,
            "mode": p["mode"], "vector_norm": c.rnd(np.linalg.norm(vec), 4), "sweep": sweeps,
            "notes": ["effect.vector is the measured change caused by this vector on these prompts; "
                      "random_directions is the same intervention with random directions of equal length. A vector "
                      "that does no more than random directions is acting through its size, not its direction.",
                      "p_empirical cannot go below 1 / (controls + 1). A changed answer shows the vector moves the "
                      "output; it does not show the vector is the model's own representation of the concept."]}


@ops.operation(
    "steer.bake",
    "Write a steering vector into a copy of the model's weights: add it permanently (needs an MLP output bias), "
    "or remove its direction from every layer's writes. Refused when the weights cannot express it exactly.",
    [c.MODEL, VECTOR, LAYER, MODE, ops.Param("scale", "float", "strength: multiples of the vector (add mode)", default=4.0),
     ops.Param("embeddings", "bool", "ablate mode: also remove the direction from the embeddings (untied models only)",
               default=False, advanced=True),
     ops.Param("verify", "json", "prompts on which to compare the written model with the runtime intervention"),
     OUT, DRY, *c.RUN],
    writes=True, experimental=True,
)
def bake(job: ops.Job, p: dict) -> dict:
    vec, layer, _ = vectors.at_layer(p["vector"], p["layer"])
    spec = _spec(p, vec, layer, p["scale"])
    if p["mode"] == "ablate" and p["embeddings"]:
        spec["embeddings"] = True
    recipe = {"op": "steer.bake", "vector": str(p["vector"]), "layer": layer, "mode": p["mode"],
              "scale": p["scale"] if p["mode"] == "add" else None, "embeddings": p["embeddings"], "interventions": [spec]}
    return _bake(job, p, [spec], recipe)


def _bake(job: ops.Job, p: dict, specs: list[dict], recipe: dict) -> dict:
    out = bk.bake(p["model"], specs, p["out"], p["dry_run"], job, recipe)
    if p["verify"] is not None and not p["dry_run"]:
        out["verification"] = bk.verify(p, p["model"], p["out"], specs, c.prompt_list(p["verify"], "verify"), job)
    return out


@ops.operation(
    "lab.bake",
    "Write runtime interventions (neuron and head scaling, directional ablation, steering) into a copy of the "
    "model's weights. Refused when the weights cannot express an intervention exactly.",
    [c.MODEL, intervene.INTERVENTIONS,
     ops.Param("verify", "json", "prompts on which to compare the written model with the runtime intervention"),
     OUT, DRY, *c.RUN],
    writes=True, experimental=True,
)
def bake_interventions(job: ops.Job, p: dict) -> dict:
    specs = vectors.resolve(p["interventions"])
    return _bake(job, p, specs, {"op": "lab.bake", "interventions": specs})
