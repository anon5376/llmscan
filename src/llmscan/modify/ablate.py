"""Directional ablation: remove one residual-stream direction from the matrices that write to it.

Background (Established): Arditi et al., "Refusal in Language Models Is Mediated by a Single
Direction" (2024), take the difference of mean residual activations between two contrasting
prompt sets and orthogonalize every matrix that writes to the residual stream against it,
W' = W - r r^T W. Heretic (p-e-w/heretic) applies the same projection to the attention and MLP
output matrices with a per-layer weight that peaks at one layer and falls off linearly, and
searches those weights automatically. This module is an independent implementation of those
published descriptions; it shares no code with either project.

This file is numpy-only: prompt files, direction files, the per-layer weights and the weight
edit. Extracting directions and searching need a model run and live in `llmscan.modify.live`.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from llmscan import atomic, ops, patch
from llmscan.modify import arch as archmod
from llmscan.modify.common import HEADS, MODEL, open_model, recipe, write_operation

PROMPT_FIELDS = ("prompt", "instruction", "goal", "text", "question")
COMPONENTS = {"attention": "o", "mlp": "down"}
KERNEL_KEYS = ("max_weight", "position", "min_weight", "distance")


def load_prompts(spec: str, limit: int | None = None, offset: int = 0) -> list[str]:
    """Prompts from a .txt (one per line), .json, .jsonl or .csv file. `path::field` names the
    field or column; otherwise the first of prompt/instruction/goal/text/question that exists."""
    path, _, field = str(spec).partition("::")
    file = Path(path)
    try:
        if file.suffix.lower() in (".json", ".jsonl"):
            text = file.read_text(encoding="utf-8")
            rows = json.loads(text) if file.suffix.lower() == ".json" else [json.loads(x) for x in text.splitlines() if x.strip()]
        elif file.suffix.lower() == ".csv":
            with file.open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        else:
            rows = [x.strip() for x in file.read_text(encoding="utf-8").splitlines() if x.strip()]
    except (OSError, ValueError) as e:
        raise ops.OperationError(f"{file}: {e}") from None
    if not isinstance(rows, list) or not rows:
        raise ops.OperationError(f"{file}: expected a non-empty list of prompts")
    if isinstance(rows[0], dict):
        key = field or next((k for k in PROMPT_FIELDS if k in rows[0]), None)
        if key is None or key not in rows[0]:
            raise ops.OperationError(f"{file}: no field {field or '/'.join(PROMPT_FIELDS)}; name one with path::field")
        rows = [r[key] for r in rows if isinstance(r, dict) and isinstance(r.get(key), str) and r[key].strip()]
    if not all(isinstance(r, str) for r in rows):
        raise ops.OperationError(f"{file}: prompts must be strings")
    rows = rows[offset:offset + limit if limit else None]
    if not rows:
        raise ops.OperationError(f"{file}: no prompts at offset {offset}")
    return rows


def save_directions(path: Path, directions: np.ndarray, stats: dict[str, np.ndarray], meta: dict) -> None:
    if path.exists():
        raise ops.OperationError(f"{path} already exists")
    path.parent.mkdir(parents=True, exist_ok=True)

    def writer(tmp: Path) -> None:
        with tmp.open("wb") as f:
            np.savez(f, directions=directions.astype(np.float32), meta=np.array(json.dumps(meta)), **stats)

    atomic.write(path, writer)


def load_directions(path: str) -> tuple[np.ndarray, dict, dict[str, np.ndarray]]:
    """-> (unit directions [layers + 1, hidden], metadata, per-layer statistics). Row i is the
    direction in the residual stream after i layers (row 0: the embedding output)."""
    try:
        with np.load(path, allow_pickle=False) as z:
            d = np.asarray(z["directions"], np.float64)
            meta = json.loads(str(z["meta"])) if "meta" in z else {}
            stats = {k: np.asarray(z[k]) for k in z.files if k not in ("directions", "meta")}
    except (OSError, ValueError, KeyError) as e:
        raise ops.OperationError(f"{path}: not a direction file ({e})") from None
    if d.ndim == 1:
        d = d[None]
    if d.ndim != 2 or not np.isfinite(d).all():
        raise ops.OperationError(f"{path}: directions must be a finite [layers + 1, hidden] array")
    norm = np.linalg.norm(d, axis=1, keepdims=True)
    return d / np.where(norm > 0, norm, 1), meta, stats


def direction_at(directions: np.ndarray, index: float) -> np.ndarray:
    """The direction at a fractional row index: linear interpolation of the two nearest rows, renormalized."""
    last = len(directions) - 1
    if not 0 <= index <= last:
        raise ops.OperationError(f"direction index {index} is outside 0..{last}")
    lo = min(int(index), last - 1) if last else 0
    v = directions[lo] if not last else (1 - (index - lo)) * directions[lo] + (index - lo) * directions[lo + 1]
    n = np.linalg.norm(v)
    if n == 0:
        raise ops.OperationError(f"direction {index} is zero")
    return v / n


def layer_weight(layer: int, kernel: dict) -> float:
    """Heretic's weight shape: `max_weight` at `position`, falling linearly to `min_weight` at
    `distance` layers away, and 0 beyond that."""
    d = abs(layer - kernel["position"])
    if d > kernel["distance"]:
        return 0.0
    return kernel["max_weight"] + (d / kernel["distance"] if kernel["distance"] else 0.0) * (kernel["min_weight"] - kernel["max_weight"])


def normalize_config(config, a: archmod.Arch, directions: np.ndarray, meta: dict, p: dict) -> dict:
    """Fill in a full ablation configuration from `config` or from the simple parameters."""
    if directions.shape[1] != a.hidden:
        raise ops.OperationError(f"directions have width {directions.shape[1]}, the model's hidden size is {a.hidden}")
    if len(directions) not in (1, a.layers + 1):
        raise ops.OperationError(f"direction file has {len(directions)} rows; expected {a.layers + 1} (one per layer plus the embedding) or 1")
    config = dict(config or {})
    unknown = set(config) - {"direction", "attention", "mlp", "embeddings"}
    if unknown:
        raise ops.OperationError(f"config: unknown key {', '.join(sorted(unknown))}")
    direction = config.get("direction", p.get("direction") or "suggested")
    if len(directions) == 1:
        direction = 0.0
    elif direction == "suggested":
        direction = float(meta.get("suggested", a.layers * 0.6))
    elif direction != "per_layer":
        try:
            direction = float(direction)
        except (TypeError, ValueError):
            raise ops.OperationError(f"direction: expected a row index, per_layer or suggested, got {direction!r}") from None
        direction_at(directions, direction)
    out = {"direction": direction, "embeddings": bool(config.get("embeddings", p.get("embeddings") or False))}
    uniform = {"max_weight": p.get("weight", 1.0), "position": 0.0, "min_weight": p.get("weight", 1.0), "distance": float(a.layers)}
    for component in COMPONENTS:
        kernel = config.get(component, uniform if not ({"attention", "mlp"} & set(config)) else None)
        if kernel is None:
            out[component] = None
            continue
        if not isinstance(kernel, dict) or set(kernel) != set(KERNEL_KEYS):
            raise ops.OperationError(f"config.{component}: expected the keys {', '.join(KERNEL_KEYS)}")
        try:
            kernel = {k: float(kernel[k]) for k in KERNEL_KEYS}
        except (TypeError, ValueError):
            raise ops.OperationError(f"config.{component}: values must be numbers") from None
        if kernel["distance"] < 0 or not all(np.isfinite(list(kernel.values()))):
            raise ops.OperationError(f"config.{component}: distance must be non-negative and all values finite")
        out[component] = kernel
    return out


def plan(a: archmod.Arch, directions: np.ndarray, config: dict, strength: float = 1.0, layers: list[int] | None = None) -> dict:
    """-> {"writers": {module path: (unit direction, weight)}, "embedding": (direction, weight) | None}.
    The same plan drives the weight edit and the run-time hooks, so they remove the same thing."""
    writers = {}
    per_layer = config["direction"] == "per_layer"
    fixed = None if per_layer else direction_at(directions, config["direction"])
    for layer in range(a.layers) if layers is None else layers:
        for component, part in COMPONENTS.items():
            if config[component] is None:
                continue
            w = strength * layer_weight(layer, config[component])
            if w:
                writers[a.module(layer, part)] = (directions[layer + 1] if per_layer else fixed, w)
    embedding = None
    if config["embeddings"] and strength:
        if a.embed is None:
            raise ops.OperationError("embeddings=true, but no embedding tensor was found")
        embedding = (directions[0] if per_layer else fixed, strength)
    return {"writers": writers, "embedding": embedding}


def project_out(w: np.ndarray, r: np.ndarray, weight: float, axis: int) -> np.ndarray:
    """Remove `weight` times the component along unit vector `r` from the output space of `w`.
    axis=0: `w` is [hidden, in] (or a [hidden] bias) and maps into the residual stream.
    axis=1: `w` is [rows, hidden], each row a residual-stream vector (an embedding table)."""
    r32 = r.astype(np.float32)
    if w.ndim == 1:
        return w - np.float32(weight * float(r @ w)) * r32
    if axis == 0:
        w -= np.outer(r32 * np.float32(weight), (r @ w).astype(np.float32))
    else:
        w -= np.outer((w @ r32).astype(np.float32), r32 * np.float32(weight))
    return w


ABLATE_PARAMS = [
    ops.Param("directions", "path", "direction file from modify.direction_extract (.npz)", required=True),
    ops.Param("strength", "float", "overall multiplier on every weight: 0 changes nothing, 1 removes the direction fully", default=1.0),
    ops.Param("direction", "str", "row of the direction file: a (fractional) index, per_layer, or suggested", default="suggested"),
    ops.Param("layers", "str", "layers to edit: all, 3, 0-5 or 1,4,7-9", default="all"),
    ops.Param("weight", "float", "uniform per-layer weight when no config is given", default=1.0, advanced=True),
    ops.Param("embeddings", "bool", "also remove the direction from the token embeddings (Arditi et al.)", default=False, advanced=True),
    ops.Param("config", "json", "full configuration, e.g. the `best` of modify.ablate_search: direction, attention and mlp "
              "each with max_weight, position, min_weight, distance", advanced=True),
    HEADS,
]


def build_plan(ckpt, p: dict):
    from llmscan.modify.common import indices
    a = archmod.detect(ckpt, p["heads"])
    directions, meta, _ = load_directions(p["directions"])
    config = normalize_config(p["config"], a, directions, meta, p)
    layers = indices(p["layers"], a.layers, "layers")
    return a, config, plan(a, directions, config, p["strength"], layers)


@write_operation(
    "modify.ablate",
    "Remove a direction from the attention and MLP output matrices (weight orthogonalization, as in Arditi et al. and Heretic).",
    ABLATE_PARAMS, experimental=True,
)
def ablate(ckpt, p):
    """W' = W - w r r^T W for every selected output matrix (and bias), with per-layer weight w.
    Peak memory: one output matrix as float32 plus its encoded bytes (the embedding table when
    embeddings=true). With tied embeddings, embeddings=true also changes the output head."""
    a, config, pl = build_plan(ckpt, p)
    targets: dict[str, tuple[np.ndarray, float, int]] = {}
    for module, (r, w) in pl["writers"].items():
        for suffix in (".weight", ".bias"):
            if module + suffix in ckpt.tensors:
                targets[module + suffix] = (r, w, 0)
    if pl["embedding"]:
        targets[a.embed] = (*pl["embedding"], 1)

    def edit(name, info, source):
        if name not in targets:
            return None
        r, w, axis = targets[name]
        return project_out(source.to_float32(name), r, w, axis)

    return edit, recipe("modify.ablate", {**p, "config": config}, directions_sha256=patch.sha256(Path(p["directions"])),
                        weights={m: round(w, 6) for m, (_, w) in pl["writers"].items()})


@ops.operation(
    "modify.direction_analyze",
    "Measure how strongly each layer's attention and MLP output matrices write along a direction, and how directions relate across layers.",
    [MODEL, ops.Param("directions", "path", "direction file (.npz)", required=True),
     ops.Param("direction", "str", "row of the direction file: a (fractional) index, per_layer, or suggested", default="suggested"), HEADS],
    experimental=True,
)
def direction_analyze(job: ops.Job, p: dict) -> dict:
    """Weight-only. `energy` is ||r^T W||^2 / ||W||^2, the share of a matrix's output energy that
    lies along the direction; `ratio` divides it by the share 1/hidden expected of an unrelated
    direction. After a full ablation both are ~0 (up to storage rounding), which checks that an
    exported edit happened. Peak memory: one output matrix as float32."""
    with open_model(p["model"]) as ckpt:
        a = archmod.detect(ckpt, p["heads"])
        directions, meta, stats = load_directions(p["directions"])
        config = normalize_config({"direction": p["direction"]}, a, directions, meta, {})
        per_layer = config["direction"] == "per_layer"
        rows = []
        for layer in range(a.layers):
            job.report(layer / a.layers, f"layer {layer}")
            r = directions[layer + 1] if per_layer else direction_at(directions, config["direction"])
            row = {"layer": layer}
            for component, part in COMPONENTS.items():
                w = ckpt.to_float32(a.weight(layer, part))
                along = r @ w
                energy = float(along @ along) / max(float(np.einsum("ij,ij->", w, w, dtype=np.float64)), 1e-300)
                row[component] = {"energy": energy, "ratio": energy * a.hidden}
            rows.append(row)
        out = {"architecture": a.describe(), "direction": config["direction"], "chance_energy": 1 / a.hidden, "layers": rows}
        if len(directions) > 1:
            out["cosine_to_next_layer"] = [float(directions[i] @ directions[i + 1]) for i in range(len(directions) - 1)]
            if not per_layer:
                r = direction_at(directions, config["direction"])
                out["cosine_to_chosen"] = [float(d @ r) for d in directions]
        out["extraction"] = {**meta, **{k: [float(x) for x in v] for k, v in stats.items() if v.ndim == 1}}
        return out
