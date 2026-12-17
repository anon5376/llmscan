"""Low-rank compression of weights or fine-tune deltas, and LoRA extraction / application.

`compress.lowrank`       replace each selected matrix W by its best rank-r approximation
                         (truncated SVD, Eckart-Young), or with `base` given, by
                         base + rank-r approximation of (W - base).
`compress.extract_lora`  factor each matrix delta (model - base) as B A with rank r and save a
                         PEFT-compatible LoRA adapter (adapter_model.safetensors + adapter_config.json).
`compress.apply_lora`    add a LoRA adapter's B A (times alpha / r) into a copy of the base weights.

The truncated SVD comes from the float64 Gram matrix on the smaller side of the matrix, so the
extra memory is min(m, n)^2 doubles. Peak memory per tensor: the matrix (or delta) as float32,
the result as float32, the encoded bytes, and the Gram matrix and its eigenvectors.
`compress.lowrank` keeps shapes and dtypes: the file is not smaller, the result reports the
parameter count a factored store would need. `extract_lora` writes the factors themselves.
"""

from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from llmscan import atomic, names, ops
from llmscan.merge import _common as c
from llmscan.merge.diff import delta_f32
from llmscan.patch import apply_edit
from llmscan.safetensors_io import Checkpoint, CheckpointError


def _pick_rank(s: np.ndarray, rank: int | None, energy: float | None) -> int:
    if rank is not None:
        return min(rank, len(s))
    e = np.cumsum(s ** 2)
    return int(min(len(s), np.searchsorted(e / e[-1], energy) + 1)) if e[-1] > 0 else 0


def _project(d: np.ndarray, vectors: np.ndarray, on_columns: bool, r: int) -> np.ndarray:
    """Best rank-r approximation of `d`: its projection onto the top-r singular subspace."""
    v = vectors[:, :r]
    out = np.empty_like(d)
    if on_columns:
        proj = (v @ v.T)
        step = max(1, c.CHUNK // max(1, d.shape[1]))
        for i in range(0, d.shape[0], step):
            out[i:i + step] = d[i:i + step].astype(np.float64) @ proj
    else:
        vt = v.T
        step = max(1, c.CHUNK // max(1, d.shape[0]))
        for j in range(0, d.shape[1], step):
            out[:, j:j + step] = v @ (vt @ d[:, j:j + step].astype(np.float64))
    return out


def _rank_params(p: dict) -> tuple[int | None, float | None]:
    if (p.get("rank") is None) == (p.get("energy") is None):
        raise ops.OperationError("give exactly one of rank and energy")
    return p.get("rank"), p.get("energy")


@ops.operation("compress.lowrank", "Replace matrices (or their change from a base) by a low-rank approximation", (
    ops.Param("model", "path", "model to compress", required=True),
    ops.Param("base", "path", "if given, approximate only the change from this base"),
    ops.Param("rank", "int", "rank kept per matrix", minimum=0),
    ops.Param("energy", "float", "instead of a rank: keep the smallest rank holding this fraction of squared singular values",
              minimum=0.0, maximum=1.0),
    *c.SELECT_PARAMS, *c.WRITE_PARAMS), writes=True)
def lowrank(job, p):
    rank, energy = _rank_params(p)
    select = c.Selector(p, matrices_only=True, skip_token_matrices=True)
    stats: dict[str, dict] = {}
    skipped: dict[str, str] = {}
    with ExitStack() as stack:
        path = c.resolve(p["model"])
        base = stack.enter_context(c.open_model(p["base"])) if p.get("base") else None

        def edit(name, info, source):
            if not select(name, info):
                return None
            if base is not None:
                why = c.comparable(name, info, [base])
                if why:
                    skipped[name] = why
                    return None
                d = delta_f32(source, base, name, info)
                if not d.any():
                    return None
            else:
                d = source.to_float32(name)
            s, vectors, on_columns = c.gram_spectrum(d)
            r = _pick_rank(s, rank, energy)
            total = float((s ** 2).sum())
            kept = float((s[:r] ** 2).sum())
            stats[name] = {"rank": r, "full_rank": int(min(d.shape)), "energy_kept": c.rel(kept, total),
                           "rel_error": c.rel(max(total - kept, 0.0) ** 0.5, total ** 0.5),
                           "factored_params": r * (d.shape[0] + d.shape[1]), "dense_params": int(d.size)}
            if r >= min(d.shape):
                return None
            approx = _project(d, vectors, on_columns, r)
            del d
            if base is not None:
                pos = 0
                flat = approx.reshape(-1)
                for (b,) in c.chunks([base], name):
                    flat[pos:pos + b.size] += b
                    pos += b.size
            return approx

        recipe = {"op": "compress.lowrank", "params": {k: v for k, v in p.items() if k not in ("out", "dry_run")},
                  "inputs": {"model": str(path), "base": str(base.path) if base else None}}
        result = apply_edit(path, p.get("out"), edit, recipe, dry_run=p["dry_run"], job=job)
    dense = sum(s["dense_params"] for s in stats.values())
    factored = sum(min(s["factored_params"], s["dense_params"]) for s in stats.values())
    result.update({
        "of": "delta from base" if p.get("base") else "weights", "tensors": len(stats),
        "median_rank": float(np.median([s["rank"] for s in stats.values()])) if stats else 0,
        "median_rel_error": float(np.median([s["rel_error"] for s in stats.values()])) if stats else 0,
        "dense_params": dense, "factored_params": factored, "factored_ratio": c.rel(factored, dense),
        "skipped": skipped, "per_tensor": stats,
    })
    return result


@ops.operation("compress.extract_lora", "Extract a LoRA adapter (PEFT format) from the difference between a fine-tune and its base", (
    ops.Param("model", "path", "the fine-tuned model", required=True),
    ops.Param("base", "path", "the model it was fine-tuned from", required=True),
    ops.Param("out", "path", "output adapter directory (must not exist)"),
    ops.Param("rank", "int", "LoRA rank", default=16, minimum=1),
    ops.Param("dry_run", "bool", "report the captured energy without writing", default=False),
    *c.SELECT_PARAMS), writes=True)
def extract_lora(job, p):
    """delta = U S V^T; lora_B = U_r sqrt(S_r), lora_A = sqrt(S_r) V_r^T, lora_alpha = r (scale 1).

    Only linear-layer weight matrices are captured (PEFT has no adapter for norms and biases);
    embeddings and the output head are left out unless selected. Everything else that differs is
    listed under `not_captured`. Peak memory: the factors of all captured matrices
    (r (m + n) float32 each) plus one delta and its Gram matrix.
    """
    select = c.Selector(p, matrices_only=True, skip_token_matrices=True)
    rank = p["rank"]
    out = Path(p["out"]) if p.get("out") else None
    if not p["dry_run"]:
        if out is None:
            raise ops.OperationError("out is required unless dry_run is set")
        if out.exists() or out.is_symlink():
            raise ops.OperationError(f"{out} already exists; llmscan never overwrites")
    factors: dict[str, np.ndarray] = {}
    stats: dict[str, dict] = {}
    not_captured: dict[str, float] = {}
    captured_sq = total_sq = 0.0
    with ExitStack() as stack:
        model, base = c.open_models(stack, [p["model"], p["base"]])
        todo = [(n, t) for n, t in model.tensors.items() if t.dtype in c.FLOAT_DTYPES and t.numel]
        size = sum(t.numel for _, t in todo) or 1
        done = 0
        for name, info in todo:
            job.report(done / size, name)
            done += info.numel
            if c.comparable(name, info, [base]):
                not_captured[name] = float("nan")
                continue
            usable = select(name, info) and name.endswith(".weight")
            if not usable:
                sq = sum(float((a - b) @ (a - b)) for a, b in c.chunks([model, base], name))
                if sq > 0:
                    not_captured[name] = sq ** 0.5
                    total_sq += sq
                continue
            d = delta_f32(model, base, name, info)
            if not d.any():
                continue
            s, vectors, on_columns = c.gram_spectrum(d)
            r = min(rank, len(s))
            keep = s[:r] > s[0] * 1e-7
            sv, vec = s[:r][keep], vectors[:, :r][:, keep]
            other = (d.astype(np.float64) @ vec if on_columns else d.astype(np.float64).T @ vec) / sv  # the other side's vectors
            u, v = (other, vec) if on_columns else (vec, other)
            root = np.sqrt(sv)
            b_mat = np.zeros((d.shape[0], rank), np.float32)
            a_mat = np.zeros((rank, d.shape[1]), np.float32)
            b_mat[:, :len(sv)] = u * root
            a_mat[:len(sv)] = (v * root).T
            module = name[:-len(".weight")]
            factors[f"base_model.model.{module}.lora_A.weight"] = a_mat
            factors[f"base_model.model.{module}.lora_B.weight"] = b_mat
            tot, kept = float((s ** 2).sum()), float((sv ** 2).sum())
            stats[name] = {"energy_kept": c.rel(kept, tot), "rel_error": c.rel(max(tot - kept, 0.0) ** 0.5, tot ** 0.5),
                           "stable_rank": c.spectrum_stats(s)["stable_rank"]}
            captured_sq += kept
            total_sq += tot
        base_path = str(base.path)
    modules = sorted(n[:-len(".weight")] for n in stats)
    result = {
        "dry_run": p["dry_run"], "rank": rank, "modules": len(modules),
        "adapter_params": int(sum(a.size for a in factors.values())),
        "energy_captured": c.rel(captured_sq, total_sq),
        "rel_error_of_full_delta": c.rel(max(total_sq - captured_sq, 0.0) ** 0.5, total_sq ** 0.5),
        "median_energy_kept": float(np.median([s["energy_kept"] for s in stats.values()])) if stats else 0.0,
        "not_captured": not_captured, "per_tensor": stats,
    }
    if p["dry_run"]:
        return result
    config = {
        "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base_path, "r": rank,
        "lora_alpha": rank, "lora_dropout": 0.0, "bias": "none", "fan_in_fan_out": False, "inference_mode": True,
        "target_modules": modules, "modules_to_save": None, "use_rslora": False, "use_dora": False,
        "init_lora_weights": True,
    }
    out.mkdir(parents=True)
    c.write_safetensors(out / "adapter_model.safetensors", factors, {"format": "pt"})
    atomic.write_text(out / "adapter_config.json", json.dumps(config, indent=2) + "\n")
    atomic.write_text(out / "llmscan-lora.json", json.dumps({
        "op": "compress.extract_lora", "params": {k: v for k, v in p.items() if k not in ("out", "dry_run")},
        "energy_captured": result["energy_captured"], "not_captured": sorted(not_captured)}, indent=2) + "\n")
    result["output"] = str(out)
    return result


@ops.operation("compress.apply_lora", "Merge a LoRA adapter (PEFT format) into a copy of the base weights", (
    ops.Param("model", "path", "the base model", required=True),
    ops.Param("adapter", "path", "adapter directory, or its adapter_model.safetensors", required=True),
    ops.Param("scale", "float", "strength: 1 applies the adapter as trained, 0 leaves the base unchanged", default=1.0),
    *c.WRITE_PARAMS), writes=True)
def apply_lora(job, p):
    """W' = W + scale * (alpha / r) * B A for each adapted module. Peak memory: one matrix as float64."""
    adapter = c.resolve(p["adapter"])
    folder = adapter if adapter.is_dir() else adapter.parent
    file = adapter / "adapter_model.safetensors" if adapter.is_dir() else adapter
    try:
        cfg = json.loads((folder / "adapter_config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cfg = {}
    if cfg.get("use_dora"):
        raise ops.OperationError("DoRA adapters are not supported")
    try:
        lora = Checkpoint(file)
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None
    pairs: dict[str, dict[str, str]] = {}
    for key in lora.tensors:
        for part in ("lora_A", "lora_B"):
            marker = f".{part}."
            if marker in key:
                module = key.split(marker)[0].removeprefix("base_model.model.")
                pairs.setdefault(module + ".weight", {})[part] = key
    if not pairs:
        raise ops.OperationError(f"{file}: no lora_A / lora_B tensors found")
    used: dict[str, float] = {}
    path = c.resolve(p["model"])
    with lora:
        def edit(name, info, source):
            pair = pairs.get(name)
            if not pair or len(pair) != 2:
                return None
            a, b = lora.to_float64(pair["lora_A"]), lora.to_float64(pair["lora_B"])
            r = a.shape[0]
            if (b.shape[0], a.shape[1]) != info.shape or b.shape[1] != r:
                raise ops.OperationError(f"{name}: adapter shapes {b.shape} x {a.shape} do not fit {info.shape}")
            module = name[:-len(".weight")]
            alpha = (cfg.get("alpha_pattern") or {}).get(module, cfg.get("lora_alpha", r))
            scale = p["scale"] * alpha / (r ** 0.5 if cfg.get("use_rslora") else r)
            used[name] = scale
            if scale == 0:
                return None
            return source.to_float64(name) + scale * (b @ a)

        recipe = {"op": "compress.apply_lora", "params": {k: v for k, v in p.items() if k not in ("out", "dry_run")},
                  "inputs": {"model": str(path), "adapter": str(file)}}
        result = apply_edit(path, p.get("out"), edit, recipe, dry_run=p["dry_run"], job=job)
    missing = sorted(set(pairs) - set(used))
    result.update({"modules_applied": len(used), "modules_missing_from_model": missing})
    return result
