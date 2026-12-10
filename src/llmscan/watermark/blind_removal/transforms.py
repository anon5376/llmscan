"""Tensor-at-a-time research edits; no reference model or runtime dependency.

Peak edit memory: O(N) for one tensor of N entries, plus O((m+n)k) for a
rank-k projection. Writer/dry-run add their own tensor-sized buffers. These
are not out-of-core *within* a tensor: max_tensor_mib rejects oversized edits.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
from pathlib import Path

import numpy as np

from llmscan import ops


def rng_for(seed: int, name: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}:{name}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], "little"))


def values(source, name, max_tensor_mib):
    info = source.tensors[name]
    size = 8 if info.dtype == "F64" else 4
    if info.numel * size > max_tensor_mib * (1 << 20):
        raise ops.OperationError(f"{name}: decoded tensor exceeds max_tensor_mib; raise the explicit budget")
    x = source.to_float64(name) if size == 8 else source.to_float32(name)
    if not np.isfinite(x).all():
        raise ops.OperationError(f"{name}: nonfinite values are not supported")
    return x.copy()


def _shape(ckpt, name, shape):
    if name not in ckpt.tensors or ckpt.tensors[name].shape != tuple(shape):
        raise ops.OperationError(f"incomplete/unsupported architecture: expected {name} with shape {tuple(shape)}")


def symmetry_plan(ckpt, method: str, seed: int, scale_power: int, max_tensor_mib: float):
    """Return callback + architecture-aware coverage without holding weight tensors.

    Permutation: gated Llama/Qwen2 or GPT-NeoX MLPs. Scaling: gated up/down
    only. Rotation: Llama/Qwen2 value heads, shared correctly across GQA heads.
    Attention rotations are independent 2D rotations, not Haar full rotations.
    """
    config_path = (ckpt.path if ckpt.path.is_dir() else ckpt.path.parent) / "config.json"
    try:
        cfg = json.loads(config_path.read_text())
        model_type = cfg["model_type"]
        hidden, layers = int(cfg["hidden_size"]), int(cfg["num_hidden_layers"])
        intermediate = int(cfg["intermediate_size"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ops.OperationError(f"symmetry requires a valid local Hugging Face config.json: {exc}") from None
    if model_type not in ("llama", "qwen2", "qwen3", "gpt_neox") or min(hidden, layers, intermediate) <= 0:
        raise ops.OperationError("supported symmetry architectures: llama, qwen2, qwen3, gpt_neox")
    if method == "residual":
        return _residual_plan(ckpt, cfg, seed, max_tensor_mib)
    gated = model_type != "gpt_neox"
    if not gated and method != "permute":
        raise ops.OperationError("GPT-NeoX supports MLP permutation only: GELU is not positively homogeneous and fused QKV value rotation is not implemented")
    if gated and cfg.get("hidden_act", "silu") != "silu":
        raise ops.OperationError("only SiLU gated MLP configurations have been checked")
    if cfg.get("pretraining_tp", 1) != 1:
        raise ops.OperationError("pretraining_tp != 1 has not been validated")
    plans = {}
    for layer in range(layers):
        prefix = f"model.layers.{layer}" if gated else f"gpt_neox.layers.{layer}"
        if method in ("permute", "scale"):
            group = prefix + ".mlp."
            ins = ("gate_proj", "up_proj") if gated else ("dense_h_to_4h",)
            out = "down_proj" if gated else "dense_4h_to_h"
            for part in ins:
                _shape(ckpt, group + part + ".weight", (intermediate, hidden))
            _shape(ckpt, group + out + ".weight", (hidden, intermediate))
            for part in (*ins, out):
                if group + part + ".bias" in ckpt.tensors:
                    _shape(ckpt, group + part + ".bias", (hidden if part == out else intermediate,))
            for part in ins:
                if method == "scale" and part != "up_proj":
                    continue
                plans[group + part + ".weight"] = (method, group, 0, intermediate, False)
                if group + part + ".bias" in ckpt.tensors:
                    plans[group + part + ".bias"] = (method, group, 0, intermediate, False)
            plans[group + out + ".weight"] = (method, group, 1, intermediate, True)
        elif method == "rotate":
            try:
                heads = int(cfg["num_attention_heads"])
                kv = int(cfg.get("num_key_value_heads", heads))
                dim = int(cfg.get("head_dim", hidden // heads))
                if heads <= 0 or kv <= 0 or heads % kv or dim <= 0 or dim % 2:
                    raise ValueError
            except (ValueError, TypeError, KeyError, ZeroDivisionError):
                raise ops.OperationError("rotation requires even head_dim and num_heads divisible by num_kv_heads") from None
            group = prefix + ".self_attn."
            _shape(ckpt, group + "v_proj.weight", (kv * dim, hidden))
            _shape(ckpt, group + "o_proj.weight", (hidden, heads * dim))
            plans[group + "v_proj.weight"] = (method, group, 0, (heads, kv, dim), False)
            if group + "v_proj.bias" in ckpt.tensors:
                _shape(ckpt, group + "v_proj.bias", (kv * dim,))
                plans[group + "v_proj.bias"] = (method, group, 0, (heads, kv, dim), False)
            plans[group + "o_proj.weight"] = (method, group, 1, (heads, kv, dim), True)
        else:
            raise ops.OperationError(f"unknown symmetry {method}")
    for name in plans:
        info = ckpt.tensors[name]
        if info.dtype not in ("F16", "BF16", "F32", "F64"):
            raise ops.OperationError(f"{name}: unsupported storage dtype {info.dtype}")
        if info.numel * (8 if info.dtype == "F64" else 4) > max_tensor_mib * (1 << 20):
            raise ops.OperationError(f"{name}: decoded tensor exceeds max_tensor_mib")

    def edit(name, info, source):
        if name not in plans:
            return None
        method, group, axis, dimensions, reciprocal = plans[name]
        rng = rng_for(seed, group)
        x = values(source, name, max_tensor_mib)
        if method == "permute":
            return np.take(x, rng.permutation(dimensions), axis=axis)
        if method == "scale":
            powers = rng.integers(-scale_power, scale_power + 1, size=dimensions)
            scale = np.exp2(-powers if reciprocal else powers).astype(x.dtype)
            x *= scale.reshape((-1, 1) if x.ndim == 2 and axis == 0 else (-1,))
        else:
            heads, kv, dim = dimensions
            angles = rng.uniform(-np.pi, np.pi, (kv, dim // 2))
            count = heads if reciprocal else kv
            view = np.moveaxis(x, axis, 0)
            for head in range(count):
                kv_head = head // (heads // kv) if reciprocal else head
                c = np.cos(angles[kv_head]).astype(x.dtype)
                s = np.sin(angles[kv_head]).astype(x.dtype)
                if view.ndim == 2:
                    c, s = c[:, None], s[:, None]
                a = view[head * dim:(head + 1) * dim:2].copy()
                b = view[head * dim + 1:(head + 1) * dim:2].copy()
                view[head * dim:(head + 1) * dim:2] = c * a - s * b
                view[head * dim + 1:(head + 1) * dim:2] = s * a + c * b
        _finite_storage(x, info.dtype, name)
        return x

    return edit, sorted(plans), model_type


def _residual_plan(ckpt, cfg, seed, max_tensor_mib):
    """Rotate the residual stream by one Haar-random orthogonal Q after folding RMSNorm gains
    into the following linear maps (the computational-invariance construction of SliceGPT and
    QuaRot). Needs untied input/output embeddings: with tied weights the folded final-norm gain
    would have to differ between the embedding and the head, which one stored tensor cannot do.
    Peak memory: Q (d*d float64) plus one tensor and its product."""
    if cfg["model_type"] == "gpt_neox":
        raise ops.OperationError("residual rotation needs RMSNorm; GPT-NeoX LayerNorm mean-centering is not handled")
    if cfg.get("tie_word_embeddings", False):
        raise ops.OperationError("residual rotation needs untied embeddings (tie_word_embeddings=false)")
    hidden, layers = int(cfg["hidden_size"]), int(cfg["num_hidden_layers"])
    plans = {"model.embed_tokens.weight": ("right", None), "model.norm.weight": ("ones", None),
             "lm_head.weight": ("right", "model.norm.weight")}
    for i in range(layers):
        p = f"model.layers.{i}."
        for part in ("q_proj", "k_proj", "v_proj"):
            plans[p + f"self_attn.{part}.weight"] = ("right", p + "input_layernorm.weight")
        for part in ("gate_proj", "up_proj"):
            plans[p + f"mlp.{part}.weight"] = ("right", p + "post_attention_layernorm.weight")
        for part in ("self_attn.o_proj", "mlp.down_proj"):
            plans[p + part + ".weight"] = ("left", None)
            if p + part + ".bias" in ckpt.tensors:
                plans[p + part + ".bias"] = ("left", None)
        plans[p + "input_layernorm.weight"] = ("ones", None)
        plans[p + "post_attention_layernorm.weight"] = ("ones", None)
    for name, (kind, _) in plans.items():
        if name not in ckpt.tensors:
            raise ops.OperationError(f"incomplete/unsupported architecture: missing {name}")
        shape = ckpt.tensors[name].shape
        ok = {"right": len(shape) == 2 and shape[1] == hidden, "left": shape[0] == hidden,
              "ones": shape == (hidden,)}[kind]
        if not ok:
            raise ops.OperationError(f"{name}: shape {shape} does not act on the residual dimension {hidden}")
        info = ckpt.tensors[name]
        if info.dtype not in ("F16", "BF16", "F32", "F64"):
            raise ops.OperationError(f"{name}: unsupported storage dtype {info.dtype}")
        if info.numel * (8 if info.dtype == "F64" else 4) > max_tensor_mib * (1 << 20):
            raise ops.OperationError(f"{name}: decoded tensor exceeds max_tensor_mib")
    for name in ckpt.tensors:
        if name not in plans and name.endswith(".weight") and ckpt.tensors[name].shape[-1:] == (hidden,) \
                and "q_norm" not in name and "k_norm" not in name:
            raise ops.OperationError(f"{name} reads the residual stream but has no rotation rule")
    cache = {}

    def rotation():
        if "q" not in cache:
            a = rng_for(seed, "residual").standard_normal((hidden, hidden))
            q, r = np.linalg.qr(a)
            cache["q"] = q * np.sign(np.diag(r))  # Haar measure on O(d)
        return cache["q"]

    def edit(name, info, source):
        if name not in plans:
            return None
        kind, gain = plans[name]
        x = values(source, name, max_tensor_mib)
        if kind == "ones":
            return np.ones_like(x)
        q = rotation().astype(x.dtype)
        if kind == "right":
            if gain is not None:
                x *= values(source, gain, max_tensor_mib)[None, :]
            x = x @ q
        else:
            x = q.T @ x
        _finite_storage(x, info.dtype, name)
        return x

    return edit, sorted(plans), cfg["model_type"]


def _finite_storage(x, dtype, name):
    # Conservative BF16 limit; exact encoding remains the shared writer's job.
    limit = {"F16": 65504., "BF16": 3.3895313892515355e38,
             "F32": np.finfo(np.float32).max, "F64": np.finfo(np.float64).max}[dtype]
    if not np.isfinite(x).all() or np.max(np.abs(x), initial=0) > limit:
        raise ops.OperationError(f"{name}: transformation would overflow {dtype}")


def numeric_edit(method, seed, pattern, strength, bits, rank, repair, max_tensor_mib, job):
    """Noise/requantization/randomized rank projection of selected rank-2 weights.

    Repair restores source row RMS; it is a model-free consistency constraint,
    not a distillation/self-training algorithm or a promise of better quality.
    Randomized projection uses one power iteration with intermediate QR.
    Peak arrays O(N + (m+n)*(rank+8)); budget excludes writer/BLAS workspace.
    """
    def edit(name, info, source):
        if len(info.shape) != 2 or not fnmatch.fnmatchcase(name, pattern):
            return None
        if info.dtype not in ("F16", "BF16", "F32", "F64"):
            raise ops.OperationError(f"{name}: unsupported storage dtype {info.dtype}")
        x = values(source, name, max_tensor_mib)
        if not x.size:
            return x
        rng = rng_for(seed, name)
        if method == "lowrank":
            if rank >= min(x.shape) or strength == 0:
                return x
            k = min(rank + 8, min(x.shape))
            omega = rng.standard_normal((x.shape[1], k)).astype(x.dtype)
            q, _ = np.linalg.qr(x @ omega, mode="reduced")
            job.check()
            z, _ = np.linalg.qr(x.T @ q, mode="reduced")
            q, _ = np.linalg.qr(x @ z, mode="reduced")
            b = q.T @ x
            u, _, _ = np.linalg.svd(b, full_matrices=False)
            q = q @ u[:, :rank]
            b = q.T @ x
            for start in range(0, len(x), 128):
                job.check()
                rows = x[start:start + 128]
                norm = np.linalg.norm(rows.astype(np.float64), axis=1) if repair else None
                rows *= 1 - strength
                rows += strength * (q[start:start + 128] @ b)
                if repair:
                    _repair(rows, norm)
        elif method in ("noise", "requantize"):
            for start in range(0, len(x), 128):
                job.check()
                rows = x[start:start + 128]
                norm = np.linalg.norm(rows.astype(np.float64), axis=1)
                if method == "noise":
                    sigma = (norm / np.sqrt(x.shape[1]) * strength).astype(x.dtype)
                    rows += rng.standard_normal(rows.shape).astype(x.dtype) * sigma[:, None]
                else:
                    step = np.max(np.abs(rows), axis=1) / ((1 << (bits - 1)) - 1)
                    step[step == 0] = 1
                    target = np.rint(rows / step[:, None]) * step[:, None]
                    rows += strength * (target - rows)
                if repair:
                    _repair(rows, norm)
        else:
            raise ops.OperationError(f"unknown numeric method {method}")
        _finite_storage(x, info.dtype, name)
        return x
    return edit


def _repair(rows, norm):
    modified = np.linalg.norm(rows.astype(np.float64), axis=1)
    scale = np.divide(norm, modified, out=np.ones_like(norm), where=modified != 0)
    rows *= scale.astype(rows.dtype)[:, None]
