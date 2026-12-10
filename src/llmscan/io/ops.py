"""Operations for checkpoint formats: conversion, export, hashing and the support matrix."""

from __future__ import annotations

import json
import os
from pathlib import Path

from llmscan import atomic, ops
from llmscan.checkpoint import open_checkpoint
from llmscan.io import convert, hashing
from llmscan.io.formats import SUPPORT, support_matrix
from llmscan.safetensors_io import CheckpointError

_COMMON = [
    ops.Param("dry_run", "bool", "report what would be written (files, types, size) without writing", default=False),
    ops.Param("resume", "bool", "continue an interrupted run of the same command", default=True, advanced=True),
    ops.Param("workers", "int", "threads that encode pieces (results do not depend on it)", default=0,
              minimum=0, maximum=256, advanced=True),
    ops.Param("chunk_values", "int", "values decoded per piece; peak memory grows with it", default=convert.CHUNK,
              minimum=256, maximum=1 << 28, advanced=True),
]


def _workers(n: int) -> int:
    return n or min(8, os.cpu_count() or 1)


def _open(path: str):
    try:
        return open_checkpoint(path)
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None


def _guard(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None


def _to_safetensors(job: ops.Job, p: dict, require_gguf: bool | None) -> dict:
    with _open(p["model"]) as ckpt:
        is_gguf = getattr(ckpt, "layout", None) is not None
        if require_gguf is not None and is_gguf != require_gguf:
            raise ops.OperationError(f"{p['model']} is {'a GGUF file' if is_gguf else 'not a GGUF file'}; "
                                     f"use {'export.safetensors' if is_gguf else 'convert.precision'}")
        shard = int(p["max_shard_gb"] * (1 << 30)) if p.get("max_shard_gb") else None
        return _guard(convert.to_safetensors, ckpt, p["out"], dtype=p["dtype"], max_shard_bytes=shard,
                      config_from=p.get("config_from"), resume=p["resume"], workers=_workers(p["workers"]),
                      chunk=p["chunk_values"], report=job.report, dry_run=p["dry_run"])


@ops.operation(
    "convert.precision",
    "Rewrite a safetensors checkpoint in another float precision and/or shard size.",
    [ops.Param("model", "path", "model directory or .safetensors file", required=True),
     ops.Param("out", "path", "new directory, or a new .safetensors file", required=True),
     ops.Param("dtype", "choice", "precision of floating-point tensors (default: unchanged)",
               choices=convert.SAFETENSORS_FLOATS),
     ops.Param("max_shard_gb", "float", "split into shards of at most this size (default: one file)", minimum=0.0),
     *_COMMON],
    writes=True,
)
def precision(job: ops.Job, p: dict) -> dict:
    return _to_safetensors(job, p, require_gguf=False)


@ops.operation(
    "export.safetensors",
    "Dequantize a GGUF file into safetensors with Hugging Face tensor names.",
    [ops.Param("model", "path", ".gguf file", required=True),
     ops.Param("out", "path", "new directory, or a new .safetensors file", required=True),
     ops.Param("dtype", "choice", "precision of the written tensors", choices=convert.SAFETENSORS_FLOATS, default="F32"),
     ops.Param("config_from", "path", "model directory whose config and tokenizer files are copied into `out`"),
     ops.Param("max_shard_gb", "float", "split into shards of at most this size (default: one file)", minimum=0.0),
     *_COMMON],
    writes=True,
)
def export_safetensors(job: ops.Job, p: dict) -> dict:
    return _to_safetensors(job, p, require_gguf=True)


def _to_gguf(job: ops.Job, p: dict, require_gguf: bool) -> dict:
    with _open(p["model"]) as ckpt:
        is_gguf = getattr(ckpt, "layout", None) is not None
        if is_gguf != require_gguf:
            raise ops.OperationError(f"{p['model']} is {'a GGUF file' if is_gguf else 'not a GGUF file'}; "
                                     f"use {'convert.requantize' if is_gguf else 'export.gguf'}")
        return _guard(convert.to_gguf, ckpt, p["out"], dtype=p["dtype"], metadata_from=p.get("metadata_from"),
                      search=not p["fast"], resume=p["resume"], workers=_workers(p["workers"]),
                      chunk=p["chunk_values"], report=job.report, dry_run=p["dry_run"])


_FAST = ops.Param("fast", "bool", "K-quants: skip the scale search (about 8x faster, slightly higher error)",
                  default=False, advanced=True)


@ops.operation(
    "export.gguf",
    "Write a safetensors model (llama, qwen2, qwen3 layouts) as GGUF, optionally quantized.",
    [ops.Param("model", "path", "model directory with config.json", required=True),
     ops.Param("out", "path", "new .gguf file", required=True),
     ops.Param("dtype", "choice", "type of the weight matrices", choices=convert.GGUF_TARGETS, default="F16"),
     ops.Param("metadata_from", "path", "GGUF of the same model to take tokenizer and metadata from; "
               "without it llama.cpp cannot run the result"),
     _FAST, *_COMMON],
    writes=True,
)
def export_gguf(job: ops.Job, p: dict) -> dict:
    return _to_gguf(job, p, require_gguf=False)


@ops.operation(
    "convert.requantize",
    "Rewrite a GGUF file with its weight matrices in another type (F32, F16, BF16, Q8_0, Q4_K, ...).",
    [ops.Param("model", "path", ".gguf file", required=True),
     ops.Param("out", "path", "new .gguf file", required=True),
     ops.Param("dtype", "choice", "type of the weight matrices", choices=convert.GGUF_TARGETS, required=True),
     _FAST, *_COMMON],
    writes=True,
)
def requantize(job: ops.Job, p: dict) -> dict:
    return _to_gguf(job, p, require_gguf=True)


@ops.operation(
    "hash.tensors",
    "Digest every tensor (stored bytes, and optionally dtype-independent values) without loading the model.",
    [ops.Param("model", "path", "model directory, .safetensors or .gguf file", required=True),
     ops.Param("algorithm", "choice", "hash function", choices=hashing.ALGORITHMS, default="sha256"),
     ops.Param("values", "bool", "also digest decoded values, comparable across formats", default=True),
     ops.Param("files", "bool", "also digest each weight file", default=False),
     ops.Param("out", "path", "write the manifest to this new JSON file"),
     ops.Param("tensors", "bool", "include one record per tensor in the result", default=False, advanced=True),
     ops.Param("workers", "int", "threads (results do not depend on it)", default=0, minimum=0, maximum=256,
               advanced=True)],
)
def hash_tensors(job: ops.Job, p: dict) -> dict:
    with _open(p["model"]) as ckpt:
        m = _guard(hashing.manifest, ckpt, algorithm=p["algorithm"], values=p["values"], files=p["files"],
                   workers=_workers(p["workers"]), report=job.report)
    if p["out"]:
        out = Path(p["out"])
        if out.exists():
            raise ops.OperationError(f"{out} already exists")
        out.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_text(out, json.dumps(m, indent=1) + "\n")
    if not p["tensors"]:
        m = {k: v for k, v in m.items() if k != "tensors"}
    return m


@ops.operation(
    "hash.verify",
    "Check a checkpoint against a manifest written by hash.tensors.",
    [ops.Param("model", "path", "model directory, .safetensors or .gguf file", required=True),
     ops.Param("manifest", "path", "JSON manifest from hash.tensors", required=True),
     ops.Param("field", "choice", "bytes: identical storage; values: identical decoded values, matched by "
               "Hugging Face name (works across formats)", choices=("bytes", "values"), default="bytes"),
     ops.Param("workers", "int", "threads", default=0, minimum=0, maximum=256, advanced=True)],
)
def hash_verify(job: ops.Job, p: dict) -> dict:
    try:
        expected = json.loads(Path(p["manifest"]).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ops.OperationError(f"{p['manifest']}: {e}") from None
    with _open(p["model"]) as ckpt:
        return _guard(hashing.verify, ckpt, expected, field=p["field"], workers=_workers(p["workers"]),
                      report=job.report)


@ops.operation(
    "formats.support",
    "Which checkpoint formats and tensor types llmscan reads, decodes, edits and writes.",
    [ops.Param("model", "path", "optional checkpoint: report what is supported for its tensor types")],
)
def formats_support(job: ops.Job, p: dict) -> dict:
    out = {"formats": SUPPORT, "types": support_matrix()}
    if p["model"]:
        with _open(p["model"]) as ckpt:
            kinds: dict[str, int] = {}
            for t in ckpt.tensors.values():
                kinds[t.dtype] = kinds.get(t.dtype, 0) + 1
            fmt = "gguf" if getattr(ckpt, "layout", None) is not None else "safetensors"
            rows = {r["type"]: r for r in out["types"] if r["format"] == fmt}
            out["model"] = {"path": str(ckpt.path), "format": fmt,
                            "types": [{**rows.get(d, {"type": d, "format": fmt}), "tensors": n}
                                      for d, n in sorted(kinds.items())]}
    return out
