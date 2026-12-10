"""Quantization-aware analysis: what each tensor loses on a given number grid.

`compress.quant_error`  rounds every selected tensor to each grid and back, and reports the
                        round-trip error per tensor and in total. Nothing is written.
`compress.quantize`     writes a copy whose selected matrices hold the rounded values, stored
                        in the original dtype ("fake quantization"), so the effect on behaviour
                        can be measured with the normal runtime. The file is not smaller.

Grids:
  bf16      bfloat16 (8-bit exponent, 7-bit mantissa), round to nearest even
  f16       IEEE half precision; values beyond 65504 overflow to infinity and are counted
  int8      symmetric 8-bit, one scale for the tensor (absmax / 127)
  int8_row  symmetric 8-bit, one scale per output row
  int4_row  symmetric 4-bit (levels -7..7), one scale per output row
  q8_0      GGUF Q8_0: blocks of 32, scale absmax / 127 stored as f16 (8.5 bits per weight)
  q4_0      GGUF Q4_0: blocks of 32, scale (signed max) / -8 stored as f16, levels -8..7 (4.5 bpw)
  nf4       bitsandbytes NF4: blocks of 64 scaled by absmax, 16 normal-quantile levels

Peak memory: one tensor as float32 plus one rounded float32 copy (and the encoded bytes when writing).
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from llmscan import names, ops
from llmscan.io import encode
from llmscan.merge import _common as c
from llmscan.patch import apply_edit

NF4_LEVELS = np.array([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
    -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
    0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
], np.float32)
BITS = {"bf16": 16, "f16": 16, "int8": 8, "int8_row": 8, "int4_row": 4, "q8_0": 8.5, "q4_0": 4.5, "nf4": 4.5}
GRIDS = tuple(BITS)


def _blocks(w: np.ndarray, size: int) -> tuple[np.ndarray, int]:
    flat = w.reshape(-1)
    pad = -flat.size % size
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, np.float32)])
    return flat.reshape(-1, size), w.size


def _f16(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return x.astype(np.float16).astype(np.float32)


def _symmetric(w: np.ndarray, levels: int, axis) -> np.ndarray:
    scale = np.max(np.abs(w), axis=axis, keepdims=True) / levels
    scale[scale == 0] = 1.0
    return (np.clip(np.rint(w / scale), -levels, levels) * scale).astype(np.float32)


def roundtrip(w: np.ndarray, grid: str) -> np.ndarray:
    """`w` (float32) rounded to `grid` and decoded back to float32, in the same shape."""
    if grid == "bf16":
        return (np.frombuffer(encode(w, "BF16"), "<u2").astype(np.uint32) << 16).view(np.float32).reshape(w.shape)
    if grid == "f16":
        return _f16(w)
    if grid == "int8":
        return _symmetric(w, 127, None)
    rows = w if w.ndim == 2 else w.reshape(1, -1)
    if grid == "int8_row":
        return _symmetric(rows, 127, 1).reshape(w.shape)
    if grid == "int4_row":
        return _symmetric(rows, 7, 1).reshape(w.shape)
    if grid == "q8_0":
        b, n = _blocks(w, 32)
        d = np.max(np.abs(b), axis=1, keepdims=True) / 127
        inv = np.divide(1.0, d, out=np.zeros_like(d), where=d != 0)
        x = b * inv
        q = np.sign(x) * np.floor(np.abs(x) + 0.5)  # C roundf, as ggml does
        return (q * _f16(d)).reshape(-1)[:n].reshape(w.shape).astype(np.float32)
    if grid == "q4_0":
        b, n = _blocks(w, 32)
        idx = np.argmax(np.abs(b), axis=1)
        d = b[np.arange(len(b)), idx][:, None] / -8
        inv = np.divide(1.0, d, out=np.zeros_like(d), where=d != 0)
        q = np.minimum(15, np.trunc(b * inv + 8.5)) - 8  # ggml quantize_row_q4_0_ref
        return (q * _f16(d)).reshape(-1)[:n].reshape(w.shape).astype(np.float32)
    if grid == "nf4":
        b, n = _blocks(w, 64)
        scale = np.max(np.abs(b), axis=1, keepdims=True)
        scale[scale == 0] = 1.0
        x = b / scale
        mid = (NF4_LEVELS[1:] + NF4_LEVELS[:-1]) / 2
        return (NF4_LEVELS[np.searchsorted(mid, x)] * scale).reshape(-1)[:n].reshape(w.shape).astype(np.float32)
    raise ops.OperationError(f"unknown grid {grid!r}; choose from {', '.join(GRIDS)}")


def _error(w: np.ndarray, q: np.ndarray) -> dict:
    finite = np.isfinite(q)
    overflow = int(q.size - np.count_nonzero(finite))
    d = np.where(finite, q.astype(np.float64) - w, 0.0)
    err, ref = float((d * d).sum()), float((w.astype(np.float64) ** 2).sum())
    out = {"rel_error": c.rel(err ** 0.5, ref ** 0.5), "max_abs_error": float(np.max(np.abs(d))) if d.size else 0.0,
           "snr_db": float(10 * np.log10(ref / err)) if err > 0 and ref > 0 else None, "_err": err, "_ref": ref}
    if overflow:
        out["overflow"] = overflow
    return out


@ops.operation("compress.quant_error", "Measure the round-trip error of each tensor on BF16, F16, int8 and 4-bit grids", (
    ops.Param("model", "path", "model to analyse", required=True),
    ops.Param("grids", "json", f"grids to test, from: {', '.join(GRIDS)}", default=list(GRIDS)),
    ops.Param("worst", "int", "how many of the worst tensors to list per grid", default=5, minimum=0, advanced=True),
    ops.Param("per_tensor", "bool", "include the full per-tensor table", default=False),
    *c.SELECT_PARAMS))
def quant_error(job, p):
    grids = c.as_list(p["grids"], "grids")
    for g in grids:
        if g not in GRIDS:
            raise ops.OperationError(f"unknown grid {g!r}; choose from {', '.join(GRIDS)}")
    select = c.Selector(p)
    rows = []
    with c.open_model(p["model"]) as ck:
        todo = [n for n, t in ck.tensors.items() if select(n, t)]
        total = sum(ck.tensors[n].numel for n in todo) or 1
        done = 0
        for name in todo:
            job.report(done / total, name)
            done += ck.tensors[name].numel
            w = ck.to_float32(name)
            row = {"name": name, "dtype": ck.tensors[name].dtype, "shape": list(w.shape),
                   "kind": names.canonical_kind(names.kind_of(name)), "numel": int(w.size)}
            for g in grids:
                row[g] = _error(w, roundtrip(w, g))
            rows.append(row)
    summary = {}
    for g in grids:
        err = sum(r[g].pop("_err") for r in rows)
        ref = sum(r[g].pop("_ref") for r in rows)
        by_kind = defaultdict(list)
        for r in rows:
            by_kind[r["kind"]].append(r[g]["rel_error"])
        worst = sorted(rows, key=lambda r: -r[g]["rel_error"])[:p["worst"]]
        summary[g] = {
            "bits_per_weight": BITS[g], "rel_error": c.rel(err ** 0.5, ref ** 0.5),
            "max_abs_error": max((r[g]["max_abs_error"] for r in rows), default=0.0),
            "overflow": sum(r[g].get("overflow", 0) for r in rows),
            "exact_tensors": sum(r[g]["rel_error"] == 0 for r in rows),
            "median_rel_error_by_kind": {k: float(np.median(v)) for k, v in sorted(by_kind.items())},
            "worst": [{"name": r["name"], "rel_error": r[g]["rel_error"]} for r in worst],
        }
    out = {"model": str(p["model"]), "tensors": len(rows), "grids": summary}
    if p["per_tensor"]:
        out["per_tensor"] = rows
    return out


@ops.operation("compress.quantize", "Round weights to a quantization grid, stored in the original dtype, to measure its effect", (
    ops.Param("model", "path", "model to round", required=True),
    ops.Param("grid", "choice", "target grid", required=True, choices=GRIDS),
    *c.SELECT_PARAMS, *c.WRITE_PARAMS), writes=True)
def quantize(job, p):
    """Selects all matrices (including embeddings) unless narrowed; vectors stay as they are, as in GGUF."""
    select = c.Selector(p, matrices_only=True)
    path = c.resolve(p["model"])
    acc = {"err": 0.0, "ref": 0.0, "n": 0, "overflow": 0}

    def edit(name, info, source):
        if not select(name, info):
            return None
        w = source.to_float32(name)
        q = roundtrip(w, p["grid"])
        e = _error(w, q)
        acc["err"] += e["_err"]
        acc["ref"] += e["_ref"]
        acc["n"] += 1
        acc["overflow"] += e.get("overflow", 0)
        return None if np.array_equal(q, w) else q

    recipe = {"op": "compress.quantize", "params": {k: v for k, v in p.items() if k not in ("out", "dry_run")},
              "inputs": {"model": str(path)}}
    result = apply_edit(path, p.get("out"), edit, recipe, dry_run=p["dry_run"], job=job)
    result.update({"grid": p["grid"], "bits_per_weight": BITS[p["grid"]], "tensors_selected": acc["n"],
                   "rel_error": c.rel(acc["err"] ** 0.5, acc["ref"] ** 0.5), "overflow": acc["overflow"]})
    return result
