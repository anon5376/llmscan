"""Experimental removal-first interventions, not a watermark detector.

Use `remove(model, out, method="permute")` or the two registered operations.
No method can certify erasure without the unknown watermark's original verifier.
Peak memory is tensor-bounded, not checkpoint-bounded: see transforms.py.
"""
from __future__ import annotations

from llmscan import patch as _patch
import fnmatch
from pathlib import Path

from llmscan import ops
from llmscan.checkpoint import open_checkpoint
from llmscan.patch import apply_edit
from llmscan.safetensors_io import CheckpointError
from llmscan.watermark import Evidence
from .transforms import numeric_edit, symmetry_plan

VERSION = "0.1.0"


def evidence() -> Evidence:
    """Uncalibrated abstention: an intervention is not evidence of mark presence/erasure."""
    return Evidence(
        method="blind_removal", version=VERSION, verdict="insufficient-evidence", score=0.0,
        findings=["Transformed weights do not establish watermark removal.",
                  "No detection, localization or probability of erasure is estimated."],
        alternatives=["Input may be genuinely unmarked.",
                      "A watermark may survive in untouched weights, behavior, or transformation invariants.",
                      "An original verifier may align the reparameterized weights."],
        assumptions=["Original watermark verifier and capability evaluation are required to judge removal."])


COMMON = [
    ops.Param("model", "path", "local HF model directory or safetensors file", required=True),
    ops.Param("out", "path", "new checkpoint path (must not exist)"),
    ops.Param("seed", "int", "deterministic seed", default=0, minimum=0),
    ops.Param("dry_run", "bool", "compute changes without writing", default=False),
    ops.Param("max_tensor_mib", "float", "largest decoded tensor allowed; not total process RSS", default=1024.0,
              minimum=1e-6, maximum=1048576, advanced=True),
]


def _checkpoint(model):
    if Path(model).suffix.lower() == ".gguf":
        raise ops.OperationError("blind removal currently exports safetensors only; GGUF is unsupported")
    try:
        ckpt = open_checkpoint(model)
    except (OSError, CheckpointError) as exc:
        raise ops.OperationError(str(exc)) from None
    if ckpt.ignored:
        ckpt.close()
        raise ops.OperationError(f"the shared writer sets aside {', '.join(ckpt.ignored)}; "
                                 "refusing a partial transformation")
    return ckpt


def _result(result, targets, memory):
    result.update({"experimental": True, "evidence": evidence().to_dict(), "targeted_tensors": targets,
                   "memory": memory,
                   "limitations": ["No universal erasure claim; verifier may be symmetry-invariant.",
                                   "Untargeted tensor bytes and checkpoint metadata are preserved.",
                                   "Finite storage precision can break exact real-arithmetic symmetries.",
                                   "No resumable within-tensor computation; cancellation is checked between blocks/tensors."]})
    return result


@ops.operation(
    "watermark.blind_remove_symmetry",
    "Apply architecture-valid permutations, scalings, value-head or residual-stream rotations; does not certify erasure.",
    COMMON + [ops.Param("method", "choice", default="permute", choices=("permute", "scale", "rotate", "residual")),
              ops.Param("scale_power", "int", "power-of-two exponents drawn uniformly from [-p,p]",
                        default=1, minimum=0, maximum=8, advanced=True),
     _patch.UNDO_PARAM],
    writes=True, experimental=True)
@_patch.withholds_undo
def symmetry(job, p):
    job.check()
    with _checkpoint(p["model"]) as ckpt:
        edit, targets, architecture = symmetry_plan(ckpt, p["method"], p["seed"], p["scale_power"], p["max_tensor_mib"])
        largest = max(ckpt.tensors[n].numel * (8 if ckpt.tensors[n].dtype == "F64" else 4) for n in targets)
    recipe = {"operation": "watermark.blind_remove_symmetry", "version": VERSION,
              "architecture": architecture, **{k: p[k] for k in ("method", "seed", "scale_power")}}
    result = apply_edit(p["model"], p["out"], edit, recipe, p["dry_run"], job)
    return _result(result, targets, {"largest_decoded_tensor_bytes": largest,
                                    "working_memory": "O(N), N = largest edited tensor; writer/dry-run add tensor buffers"})


@ops.operation(
    "watermark.blind_remove_numeric",
    "Apply noise, requantization or randomized low-rank projection, optionally restoring row RMS.",
    COMMON + [ops.Param("method", "choice", default="noise", choices=("noise", "requantize", "lowrank")),
              ops.Param("pattern", "str", "glob selecting rank-2 tensors; '*' includes embeddings/output head", default="*"),
              ops.Param("strength", "float", "noise RMS ratio, or interpolation toward requantized/low-rank weights",
                        default=0.001, minimum=0.0, maximum=1.0),
              ops.Param("bits", "int", "signed symmetric rowwise requantization bits (stored dtype unchanged)",
                        default=8, minimum=2, maximum=16),
              ops.Param("rank", "int", "target rank for randomized projection", default=32, minimum=1, maximum=256),
              ops.Param("repair", "bool", "restore input row RMS; no teacher or training, no quality guarantee", default=False),
     _patch.UNDO_PARAM],
    writes=True, experimental=True)
@_patch.withholds_undo
def numeric(job, p):
    job.check()
    with _checkpoint(p["model"]) as ckpt:
        targets = [n for n, t in ckpt.tensors.items() if len(t.shape) == 2 and fnmatch.fnmatchcase(n, p["pattern"])]
        if not targets:
            raise ops.OperationError("pattern matches no rank-2 tensors")
        largest = 0
        for n in targets:
            t = ckpt.tensors[n]
            if t.dtype not in ("F16", "BF16", "F32", "F64"):
                raise ops.OperationError(f"{n}: unsupported dtype {t.dtype}")
            largest = max(largest, t.numel * (8 if t.dtype == "F64" else 4))
        if largest > p["max_tensor_mib"] * (1 << 20):
            raise ops.OperationError("decoded tensor exceeds max_tensor_mib; narrow pattern or raise explicit budget")
    edit = numeric_edit(p["method"], p["seed"], p["pattern"], p["strength"], p["bits"], p["rank"],
                        p["repair"], p["max_tensor_mib"], job)
    recipe = {"operation": "watermark.blind_remove_numeric", "version": VERSION,
              **{k: p[k] for k in ("method", "seed", "pattern", "strength", "bits", "rank", "repair")}}
    result = apply_edit(p["model"], p["out"], edit, recipe, p["dry_run"], job)
    return _result(result, sorted(targets), {"largest_decoded_tensor_bytes": largest,
        "working_memory": "O(N + (m+n)*(rank+8)) for lowrank, O(N) otherwise; writer/dry-run add tensor buffers"})


def remove(model, out=None, *, method="permute", job=None, **params) -> dict:
    """Validated API, same defaults/results as CLI `llmscan run watermark.blind_remove_*`."""
    operation = "symmetry" if method in ("permute", "scale", "rotate", "residual") else "numeric"
    return ops.run(f"watermark.blind_remove_{operation}",
                   {"model": model, "out": out, "method": method, **params}, job)


__all__ = ["remove", "evidence"]
