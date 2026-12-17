"""Theoretical limits of blind single-checkpoint watermark analysis, with numerical checks (experimental).

The mathematics is in docs/research/20-25. This package evaluates the bounds and tests them:

    from llmscan import ops
    ops.run("watermark.theory_bounds", {"parameters": 1.3e8, "amplitude": 0.005})
    ops.run("watermark.theory_channels", {"model": "path/to/model"})   # which nulls are testable here
    ops.run("watermark.theory_checks", {"model": "path/to/model"})     # numpy checks of the theorems
    ops.run("watermark.theory_leak", {"model": "path/to/model"})       # needs the runtime extra
    ops.run("watermark.theory_symmetries", {"model": "path/to/model"}) # needs the runtime extra

Nothing here writes weights. `theory_channels` returns an `Evidence` whose verdict is never
"no-evidence": Corollary 21.2b shows that no single-checkpoint method can justify it.
"""

from __future__ import annotations

import math

from llmscan import ops
from llmscan.checkpoint import open_checkpoint
from llmscan.safetensors_io import CheckpointError
from llmscan.watermark.theory import bounds, channels, checks

__all__ = ["bounds", "channels", "checks"]

_MODEL = ops.Param("model", "path", "model directory, .safetensors or .gguf file", required=True)
_SEED = ops.Param("seed", "int", "seed for the planted marks and noise", default=0, advanced=True)
_USERS = ops.Param("users", "float", "number of recipients a fingerprint must tell apart", default=2.0 ** 64, minimum=2, advanced=True)


def _open(path):
    try:
        return open_checkpoint(path)
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None


@ops.operation(
    "watermark.theory_bounds",
    "Evaluate the detection and removal limits for a mark of given size (no model needed).",
    [ops.Param("parameters", "float", "number of marked parameters n", required=True, minimum=1),
     ops.Param("amplitude", "float", "mark amplitude per parameter, relative to the clean spread sigma", required=True, minimum=0),
     ops.Param("bits", "int", "payload bits", default=64, minimum=1),
     ops.Param("noise", "float", "remover's Gaussian noise, relative to sigma", default=None, minimum=0),
     ops.Param("step", "float", "requantization step, relative to sigma", default=None, minimum=0),
     ops.Param("kl_per_token", "float", "KL between marked and clean next-token distributions, nats", default=None, minimum=0, advanced=True),
     _USERS],
    experimental=True,
)
def theory_bounds(job: ops.Job, p: dict) -> dict:
    """Peak memory: O(1)."""
    n, eps = p["parameters"], p["amplitude"]
    out = {"detection": bounds.spread_spectrum(n, eps, p["bits"]),
           "removal_blind_cost_ratio": n / math.log(p["users"])}
    if p["noise"]:
        out["noise_removal"] = bounds.noise_removal(n, eps, p["noise"], p["users"])
    if p["step"]:
        out["requantization"] = bounds.requantization(n / p["bits"], eps, p["step"])
    if p["kl_per_token"]:
        out["distillation"] = bounds.distillation(p["kl_per_token"], p["users"])
    out["reading"] = [
        "blind detection needs amplitude above blind_threshold even for a detector that knows the clean mean and spread (Theorem 21.3)",
        "no blind detector can exclude a training-noise fingerprint at any amplitude (Corollary 21.2b)",
        "removal is judged by the scheme's verifier, never by a detector (Theorem 23.7)",
    ]
    return out


@ops.operation(
    "watermark.theory_channels",
    "Survey a checkpoint's low-bit storage channels: uniform, deterministic or structured.",
    [_MODEL, ops.Param("tensors", "bool", "include one row per tensor", default=False, advanced=True)],
    experimental=True,
)
def theory_channels(job: ops.Job, p: dict) -> dict:
    """Peak memory: a few MiB (raw words are streamed in 1 MiB chunks)."""
    with _open(p["model"]) as ckpt:
        out = channels.survey(ckpt, job)
    if not p["tensors"]:
        out["tensors"] = [r for r in out["tensors"] if r["channel"] in ("structured", "deterministic")][:50]
    return out


@ops.operation(
    "watermark.theory_checks",
    "Test the theory's predictions on a real checkpoint by planting marks in memory (nothing is written).",
    [_MODEL, _SEED, ops.Param("sample", "int", "matrices to sample", default=8, minimum=1, maximum=64, advanced=True)],
    experimental=True,
)
def theory_checks(job: ops.Job, p: dict) -> dict:
    """Peak memory: about 6x the largest sampled matrix as float32, plus one n x n float64 Gram matrix."""
    with _open(p["model"]) as ckpt:
        try:
            results = checks.run_all(ckpt, job, p["seed"], p["sample"])
        except ValueError as e:
            raise ops.OperationError(str(e)) from None
    return {"model": p["model"], "seed": p["seed"],
            "summary": {r["id"]: r["pass"] for r in results}, "checks": results}


_TEXT = ops.Param("text", "path", "plain-text file to evaluate on (default: a short built-in passage)", default=None)


def _text(p: dict) -> str | None:
    if not p["text"]:
        return None
    try:
        with open(p["text"], encoding="utf-8") as f:
            return f.read()
    except OSError as e:
        raise ops.OperationError(str(e)) from None


@ops.operation(
    "watermark.theory_leak",
    "Measure what a dense mark and erasing noise cost in NLL, and how much a mark leaks per sampled token.",
    [_MODEL, _TEXT, ops.Param("tokens", "int", "evaluation tokens", default=1024, minimum=16), _SEED, _USERS],
    experimental=True, requires=("torch", "transformers"),
)
def theory_leak(job: ops.Job, p: dict) -> dict:
    """Peak memory: twice the model in float32, plus tokens x vocabulary float32."""
    from llmscan.watermark.theory import functional
    return functional.leak(p["model"], _text(p), p["tokens"], p["seed"], p["users"], job=job)


@ops.operation(
    "watermark.theory_symmetries",
    "Apply the function-preserving symmetries to a loaded Llama-layout model and measure the logit change.",
    [_MODEL, _TEXT, _SEED],
    experimental=True, requires=("torch", "transformers"),
)
def theory_symmetries(job: ops.Job, p: dict) -> dict:
    """Peak memory: twice the model in float32."""
    from llmscan.watermark.theory import functional
    return functional.symmetries(p["model"], _text(p), p["seed"], job)
