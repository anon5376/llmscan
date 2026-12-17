"""Identifying information outside the trained weight values, and how to remove it.

Operations (all experimental until another team validates them):

  watermark.forensics.scan    every channel that could hold a per-download identifier, with its state
  watermark.forensics.diff    which channels differ between copies of the same release
  watermark.forensics.scrub   write a canonical copy and prove it is the same model
  watermark.forensics.verify  compare two checkpoints: tensors, configuration and outputs
  watermark.forensics.plant   research fixture: plant an identifier in one channel
  watermark.forensics.permute_units    research fixture: identifier in the order of MLP hidden units
  watermark.forensics.canonical_units  sort MLP hidden units into a value-determined order

Research notes: docs/research/61-serialization-channels.md.
"""

from __future__ import annotations

from llmscan import patch as _patch
from pathlib import Path

from llmscan import ops
from llmscan.safetensors_io import CheckpointError
from llmscan.watermark.forensics import plant as _plant
from llmscan.watermark.forensics import scan as _scan
from llmscan.watermark.forensics import scrub as _scrub
from llmscan.watermark.forensics import symmetry as _symmetry

MODEL = ops.Param("model", "path", "model directory, .safetensors or .gguf file", required=True)


@ops.operation(
    "watermark.forensics.scan",
    "Report every place outside the weight values that could hold a per-download identifier.",
    [MODEL,
     ops.Param("values", "bool", "also read every tensor for NaN payloads, zero signs and unused precision", default=True),
     ops.Param("all", "bool", "list canonical channels too, not only variable and anomalous ones", default=False, advanced=True)],
    experimental=True,
)
def scan_op(job: ops.Job, p: dict) -> dict:
    """Peak memory: one file header or parsed JSON file (tokenizer.json dominates) plus 8 MiB chunks."""
    try:
        findings, loc = _scan.scan_path(Path(p["model"]), job, p["values"])
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None
    ev = _scan.evidence(findings, loc)
    counts = {s: sum(f.state == s for f in findings) for s in ("anomalous", "variable", "canonical")}
    shown = findings if p["all"] else [f for f in findings if f.state != "canonical"]
    order = {"anomalous": 0, "variable": 1, "canonical": 2}
    return {"model": str(p["model"]), "channels": counts,
            "findings": [f.to_dict() for f in sorted(shown, key=lambda f: order[f.state])],
            "evidence": ev.to_dict()}


@ops.operation(
    "watermark.forensics.diff",
    "Compare copies of the same release channel by channel; any difference is a per-copy channel.",
    [ops.Param("models", "json", "list of two or more paths (directories or weight files of one format)", required=True)],
    experimental=True,
)
def diff_op(job: ops.Job, p: dict) -> dict:
    """Peak memory: one file header or parsed JSON file plus 8 MiB chunks; every byte of every copy is hashed once."""
    paths = p["models"]
    if not isinstance(paths, list) or len(paths) < 2 or not all(isinstance(x, str) for x in paths):
        raise ops.OperationError("models: expected a JSON list of two or more paths")
    try:
        sigs = []
        for i, path in enumerate(paths):
            job.report(i / len(paths), path)
            sigs.append(_scan.signature(Path(path), job))
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None
    d = _scan.diff_signatures(sigs)
    distributed = [c for c in d["channels"] if c not in d["environment_channels"]]
    ev = _scan.evidence([], {t: 1.0 for t in d["tensors"]}, distributed + [f"tensor values: {t}" for t in d["tensors"][:20]])
    if d["identical"]:
        ev.verdict, ev.findings = "no-evidence", ["every compared channel is byte-identical across the copies"]
    elif not distributed and not d["tensors"]:
        ev.verdict, ev.score = "no-evidence", 0.0
    if d["environment_channels"]:
        ev.findings.append("differs, but changes whenever a copy is made (cp -r, extraction, a second download), so it is not counted: "
                           + ", ".join(d["environment_channels"]))
    return {"copies": len(paths), **d, "evidence": ev.to_dict()}


@ops.operation(
    "watermark.forensics.scrub",
    "Write a canonical copy with the non-weight identifier channels removed, and verify it is the same model.",
    [MODEL,
     ops.Param("out", "path", "where to write the copy (must not exist)", required=True),
     ops.Param("level", "choice", "layout: re-serialize only; standard: also drop unread content; strict: also documentation and -0",
               default="standard", choices=_scrub.LEVELS),
     ops.Param("verify", "choice", "compare the copy with the source: tensors (always), outputs when the runtime is installed (auto), required (yes) or skipped (no)",
               default="auto", choices=("auto", "yes", "no"))],
    experimental=True, writes=True,
)
def scrub_op(job: ops.Job, p: dict) -> dict:
    """Peak memory: one header or JSON file plus an 8 MiB chunk; output verification loads both models (2x model size)."""
    out = _scrub.scrub(Path(p["model"]), Path(p["out"]), p["level"], job)
    out["verification"] = _scrub.verify(Path(p["model"]), Path(p["out"]), job, p["verify"])
    after, _ = _scan.scan_path(Path(p["out"]), ops.Job(), True)
    out["remaining"] = [f.to_dict() for f in after if f.state != "canonical"]
    return out


@ops.operation(
    "watermark.forensics.verify",
    "Compare two checkpoints: stored tensors, configuration content and, with the runtime, outputs.",
    [ops.Param("a", "path", "first checkpoint", required=True),
     ops.Param("b", "path", "second checkpoint", required=True),
     ops.Param("run", "choice", "compare model outputs: when possible (auto), required (yes), never (no)", default="auto",
               choices=("auto", "yes", "no"))],
    experimental=True,
)
def verify_op(job: ops.Job, p: dict) -> dict:
    """Peak memory: two 8 MiB chunks for the tensor comparison; the output comparison loads one model at a time."""
    return _scrub.verify(Path(p["a"]), Path(p["b"]), job, p["run"])


@ops.operation(
    "watermark.forensics.plant",
    "Research fixture: write a copy with an identifier planted in one non-weight channel.",
    [MODEL,
     ops.Param("out", "path", "where to write the copy (must not exist)", required=True),
     ops.Param("channel", "choice", "which channel carries the identifier", required=True, choices=_plant.CHANNELS),
     ops.Param("identifier", "str", "the identifier to encode", default="user-0001")],
    experimental=True, writes=True,
)
def plant_op(job: ops.Job, p: dict) -> dict:
    """Peak memory: one header plus an 8 MiB chunk; the zero_sign and tied_head channels hold one tensor."""
    return _plant.plant(Path(p["model"]), Path(p["out"]), p["channel"], p["identifier"])


def _compare_outputs(a: str, b: str, job: ops.Job, mode: str) -> dict:
    if mode == "no" or not (Path(a).is_dir() and Path(b).is_dir()):
        return {"skipped": "outputs are compared for model directories only" if mode != "no" else "not requested"}
    try:
        return _scrub.compare_runtime(Path(a), Path(b), job)
    except ImportError as e:
        if mode == "yes":
            raise ops.OperationError(str(e)) from None
        return {"skipped": str(e)}


RUN = ops.Param("verify", "choice", "compare outputs with the source: when the runtime is installed (auto), required (yes), skipped (no)",
                default="auto", choices=("auto", "yes", "no"))


DRY_RUN = ops.Param("dry_run", "bool", "report what would change without writing", default=False)


@ops.operation(
    "watermark.forensics.permute_units",
    "Research fixture: write a copy whose MLP hidden units are in an identifier-keyed order.",
    [MODEL, ops.Param("out", "path", "where to write the copy (must not exist)", required=True),
     ops.Param("identifier", "str", "the identifier to encode", default="user-0001"), RUN, DRY_RUN,
     _patch.UNDO_PARAM],
    experimental=True, writes=True,
)
@_patch.withholds_undo
def permute_units_op(job: ops.Job, p: dict) -> dict:
    """Peak memory: about 3 arrays the size of the largest MLP matrix; output comparison loads one model at a time."""
    out = _symmetry.permute(Path(p["model"]), Path(p["out"]), p["identifier"], job, p["dry_run"])
    if p["dry_run"]:
        return out
    out["outputs"] = _compare_outputs(p["model"], p["out"], job, p["verify"])
    return out


@ops.operation(
    "watermark.forensics.canonical_units",
    "Write a copy whose MLP hidden units are sorted by their own weights, removing any identifier in their order.",
    [MODEL, ops.Param("out", "path", "where to write the copy (must not exist)", required=True), RUN, DRY_RUN,
     _patch.UNDO_PARAM],
    experimental=True, writes=True,
)
@_patch.withholds_undo
def canonical_units_op(job: ops.Job, p: dict) -> dict:
    """Peak memory: about 3 arrays the size of the largest MLP matrix; output comparison loads one model at a time.

    Reordering changes the order of a floating-point sum, so outputs agree to rounding error, not to the last bit;
    the result reports the largest logit difference observed.
    """
    out = _symmetry.canonical(Path(p["model"]), Path(p["out"]), job, p["dry_run"])
    if p["dry_run"]:
        return out
    out["outputs"] = _compare_outputs(p["model"], p["out"], job, p["verify"])
    return out
