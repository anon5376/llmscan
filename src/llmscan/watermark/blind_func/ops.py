"""Experimental `watermark.*` operations of the structural/functional blind approach."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from llmscan import ops
from llmscan.checkpoint import open_checkpoint
from llmscan.patch import apply_edit
from llmscan.safetensors_io import Checkpoint, CheckpointError
from llmscan.watermark import Evidence
from llmscan.watermark.blind_func import gauge, inert
from llmscan.watermark.blind_func.arch import layout
from llmscan.watermark.blind_func.canonical import CanonicalEdit

MODEL = ops.Param("model", "path", "model directory or .safetensors file (the only checkpoint used)", required=True)


def _open(path: str) -> Checkpoint:
    try:
        ckpt = open_checkpoint(path)
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None
    if not isinstance(ckpt, Checkpoint):
        ckpt.close()
        raise ops.OperationError("blind_func operations read SafeTensors checkpoints only")
    return ckpt


def _root(path: str) -> str:
    p = Path(path)
    return str(p if p.is_dir() else p.parent)


def combine(parts: list[Evidence]) -> Evidence:
    """Any positive part gives watermark-evidence. no-evidence only if at least one part could test."""
    verdicts = [e.verdict for e in parts]
    if "watermark-evidence" in verdicts:
        verdict = "watermark-evidence"
    elif "no-evidence" in verdicts:
        verdict = "no-evidence"
    else:
        verdict = "insufficient-evidence"
    out = Evidence("blind_func.scan", "1", verdict, max(e.score for e in parts))
    for e in parts:
        out.localization.update({k: v for k, v in e.localization.items() if v > 1.0})
        out.findings += [f"[{e.method}: {e.verdict}] {f}" for f in e.findings]
        out.alternatives += [a for a in e.alternatives if a not in out.alternatives]
        out.assumptions += [a for a in e.assumptions if a not in out.assumptions]
    out.findings.append(
        "Not tested by any part: permutation-gauge marks (provably invisible), marks in ordinary trained "
        "weights (Uchida-style projections, spread-spectrum), behavioural fingerprints. no-evidence here "
        "means only that the channels listed under assumptions look natural.")
    return out


@ops.operation(
    "watermark.blind_gauge",
    "Blind test: does the MLP scale gauge sit where training would leave it? Weights only. "
    "Peak memory: one 64 MiB block.",
    [MODEL], experimental=True,
)
def blind_gauge(job: ops.Job, p: dict) -> dict:
    with _open(p["model"]) as ckpt:
        feats: list = []
        ev = gauge.detect(ckpt, layout(ckpt), job, feats)
        return {**asdict(ev), "layers": feats}


@ops.operation(
    "watermark.blind_inert",
    "Blind test: do embedding rows that no token id reaches look like each other? Needs tokenizer.json. "
    "Peak memory: the unreachable rows.",
    [MODEL], experimental=True,
)
def blind_inert(job: ops.Job, p: dict) -> dict:
    with _open(p["model"]) as ckpt:
        return asdict(inert.detect(ckpt, _root(p["model"]), job))


@ops.operation(
    "watermark.blind_func_scan",
    "Run every weights-only structural blind test and combine them into one Evidence. "
    "Peak memory: one 64 MiB block.",
    [MODEL], experimental=True,
)
def blind_func_scan(job: ops.Job, p: dict) -> dict:
    with _open(p["model"]) as ckpt:
        parts = [gauge.detect(ckpt, layout(ckpt), job), inert.detect(ckpt, _root(p["model"]), job)]
        return {**asdict(combine(parts)), "parts": [asdict(e) for e in parts]}


@ops.operation(
    "watermark.canonicalize",
    "Write a copy moved to a canonical point of its symmetry orbit (neuron/head order, MLP and attention "
    "scale balance). Same function up to storage rounding; erases anything stored only in the gauge. "
    "Peak memory: one decoder layer as float64.",
    [MODEL,
     ops.Param("out", "path", "output directory (must not exist)"),
     ops.Param("dry_run", "bool", "report what would change without writing", default=False)],
    experimental=True, writes=True,
)
def canonicalize(job: ops.Job, p: dict) -> dict:
    with _open(p["model"]) as ckpt:
        lay = layout(ckpt)
        if lay is None:
            raise ops.OperationError("unsupported architecture: no known MLP/attention layout found")
        edit = CanonicalEdit(ckpt, lay)
        return apply_edit(p["model"], p.get("out"), edit,
                          {"op": "watermark.canonicalize", "layout": lay.kind}, bool(p.get("dry_run")), job)
