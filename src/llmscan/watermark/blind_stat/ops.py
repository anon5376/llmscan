"""Operations of the blind statistical watermark analysis (all experimental)."""

from __future__ import annotations

from llmscan import patch as _patch
import json
import warnings
from pathlib import Path

from llmscan import atomic, ops
from llmscan.checkpoint import open_checkpoint
from llmscan.safetensors_io import CheckpointError

MODEL = ops.Param("model", "path", "model directory, .safetensors or .gguf file", required=True)


def _secret(path: str) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        raise ops.OperationError(f"{path}: cannot read secret: {e}") from None


@ops.operation(
    "watermark.blind_stat_detect",
    "Look for traces of a weight watermark using only this checkpoint (bit planes, float grids, peer layers).",
    [MODEL,
     ops.Param("spectral", "bool", "also compare singular values across layers (slower; never decides the verdict)", default=False),
     ops.Param("details", "bool", "include the raw test results", default=False, advanced=True)],
    experimental=True,
)
def detect_op(job: ops.Job, p: dict) -> dict:
    from llmscan.watermark.blind_stat.detect import detect

    evidence, analysis = detect(p["model"], job, spectral=p["spectral"])
    out = evidence.to_dict()
    if p["details"]:
        out["analysis"] = analysis
    return out


@ops.operation(
    "watermark.blind_stat_tensor",
    "Bit-plane, float-grid and singular-value statistics of one tensor.",
    [MODEL, ops.Param("tensor", "str", "tensor name", required=True)],
    experimental=True,
)
def tensor_op(job: ops.Job, p: dict) -> dict:
    from llmscan.watermark.blind_stat.bits import tensor_bits
    from llmscan.watermark.blind_stat.spectral import spectral_features

    try:
        ckpt = open_checkpoint(p["model"])
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None
    with ckpt:
        if p["tensor"] not in ckpt.tensors:
            raise ops.OperationError(f"no tensor named {p['tensor']}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            bits = tensor_bits(ckpt, p["tensor"])
            if bits is None:
                raise ops.OperationError(f"{p['tensor']} is not a float tensor")
            return {"bits": bits.to_dict(), "spectral": spectral_features(ckpt, p["tensor"])}


@ops.operation(
    "watermark.blind_stat_sanitize",
    "Write a copy with blind removal attempts applied: reorder MLP neurons, add noise, randomise low bits.",
    [MODEL,
     ops.Param("out", "path", "output directory or file (must not exist)"),
     ops.Param("permute", "bool", "reorder the hidden neurons of each MLP block (function-preserving)", default=True),
     ops.Param("low_bits", "int", "lowest mantissa bits to randomise in every matrix", default=1, minimum=0, maximum=23),
     ops.Param("noise", "float", "Gaussian noise, in standard deviations of each matrix", default=0.0, minimum=0.0, maximum=10.0),
     ops.Param("seed", "int", "random seed", default=0, advanced=True),
     ops.Param("dry_run", "bool", "report what would change without writing", default=False),
     _patch.UNDO_PARAM],
    writes=True, experimental=True,
)
@_patch.withholds_undo
def sanitize_op(job: ops.Job, p: dict) -> dict:
    from llmscan.watermark.blind_stat.sanitize import sanitize

    return sanitize(p["model"], p["out"], p["permute"], p["noise"], p["low_bits"], p["seed"], p["dry_run"], job)


@ops.operation(
    "watermark.blind_stat_fixture_embed",
    "Research fixture: embed a keyed mark of a known family in a copy of a checkpoint and save its secret.",
    [MODEL,
     ops.Param("out", "path", "output directory or file (must not exist)", required=True),
     ops.Param("secret", "path", "where to write the owner's secret (JSON)", required=True),
     ops.Param("family", "choice", "watermark family", required=True,
               choices=("lsb_replace", "lsb_match", "lsb_repeat", "qim", "dqim", "spread", "spread_gauss", "projection", "lowrank", "order")),
     ops.Param("key", "str", "owner key", default="key"),
     ops.Param("strength", "float", "family-specific strength (step or amplitude in tensor standard deviations)", default=0.02, minimum=0.0),
     ops.Param("rate", "float", "share of positions used (LSB and QIM families)", default=1.0, minimum=0.0, maximum=1.0),
     ops.Param("pattern", "str", "regular expression selecting target tensors", default=""),
     ops.Param("count", "int", "number of target tensors, chosen by key (0 = all matching)", default=0, minimum=0),
     ops.Param("dry_run", "bool", "report what would change without writing the copy or the secret", default=False),
     _patch.UNDO_PARAM],
    writes=True, experimental=True,
)
@_patch.withholds_undo
def fixture_embed_op(job: ops.Job, p: dict) -> dict:
    from llmscan.watermark.blind_stat.fixtures import embed

    r = embed(p["model"], p["out"], p["family"], p["key"], p["strength"], p["rate"], p["pattern"] or None, p["count"], dry_run=p["dry_run"], job=job)
    if p["dry_run"]:
        return {**r["patch"], "targets": len(r["secret"]["targets"])}
    atomic.write_text(Path(p["secret"]), json.dumps(r["secret"]) + "\n")
    return {"output": r["patch"]["output"], "secret": p["secret"], "targets": len(r["secret"]["targets"])}


@ops.operation(
    "watermark.blind_stat_fixture_verify",
    "Research fixture: run the owner's verifier for a fixture secret against a checkpoint.",
    [MODEL,
     ops.Param("secret", "path", "secret written by watermark.blind_stat_fixture_embed", required=True),
     ops.Param("reference", "path", "owner's unmarked weights, to undo neuron reordering first", default=""),
     ops.Param("per_tensor", "bool", "include per-tensor results", default=False, advanced=True)],
    experimental=True,
)
def fixture_verify_op(job: ops.Job, p: dict) -> dict:
    from llmscan.watermark.blind_stat.fixtures import verify

    out = verify(p["model"], _secret(p["secret"]), job, p["reference"] or None)
    if not p["per_tensor"]:
        out.pop("per_tensor", None)
    return out


@ops.operation(
    "watermark.blind_stat_capability",
    "Compare next-token log-probabilities of an original and a modified model directory (needs the runtime extra).",
    [ops.Param("original", "path", "original model directory", required=True),
     ops.Param("modified", "path", "modified model directory", required=True),
     ops.Param("link", "bool", "symlink config and tokenizer files from the original into the modified directory", default=True)],
    experimental=True, requires=("torch", "transformers"),
)
def capability_op(job: ops.Job, p: dict) -> dict:
    from llmscan.watermark.blind_stat import evaluate

    if p["link"]:
        evaluate.link_support_files(p["original"], p["modified"])
    try:
        return evaluate.compare(p["original"], p["modified"])
    except ImportError as e:
        raise ops.OperationError(str(e)) from None
