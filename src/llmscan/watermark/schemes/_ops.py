"""Operation registrations for the baseline schemes (`watermark.scheme_*`)."""

from __future__ import annotations

from llmscan import patch as _patch
from llmscan import ops
from llmscan.watermark import schemes
from llmscan.watermark.schemes import attacks

P = ops.Param
_SCHEME = P("scheme", "choice", "published scheme to use", required=True, choices=schemes.SCHEMES)
_KEY = P("key", "str", "secret key; only a short identifier of it is stored in the manifest", required=True)
_OPTIONS = P("options", "json", "scheme-specific options as a JSON object (see the scheme's module docstring)",
             default=None, advanced=True)
_TEXT = P("text", "path", "plain-text file for schemes or transformations that train the model", default=None)


def _options(p: dict) -> dict:
    extra = p.get("options") or {}
    if not isinstance(extra, dict):
        raise ops.OperationError("options: expected a JSON object")
    return extra


@ops.operation("watermark.scheme_list", "List the published watermarking schemes available as baselines.",
               experimental=True)
def scheme_list(job: ops.Job, p: dict) -> dict:
    return {"schemes": schemes.INFO, "transformations": [*attacks.KINDS, "finetune"]}


@ops.operation(
    "watermark.scheme_embed", "Embed a payload into a copy of a model with a published watermarking scheme.",
    [_SCHEME, P("model", "path", "model directory or .safetensors file", required=True),
     P("out", "path", "where to write the marked copy (must not exist)", default=None), _KEY,
     P("message", "str", "payload message; the embedded bits are HMAC(key, message)", default=""),
     P("mode", "str", "direct (default), train, or sft/emb for instructional", default=None, advanced=True),
     _TEXT, P("dry_run", "bool", "report what would change without writing", default=False), _OPTIONS,
     _patch.UNDO_PARAM],
    writes=True, experimental=True)
@_patch.withholds_undo
def scheme_embed(job: ops.Job, p: dict) -> dict:
    opts = _options(p)
    if p["scheme"] != "emmark" and p["scheme"] != "instructional":
        opts.setdefault("message", p["message"])
    return schemes.embed(p["scheme"], p["model"], p["out"], p["key"], mode=p["mode"], text=p["text"],
                         dry_run=p["dry_run"], job=job, **opts)


@ops.operation(
    "watermark.scheme_verify", "Check a model for a payload with the scheme's own key-based verifier.",
    [_SCHEME, P("model", "path", "model directory or .safetensors file", required=True), _KEY,
     P("message", "str", "payload message used at embedding", default=""),
     P("reference", "path", "the owner's original checkpoint (emmark, invariants)", default=None), _OPTIONS],
    experimental=True)
def scheme_verify(job: ops.Job, p: dict) -> dict:
    opts = _options(p)
    if p["scheme"] not in ("emmark", "instructional"):
        opts.setdefault("message", p["message"])
    if p["reference"]:
        opts.setdefault("reference", p["reference"])
    return schemes.verify(p["scheme"], p["model"], p["key"], **opts)


@ops.operation(
    "watermark.scheme_attack", "Apply one robustness transformation to a copy of a model.",
    [P("model", "path", "model directory or .safetensors file", required=True),
     P("out", "path", "where to write the transformed copy (must not exist)", default=None),
     P("kind", "choice", "transformation", required=True, choices=(*attacks.KINDS, "finetune")),
     P("amount", "float", "bits (quantize), fraction zeroed (prune), sigma / std (noise), weight of other (merge)", default=0.0),
     P("other", "path", "second checkpoint for merge", default=None), _TEXT,
     P("dry_run", "bool", "report what would change without writing", default=False), _OPTIONS,
     _patch.SEED_PARAM, _patch.UNDO_PARAM],
    writes=True, experimental=True)
@_patch.withholds_undo
def scheme_attack(job: ops.Job, p: dict) -> dict:
    opts = _options(p)
    opts.setdefault("seed", p["seed"])
    if p["other"]:
        opts.setdefault("other", p["other"])
    return schemes.attack(p["model"], p["out"], p["kind"], p["amount"], text=p["text"], dry_run=p["dry_run"], job=job, **opts)


@ops.operation(
    "watermark.scheme_perplexity", "Perplexity of a model on a plain-text file (the baselines' capability measure).",
    [P("model", "path", "model directory", required=True), P("text", "path", "plain-text file", required=True),
     P("tokens", "int", "number of tokens to score", default=20480, minimum=2),
     P("window", "int", "context window", default=512, minimum=2, advanced=True)],
    experimental=True, requires=("torch", "transformers"))
def scheme_perplexity(job: ops.Job, p: dict) -> dict:
    from llmscan.watermark.schemes import training
    return training.perplexity(p["model"], p["text"], p["tokens"], p["window"])


@ops.operation(
    "watermark.scheme_calibrate", "Record per-channel activation magnitudes for EmMark's robustness score.",
    [P("model", "path", "model directory", required=True), P("text", "path", "plain-text file", required=True),
     P("out", "path", ".npz file to write (must not exist)", required=True),
     P("tokens", "int", "number of tokens to run", default=4096, minimum=2)],
    writes=True, experimental=True, requires=("torch", "transformers"))
def scheme_calibrate(job: ops.Job, p: dict) -> dict:
    from llmscan.watermark.schemes import training
    return training.calibrate(p["model"], p["text"], p["out"], p["tokens"])


@ops.operation(
    "watermark.scheme_bench", "Embed, verify and measure perplexity before and after each robustness transformation.",
    [_SCHEME, P("model", "path", "model directory", required=True),
     P("workdir", "path", "directory for checkpoints and results.json; a rerun resumes", required=True), _KEY,
     P("eval_text", "path", "plain-text file for perplexity", required=True),
     P("train_text", "path", "plain-text file for fine-tuning rows and trained schemes", default=None),
     P("tokens", "int", "tokens scored per perplexity measurement", default=20480, minimum=2),
     P("embed_options", "json", "options passed to the scheme's embed", default=None, advanced=True),
     P("suite", "json", "list of transformations; default is the standard suite", default=None, advanced=True),
     P("keep", "bool", "keep transformed checkpoints", default=False, advanced=True)],
    writes=True, experimental=True, requires=("torch", "transformers"))
@_patch.withholds_undo
def scheme_bench(job: ops.Job, p: dict) -> dict:
    return schemes.bench(p["scheme"], p["model"], p["workdir"], p["key"], p["eval_text"], p["train_text"],
                         p["embed_options"], None, p["suite"], p["tokens"], p["keep"], job)
