"""Several differently fingerprinted copies of one model: what they reveal and how they combine.

Operations (all experimental until another team validates them):

  watermark.collusion.simulate  Monte Carlo of a fingerprinting code against a collusion strategy
  watermark.collusion.embed     research fixture: write user u's fingerprinted copy
  watermark.collusion.localize  where copies differ and what that says about the code (no key)
  watermark.collusion.attack    combine copies (average, median, interleave, vote, noise)
  watermark.collusion.trace     the owner's reader: score every user against a suspect copy
  watermark.collusion.capability  loss on fixed passages, optionally against a reference model

Research notes: docs/research/63-collusion.md.
"""

from __future__ import annotations

from llmscan import patch as _patch
from pathlib import Path

import numpy as np

from llmscan import ops
from llmscan.watermark import Evidence
from llmscan.watermark.collusion import attacks, codes, designs
from llmscan.watermark.collusion import localize as _localize

VERSION = "1"
KEY = ops.Param("key", "str", "the owner's secret key", default="research-key")
LENGTH = ops.Param("length", "int", "code length in positions", default=4096, minimum=8, maximum=1 << 22)
USERS = ops.Param("users", "int", "number of registered users", default=1000, minimum=2, maximum=1_000_000)
CODE = ops.Param("code", "choice", "tardos: bias-based code; uniform: independent fair bits", default="tardos", choices=("tardos", "uniform"))
DESIGN = ops.Param("design", "choice", "how bits are spread over weights", default="dense", choices=designs.DESIGNS)
DELTA = ops.Param("delta", "float", "mark amplitude as a fraction of each tensor's standard deviation", default=0.01, minimum=0, maximum=10)
DRY_RUN = ops.Param("dry_run", "bool", "report what would change without writing", default=False)
DENSITY = ops.Param("density", "float", "fraction of weights that carry (sparse design)", default=0.01, minimum=1e-6, maximum=1)


def _paths(value) -> list[Path]:
    if not isinstance(value, list) or len(value) < 2 or not all(isinstance(x, str) for x in value):
        raise ops.OperationError("models: expected a JSON list of two or more paths")
    return [Path(x) for x in value]


@ops.operation(
    "watermark.collusion.simulate",
    "Monte Carlo of a fingerprinting code against a collusion strategy (no model needed).",
    [LENGTH, ops.Param("colluders", "int", "number of colluding users", default=4, minimum=1, maximum=1000), USERS, CODE,
     ops.Param("strategy", "choice", "what the colluders output where their bits differ", default="interleave", choices=codes.STRATEGIES),
     ops.Param("false_positive", "float", "target probability that any innocent user is accused", default=1e-3, minimum=1e-12, maximum=0.5),
     ops.Param("flip", "float", "probability that a position is read wrongly", default=0.0, minimum=0, maximum=0.5),
     ops.Param("trials", "int", "independent repetitions", default=50, minimum=1, maximum=100000),
     ops.Param("seed", "int", "random seed", default=0)],
    experimental=True,
)
def simulate_op(job: ops.Job, p: dict) -> dict:
    """Peak memory: users x length bytes for the code matrix."""
    if p["colluders"] > p["users"]:
        raise ops.OperationError("colluders cannot exceed users")
    return codes.simulate(p["length"], p["colluders"], p["users"], p["strategy"], p["code"], p["false_positive"],
                          p["trials"], p["seed"], flip=p["flip"])


@ops.operation(
    "watermark.collusion.embed",
    "Research fixture: write the copy of a model fingerprinted for one user.",
    [ops.Param("model", "path", "the original model (directory or .safetensors)", required=True),
     ops.Param("out", "path", "where to write the user's copy (must not exist)", required=True),
     ops.Param("user", "int", "user index (row of the code matrix)", required=True, minimum=0),
     KEY, LENGTH, USERS, CODE, DESIGN, DELTA, DENSITY, DRY_RUN,
     _patch.UNDO_PARAM],
    experimental=True, writes=True,
)
@_patch.withholds_undo
def embed_op(job: ops.Job, p: dict) -> dict:
    """Peak memory: about 4 arrays the size of the largest 2-D tensor, plus the code matrix (users x length bytes)."""
    if p["user"] >= p["users"]:
        raise ops.OperationError("user must be below users")
    _, x = codes.keyed(p["key"], p["length"], p["users"], p["code"])
    recipe = {"operation": "watermark.collusion.embed", **{k: p[k] for k in ("user", "length", "users", "code", "design", "delta", "density")}}
    return designs.embed(Path(p["model"]), Path(p["out"]), p["key"], x[p["user"]], p["design"], p["delta"], p["density"], job, recipe, p["dry_run"])


@ops.operation(
    "watermark.collusion.localize",
    "Given two or more fingerprinted copies, report where they differ and estimate the code's structure.",
    [ops.Param("models", "json", "list of two or more copies of the same model", required=True),
     ops.Param("tensors", "int", "how many per-tensor rows to return", default=20, minimum=0, advanced=True)],
    experimental=True,
)
def localize_op(job: ops.Job, p: dict) -> dict:
    """Peak memory: one 16 MiB chunk per copy, plus one whole tensor per copy for the permutation check (2-D tensors up to 2^28 weights)."""
    out = _localize.localize(_paths(p["models"]), job)
    loc = {r["name"]: r["differing_fraction"] for r in out["tensors"]}
    basis = _localize.evidence_basis(out)  # on every tensor, before the list is cut for display
    out["tensors"] = out["tensors"][:p["tensors"]]
    st = out.get("structure")
    findings = []
    if st:
        findings.append(f"{out['tensors_differing']} tensors differ; {st['differing_fraction']:.3f} of their weights differ, "
                        f"typical step {st['median_step_over_std']:.4f} of the tensor's spread, {st['carrier']} differences")
        findings.append(f"code guess: {st['code_guess']}")
    if out["permuted_tensors"]:
        findings.append(f"{len(out['permuted_tensors'])} tensors are row or column permutations of each other")
    differ = bool(out["tensors_differing"])
    out["basis"] = basis
    if differ and not basis["met"]:
        findings.append("the copies differ, but not in a way that separates a fingerprint from an ordinary edit: " + basis["rule"])
    verdict = "watermark-evidence" if basis["met"] else "insufficient-evidence" if differ else "no-evidence"
    out["evidence"] = Evidence(
        method="collusion.localize", version=VERSION, verdict=verdict,
        score=float(st["differing_fraction"]) if st else float(bool(out["permuted_tensors"])), localization=loc if basis["met"] else {},
        findings=findings,
        alternatives=["the copies are different fine-tunes, quantizations or conversions rather than marked copies of one release",
                      "a conversion tool rounded one copy differently",
                      "an edit that moves every weight by one fixed amount (a sign-step update) also gives two-level differences",
                      "a tool that sorts or reorders hidden units for another reason gives permuted tensors"],
        assumptions=["all copies derive from the same release", "weights that agree across all copies may still carry a mark the colluders cannot see",
                     _localize.CALIBRATION],
    ).to_dict()
    return out


@ops.operation(
    "watermark.collusion.attack",
    "Combine fingerprinted copies of a model into one copy (average, median, interleave, vote, noise).",
    [ops.Param("models", "json", "list of two or more copies of the same model", required=True),
     ops.Param("out", "path", "where to write the combined copy (must not exist)", required=True),
     ops.Param("strategy", "choice", "how to combine weights that differ", default="average", choices=attacks.STRATEGIES),
     ops.Param("noise", "float", "noise level for strategy=noise, in units of the typical step between copies", default=1.0, minimum=0),
     ops.Param("seed", "int", "random seed", default=0), DRY_RUN,
     _patch.UNDO_PARAM],
    experimental=True, writes=True,
)
@_patch.withholds_undo
def attack_op(job: ops.Job, p: dict) -> dict:
    """Peak memory: (copies + 2) arrays the size of the largest tensor that differs."""
    return attacks.attack(_paths(p["models"]), Path(p["out"]), p["strategy"], p["seed"], p["noise"], job, p["dry_run"])


@ops.operation(
    "watermark.collusion.trace",
    "The owner's reader: recover code symbols from a suspect copy and score every registered user.",
    [ops.Param("original", "path", "the owner's unmarked model", required=True),
     ops.Param("suspect", "path", "the copy to trace", required=True),
     KEY, LENGTH, USERS, CODE, DESIGN, DELTA, DENSITY,
     ops.Param("false_positive", "float", "target probability that any innocent user is accused", default=1e-3, minimum=1e-12, maximum=0.5)],
    experimental=True,
)
def trace_op(job: ops.Job, p: dict) -> dict:
    """Peak memory: about 5 arrays the size of the largest 2-D tensor, plus users x length x 9 bytes for scoring."""
    r = designs.read(Path(p["original"]), Path(p["suspect"]), p["key"], p["length"], p["design"], p["delta"], p["density"], job)
    t = designs.trace(r["y"], p["key"], p["users"], p["code"], p["false_positive"])
    accused = t["accused"]
    strength = t["mark_strength"]
    verdict = "watermark-evidence" if accused else ("insufficient-evidence" if strength > 0.05 else "no-evidence")
    ev = Evidence(
        method="collusion.trace", version=VERSION, verdict=verdict, score=t["top"][0][1] / max(t["threshold"], 1e-9),
        localization={k: v for k, v in sorted(r["per_tensor"].items(), key=lambda kv: -kv[1])[:50]},
        findings=[f"mean |2y-1| over positions is {strength:.3f} (1 = an untouched single copy, 0 = no mark)",
                  f"top score {t['top'][0][1]:.1f} for user {t['top'][0][0]}; accusation threshold {t['threshold']:.1f}",
                  f"accused users: {accused[:20]}"],
        alternatives=["the suspect is an unrelated fine-tune whose changes correlate with no codeword (scores stay below the threshold)"],
        assumptions=["the owner holds the original weights and the key (a non-blind reader)",
                     "the suspect keeps the original tensor names and shapes; a permuted or re-scaled copy must be aligned first",
                     "innocent scores are approximately normal; the threshold is false_positive / users per user"])
    return {"accused": accused, "top_scores": [{"user": u, "score": s} for u, s in t["top"]], "threshold": t["threshold"],
            "mark_strength": strength, "weights_per_position": r["weights_per_position"],
            "symbols": {"mean": float(np.mean(r["y"])), "below_0.25": int((r["y"] < 0.25).sum()), "above_0.75": int((r["y"] > 0.75).sum()),
                        "between": int(((r["y"] >= 0.25) & (r["y"] <= 0.75)).sum())},
            "evidence": ev.to_dict()}


@ops.operation(
    "watermark.collusion.capability",
    "Next-token loss on 12 fixed passages, and divergence from a reference model's predictions.",
    [ops.Param("model", "path", "model directory", required=True),
     ops.Param("reference", "path", "model directory to compare against", default=None)],
    experimental=True, requires=("torch", "transformers"),
)
def capability_op(job: ops.Job, p: dict) -> dict:
    """Peak memory: one loaded model at a time (float32 on CPU) plus the reference's logits (about 700 x vocabulary floats)."""
    from llmscan.watermark.collusion import capability
    try:
        ref_logits = None
        out = {}
        if p["reference"]:
            job.report(0.0, "reference")
            out["reference"], ref_logits = capability.measure(Path(p["reference"]))
        job.report(0.5, "model")
        out["model"], _ = capability.measure(Path(p["model"]), ref_logits)
        if p["reference"]:
            out["loss_change"] = out["model"]["loss"] - out["reference"]["loss"]
        return out
    except ImportError as e:
        raise ops.OperationError(str(e)) from None
