"""Operations used only to test the app (`llmscan app --test-ops`): slow, failing, writing, and view samples.

They are never registered by default. `test.scale` is a real weight edit through
`llmscan.patch.apply_edit`, so the app's preview/apply path is tested on real checkpoints.
"""

from __future__ import annotations

import math
import time

import numpy as np

from llmscan import ops
from llmscan.patch import apply_edit


@ops.operation(
    "test.slow", "Count for a while, reporting progress (test only).",
    [ops.Param("seconds", "float", "how long to run", default=3.0, minimum=0, maximum=600),
     ops.Param("steps", "int", "progress reports", default=30, minimum=1, advanced=True),
     ops.Param("silent", "bool", "never report a fraction", default=False, advanced=True)],
)
def slow(job: ops.Job, p: dict) -> dict:
    for i in range(p["steps"]):
        if p["silent"]:
            job.check()
        else:
            job.report(i / p["steps"], f"step {i + 1} of {p['steps']}")
        time.sleep(p["seconds"] / p["steps"])
    return {"steps": p["steps"], "seconds": p["seconds"]}


@ops.operation(
    "test.fail", "Fail in a chosen way (test only).",
    [ops.Param("how", "choice", "kind of failure", default="input", choices=("input", "crash", "memory"))],
)
def fail(job: ops.Job, p: dict) -> dict:
    job.report(0.3, "about to fail")
    if p["how"] == "input":
        raise ops.OperationError("this input cannot be used: it is a test failure")
    if p["how"] == "memory":
        raise MemoryError()
    raise RuntimeError("unexpected test crash")


@ops.operation(
    "test.scale", "Multiply every tensor whose name contains a text by a factor (test only).",
    [ops.Param("model", "path", "model to change", required=True),
     ops.Param("out", "path", "where to save the changed copy"),
     ops.Param("match", "str", "text a tensor name must contain", default="lm_head"),
     ops.Param("factor", "float", "multiply by", default=0.5, minimum=-10, maximum=10),
     ops.Param("dry_run", "bool", "only report what would change", default=False),
     ops.Param("notes", "json", "free-form JSON stored in the recipe", advanced=True)],
    writes=True,
)
def scale(job: ops.Job, p: dict) -> dict:
    def edit(name, info, source):
        if p["match"] not in name:
            return None
        return (source.to_float64(name) * p["factor"]).astype(np.float32)

    recipe = {"operation": "test.scale", "match": p["match"], "factor": p["factor"], "notes": p["notes"]}
    return apply_edit(p["model"], p["out"], edit, recipe, dry_run=p["dry_run"], job=job)


@ops.operation("test.views", "Return one sample of every specialised result view (test only).",
               [ops.Param("size", "int", "heatmap side", default=12, minimum=2, maximum=200)])
def views(job: ops.Job, p: dict) -> dict:
    n = p["size"]
    tokens = ["The", " capital", " of", " France", " is"]
    attention = [[(1.0 if k <= q else 0.0) / (q + 1) for k in range(len(tokens))] for q in range(len(tokens))]
    return {
        "activations": {"view": "heatmap", "title": "Activation by layer and neuron", "x_title": "neuron",
                        "y_title": "layer", "y_labels": [f"layer {i}" for i in range(n)],
                        "x_labels": [str(i) for i in range(n)],
                        "values": [[math.sin(i * 0.7) * math.cos(j * 0.4) for j in range(n)] for i in range(n)]},
        "attention": {"view": "attention", "tokens": tokens,
                      "maps": [{"layer": 0, "head": 0, "weights": attention},
                               {"layer": 0, "head": 1, "weights": attention[::-1]}]},
        "answers": {"view": "answers", "items": [
            {"prompt": "The capital of France is", "before": " Paris.", "after": " Lyon, I think."},
            {"prompt": "2 + 2 =", "before": " 4", "after": " 4"}]},
        "diff": {"view": "tensor_diff", "tensors": [
            {"name": "model.layers.0.mlp.down_proj.weight", "shape": [576, 1536], "dtype": "F32", "status": "changed",
             "max_abs": 0.0123, "rel_norm": 0.004},
            {"name": "lm_head.weight", "shape": [49152, 576], "dtype": "F32", "status": "identical", "max_abs": 0.0,
             "rel_norm": 0.0}]},
        "evidence": {"method": "test.sample", "version": "1", "verdict": "insufficient-evidence", "score": 0.4,
                     "p_value": 0.31, "confidence": None, "localization": {"lm_head.weight": 0.9},
                     "findings": ["sample finding"], "alternatives": ["ordinary fine-tuning"],
                     "assumptions": ["weights are float32"]},
        "not_a_number": float("nan"),
    }
