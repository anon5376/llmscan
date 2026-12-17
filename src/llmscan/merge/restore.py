"""Selective weight restoration: put chosen tensors of a modified model back to a reference.

`merge.restore` copies the selected tensors (by name pattern, layer, kind, or by how much they
moved) from `reference` into a copy of `model`. `alpha` below 1 moves them only part of the way.
Peak memory: one tensor as float32/float64 plus its encoded bytes.
"""

from __future__ import annotations

from contextlib import ExitStack

import numpy as np

from llmscan import ops
from llmscan.merge import _common as c
from llmscan.patch import apply_edit


@ops.operation("merge.restore", "Restore chosen tensors, layers or kinds of a model from a reference", (
    ops.Param("model", "path", "the modified model", required=True),
    ops.Param("reference", "path", "the model to restore from (same architecture)", required=True),
    ops.Param("alpha", "float", "1 restores fully; smaller values move part of the way to the reference", default=1.0,
              minimum=0.0, maximum=1.0),
    ops.Param("min_rel_change", "float", "restore only tensors whose relative distance from the reference is at least this",
              default=0.0, minimum=0.0, advanced=True),
    ops.Param("max_rel_change", "float", "restore only tensors whose relative distance from the reference is at most this",
              advanced=True, minimum=0.0),
    *c.SELECT_PARAMS, *c.WRITE_PARAMS), writes=True)
def restore(job, p):
    select = c.Selector(p)
    alpha = p["alpha"]
    skipped: dict[str, str] = {}
    restored: dict[str, float] = {}
    kept_different: list[str] = []
    with ExitStack() as stack:
        ref = stack.enter_context(c.open_model(p["reference"]))
        model_path = c.resolve(p["model"])

        def edit(name, info, source):
            chosen = select(name, info)
            why = c.comparable(name, info, [ref]) if info.dtype in c.FLOAT_DTYPES else "not a float tensor"
            if why:
                if chosen:
                    skipped[name] = why
                return None
            num = den = 0.0
            for a, b in c.chunks([source, ref], name):
                d = a - b
                num += float(d @ d)
                den += float(b @ b)
            if num == 0:
                return None
            r = c.rel(num ** 0.5, den ** 0.5)
            if not chosen or r < p["min_rel_change"] or (p["max_rel_change"] is not None and r > p["max_rel_change"]):
                kept_different.append(name)
                return None
            restored[name] = r
            new = ref.to_float64(name) if info.dtype == "F64" else ref.to_float32(name)
            if alpha < 1:
                new = (1 - alpha) * source.to_float64(name) + alpha * new.astype(np.float64)
            return new

        recipe = {"op": "merge.restore", "params": {k: v for k, v in p.items() if k not in ("out", "dry_run")},
                  "inputs": {"model": str(model_path), "reference": str(ref.path)}}
        result = apply_edit(model_path, p.get("out"), edit, recipe, dry_run=p["dry_run"], job=job)
    result.update({"restored": restored, "still_different": kept_different, "skipped": skipped, "select": select.describe()})
    return result
