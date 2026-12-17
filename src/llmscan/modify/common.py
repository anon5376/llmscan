"""Shared pieces of the modify operations: parameters, index specs and the single write path."""

from __future__ import annotations

from typing import Callable

from llmscan import ops, patch
from llmscan.checkpoint import open_checkpoint
from llmscan.io import Edit
from llmscan.safetensors_io import Checkpoint, CheckpointError

MODEL = ops.Param("model", "path", "model directory or .safetensors file", required=True)
HEADS = ops.Param("heads", "int", "attention heads per layer, when there is no config.json", advanced=True, minimum=1)
WRITE = (
    ops.Param("out", "path", "where to write the modified copy (must not exist)"),
    ops.Param("dry_run", "bool", "report what would change without writing", default=False),
)

# op name -> build(ckpt, params) -> (edit, recipe). `modify.preview` and `modify.compare` use it
# to apply the same edit at run time that the operation would write.
BUILDERS: dict[str, Callable[[Checkpoint, dict], tuple[Edit, dict]]] = {}


def open_model(path: str) -> Checkpoint:
    try:
        return open_checkpoint(path)
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None


def indices(spec, size: int, what: str) -> list[int]:
    """`"all"`, `3`, `"0-5"`, `"1,4,7-9"` or a list of ints -> sorted unique indices below `size`."""
    if spec is None or spec == "all":
        return list(range(size))
    if isinstance(spec, bool):
        raise ops.OperationError(f"{what}: expected indices, got {spec!r}")
    items = spec if isinstance(spec, (list, tuple)) else str(spec).split(",")
    out: set[int] = set()
    try:
        for item in items:
            lo, _, hi = str(item).strip().partition("-")
            lo = int(lo)
            hi = int(hi) if hi else lo
            if lo > hi:
                raise ValueError
            out.update(range(lo, hi + 1))
    except ValueError:
        raise ops.OperationError(f"{what}: cannot read {spec!r}; use e.g. 3, 0-5 or 1,4,7-9") from None
    if not out or min(out) < 0 or max(out) >= size:
        raise ops.OperationError(f"{what}: {spec!r} is outside 0..{size - 1}")
    return sorted(out)


def build(op: str, params: dict) -> tuple[Checkpoint, Edit, dict]:
    """Open the model and build the edit that operation `op` would apply with `params`."""
    if op not in BUILDERS:
        raise ops.OperationError(f"{op} is not a weight edit; choose one of {', '.join(sorted(BUILDERS))}")
    p = ops.get(op).validate({k: v for k, v in params.items() if k not in ("out", "dry_run")})
    ckpt = open_model(p["model"])
    try:
        edit, recipe = BUILDERS[op](ckpt, p)
    except CheckpointError as e:
        ckpt.close()
        raise ops.OperationError(str(e)) from None
    except BaseException:
        ckpt.close()
        raise
    return ckpt, edit, recipe


def write_operation(name: str, summary: str, params: list[ops.Param], **flags):
    """Register `build(ckpt, params) -> (edit, recipe)` as a writing operation that goes through
    `patch.apply_edit` and takes `model`, `out` and `dry_run`."""
    def decorate(builder):
        BUILDERS[name] = builder

        def run(job: ops.Job, p: dict) -> dict:
            if not p["dry_run"] and not p["out"]:
                raise ops.OperationError("out is required unless dry_run is set")
            with open_model(p["model"]) as ckpt:
                try:
                    edit, recipe = builder(ckpt, p)
                    # apply_edit opens the source itself; the edit closes over nothing from `ckpt`.
                    result = patch.apply_edit(p["model"], p["out"], edit, recipe, dry_run=p["dry_run"], job=job)
                except CheckpointError as e:
                    raise ops.OperationError(str(e)) from None
            if not result["changed"]:
                result["warning"] = "the edit matched no tensor"
            return result

        run.__module__ = builder.__module__
        run.__doc__ = builder.__doc__
        ops.operation(name, summary, [MODEL, *params, *WRITE], writes=True, **flags)(run)
        return builder
    return decorate


def recipe(op: str, p: dict, **extra) -> dict:
    return {"op": op, "params": {k: v for k, v in p.items() if k not in ("model", "out", "dry_run") and v is not None}, **extra}
