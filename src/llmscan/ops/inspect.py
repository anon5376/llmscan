"""Read-only facts about one checkpoint."""

from __future__ import annotations

from collections import Counter

from llmscan import ops
from llmscan.checkpoint import open_checkpoint
from llmscan.safetensors_io import CheckpointError


@ops.operation(
    "inspect.summary",
    "List a checkpoint's files, tensor count, parameter count and dtypes.",
    [ops.Param("model", "path", "model directory, .safetensors or .gguf file", required=True),
     ops.Param("tensors", "bool", "include one row per tensor", default=False, advanced=True)],
)
def summary(job: ops.Job, p: dict) -> dict:
    try:
        ckpt = open_checkpoint(p["model"])
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None
    with ckpt:
        infos = list(ckpt.tensors.values())
        out = {
            "path": str(ckpt.path),
            "files": [f.name for f in ckpt.files],
            "tensors": len(infos),
            "parameters": sum(t.numel for t in infos),
            "bytes": sum(t.nbytes for t in infos),
            "dtypes": dict(sorted(Counter(t.dtype for t in infos).items())),
            "ignored": dict(ckpt.ignored),
        }
        if p["tensors"]:
            out["tensor_list"] = [{"name": t.name, "dtype": t.dtype, "shape": list(t.shape)} for t in infos]
    return out
