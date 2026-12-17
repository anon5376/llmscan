"""An llmscan plugin: one operation that ranks the rows of a weight matrix by L2 norm."""

from __future__ import annotations

import numpy as np

from llmscan import ops
from llmscan.checkpoint import open_checkpoint
from llmscan.safetensors_io import CheckpointError

ROWS = 256  # rows decoded at a time


@ops.operation(
    "example.row-norms",
    "Rank the rows (output neurons) of one weight matrix by L2 norm.",
    [ops.Param("model", "path", "model directory, .safetensors or .gguf file", required=True),
     ops.Param("name", "str", "name of a 2-D float tensor", required=True),
     ops.Param("top", "int", "rows to return", default=10, minimum=1)],
    formats=("safetensors", "safetensors-sharded", "hf-dir", "gguf"),
    estimate=lambda p: {"peak_memory_bytes": 96 << 20, "notes": ["256 rows of the matrix at a time"]},
    experimental=True,
)
def row_norms(job: ops.Job, p: dict) -> dict:
    """Streams the matrix 256 rows at a time, so memory is 256 x columns float32 values whatever
    the matrix size."""
    try:
        ckpt = open_checkpoint(p["model"])
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None
    with ckpt:
        info = ckpt.tensors.get(p["name"])
        if info is None or len(info.shape) != 2:
            raise ops.OperationError(f"{p['name']}: not a 2-D tensor of this checkpoint")
        rows, _ = info.shape
        norms = np.empty(rows)
        try:
            for start in range(0, rows, ROWS):
                stop = min(rows, start + ROWS)
                block = ckpt.matrix_rows(p["name"], start, stop, None, np.float32)
                norms[start:stop] = np.linalg.norm(block.astype(np.float64), axis=1)
                job.report(stop / rows, f"rows {start}-{stop}")
        except CheckpointError as e:
            raise ops.OperationError(str(e)) from None
    order = np.argsort(-norms)[:p["top"]]
    return {"tensor": p["name"], "shape": list(info.shape), "mean_norm": float(norms.mean()),
            "rows": [{"row": int(i), "l2_norm": float(norms[i])} for i in order]}
