"""Apply an edit to a copy of a checkpoint and record exactly what changed.

`apply_edit` is the single path by which any llmscan operation produces modified weights. It
never touches the source. With `dry_run=True` it evaluates the edit tensor by tensor and reports
what would change without writing. Otherwise it streams the result through
`llmscan.io.write_like` and writes `llmscan-patch.json` beside (or inside) the output with the
recipe, the changed tensors and SHA-256 hashes of every source and output file.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from llmscan import __version__, atomic, ops
from llmscan.checkpoint import open_checkpoint
from llmscan.io import Edit, write_like
from llmscan.safetensors_io import CheckpointError

MANIFEST = "llmscan-patch.json"


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def file_hashes(path: Path) -> dict[str, str]:
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    return {str(p.relative_to(path) if path.is_dir() else p.name): sha256(p) for p in files if p.name != MANIFEST}


def manifest_path(out: Path) -> Path:
    return out / MANIFEST if out.is_dir() else out.with_name(out.name + "." + MANIFEST)


def apply_edit(source: str | Path, out: str | Path | None, edit: Edit, recipe: dict,
               dry_run: bool = False, job: ops.Job | None = None) -> dict:
    job = job or ops.Job()
    source = Path(source)
    try:
        ckpt = open_checkpoint(source)
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None
    with ckpt:
        if dry_run:
            changed, max_abs = [], {}
            names = list(ckpt.tensors)
            for i, name in enumerate(names):
                job.report(i / max(1, len(names)), name)
                new = edit(name, ckpt.tensors[name], ckpt)
                if new is not None:
                    d = float(np.max(np.abs(np.asarray(new, np.float64) - ckpt.to_float64(name)))) if np.size(new) else 0.0
                    changed.append(name)
                    max_abs[name] = d
            return {"dry_run": True, "source": str(source), "changed": changed, "max_abs_change": max_abs, "recipe": recipe}
        if out is None:
            raise ops.OperationError("out is required unless dry_run is set")
        out = Path(out)
        try:
            changed = write_like(ckpt, out, lambda n, t, c: (job.check(), edit(n, t, c))[1], job.report)
        except CheckpointError as e:
            raise ops.OperationError(str(e)) from None
    record = {
        "llmscan": __version__, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": str(source.resolve()), "output": str(out.resolve()), "recipe": recipe, "changed": changed,
        "source_sha256": file_hashes(source), "output_sha256": file_hashes(out),
    }
    atomic.write_text(manifest_path(out), json.dumps(record, indent=2) + "\n")
    return {"dry_run": False, "output": str(out), "manifest": str(manifest_path(out)), "changed": changed}
