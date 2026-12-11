"""Write an edited copy of a safetensors or GGUF checkpoint, one tensor at a time.

`write_like(source, out, edit)` produces a checkpoint with the source's files, tensor names,
order, dtypes, shapes and metadata. `edit(name, info, source)` returns new values for a tensor or
None to keep it; kept tensors are copied byte for byte in 1 MiB chunks, so peak memory is one
edited tensor (as float32/float64 plus its encoded bytes). The source is only read. The output is
built in a private sibling directory and renamed into place, so an interrupted run leaves no
partial checkpoint at `out`.

A GGUF source gives a GGUF file with the same header and metadata. Edited tensors are stored in
their original type; for a quantized type that means quantizing the new values again, so the
result is the nearest the type can represent, not the exact values the edit returned.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np

from llmscan.safetensors_io import FLOAT_DTYPES, FP8_TABLES, Checkpoint, CheckpointError, TensorInfo

Edit = Callable[[str, TensorInfo, Checkpoint], "np.ndarray | None"]
COPY_CHUNK = 1 << 20


def encode(values: np.ndarray, dtype: str) -> bytes:
    """Little-endian bytes of `values` stored as `dtype`, rounding to nearest (ties to even)."""
    if dtype in FP8_TABLES:
        from llmscan.io.gguf_writer import encode_fp8
        return encode_fp8(values, dtype)
    if dtype not in FLOAT_DTYPES:
        raise CheckpointError(f"cannot write edited values as {dtype}")
    if dtype == "BF16":
        bits = np.ascontiguousarray(values, dtype="<f4").view("<u4")
        nan = np.isnan(values)
        rounded = ((bits.astype(np.uint64) + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")
        if nan.any():
            rounded[nan.reshape(rounded.shape)] = 0x7FC0
        return rounded.tobytes()
    with np.errstate(over="ignore"):
        return np.ascontiguousarray(values, dtype=FLOAT_DTYPES[dtype]).tobytes()


def _metadata(file: Path) -> dict | None:
    with file.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n)).get("__metadata__")


def _same_file(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve() or os.path.samefile(a, b)
    except OSError:
        return False


def _write_file(source: Checkpoint, file: Path, dest: Path, edit: Edit, changed: list[str], progress) -> None:
    infos = sorted((t for t in source.tensors.values() if t.file == file), key=lambda t: t.start)
    for name, why in source.ignored.items():
        raise CheckpointError(f"{name} is set aside ({why}); writing this checkpoint is not supported yet")
    header: dict = {}
    if (meta := _metadata(file)) is not None:
        header["__metadata__"] = meta
    offset = 0
    for t in infos:
        header[t.name] = {"dtype": t.dtype, "shape": list(t.shape), "data_offsets": [offset, offset + t.nbytes]}
        offset += t.nbytes
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with dest.open("wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
        for t in infos:
            values = edit(t.name, t, source)
            if values is None:
                for chunk in source.iter_bytes(t.name, COPY_CHUNK):
                    f.write(chunk)
            else:
                values = np.asarray(values)
                if values.shape != t.shape:
                    raise CheckpointError(f"{t.name}: edit returned shape {values.shape}, stored shape is {t.shape}")
                data = encode(values, t.dtype)
                f.write(data)
                changed.append(t.name)
            progress(t)
        f.flush()
        os.fsync(f.fileno())


def write_like(source: Checkpoint, out: str | Path, edit: Edit,
               progress: Callable[[float, str], None] | None = None) -> list[str]:
    """Write an edited copy of `source` at `out`; return the names of tensors `edit` replaced.

    `out` must not exist. For a single-file source it is a file; for a directory source it is a
    directory, and the source's other files (config, tokenizer) are copied into it.
    """
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise CheckpointError(f"{out} already exists; llmscan never overwrites a checkpoint")
    if any(_same_file(out, p) for p in (source.path, *source.files)):
        raise CheckpointError(f"{out} is the source checkpoint")
    total = sum(t.nbytes for t in source.tensors.values()) or 1
    done = 0

    def step(t: TensorInfo) -> None:
        nonlocal done
        done += t.nbytes
        if progress is not None:
            progress(done / total, t.name)

    changed: list[str] = []
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=out.parent, prefix=".llmscan-"))
    try:
        if source.path.is_dir():
            build = work / "model"
            build.mkdir()
            shards = set(source.files)
            for item in sorted(source.path.iterdir()):
                if item in shards:
                    _write_file(source, item, build / item.name, edit, changed, step)
                elif item.is_file() and item.suffix != ".safetensors":
                    shutil.copyfile(item, build / item.name)
        elif getattr(source, "layout", None) is not None:  # GGUF
            from llmscan.io.gguf_writer import write_gguf_copy
            build = work / out.name
            write_gguf_copy(source, build, edit, changed, step)
        else:
            build = work / out.name
            _write_file(source, source.files[0], build, edit, changed, step)
        os.rename(build, out)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return changed
