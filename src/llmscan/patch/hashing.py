"""SHA-256 of checkpoint files and tensors, and exact streaming tensor comparison.

Everything here reads in bounded chunks: peak memory is one chunk (1 MiB of bytes, or
`DELTA_CHUNK` elements decoded to float64, about 6 MiB) regardless of model size.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from llmscan.io import encode
from llmscan.safetensors_io import FLOAT_DTYPES, Checkpoint

MANIFEST = "llmscan-patch.json"
UNDO = "llmscan-undo.bin"
JOB_SUFFIX = ".llmscan-job"
DELTA_CHUNK = 1 << 18  # elements per chunk when measuring a change


def is_artifact(name: str) -> bool:
    """Files llmscan writes about a checkpoint; never part of the checkpoint's own hashes."""
    return name in (MANIFEST, UNDO) or name.endswith(("." + MANIFEST, "." + UNDO, JOB_SUFFIX))


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def file_hashes(path: Path) -> dict[str, str]:
    """SHA-256 of a single file, or of every file under a directory (llmscan's own artifacts excluded)."""
    path = Path(path)
    if not path.is_dir():
        return {path.name: sha256(path)}
    files = sorted(p for p in path.rglob("*") if p.is_file() and not is_artifact(p.name)
                   and not any(part.endswith(JOB_SUFFIX) for part in p.relative_to(path).parts))
    return {p.relative_to(path).as_posix(): sha256(p) for p in files}


def checkpoint_files(ckpt: Checkpoint) -> tuple[dict[str, Path], dict[str, Path]]:
    """(weight files, other files that travel with the checkpoint), keyed by name relative to it.

    The other files are the top-level regular files of a model directory that are not weights
    (config, tokenizer): exactly what `write_like` copies into an export.
    """
    weights = {f.name: f for f in ckpt.files}
    others: dict[str, Path] = {}
    if ckpt.path.is_dir():
        for item in sorted(ckpt.path.iterdir()):
            if item.is_file() and item.name not in weights and item.suffix != ".safetensors" and not is_artifact(item.name):
                others[item.name] = item
    return weights, others


def checkpoint_hashes(ckpt: Checkpoint) -> dict[str, str]:
    weights, others = checkpoint_files(ckpt)
    return {name: sha256(p) for name, p in sorted({**weights, **others}.items())}


def checkpoint_id(hashes: dict[str, str], weights: Iterable[str]) -> str:
    """One identifier for the weights: SHA-256 over the weight files' hashes in name order."""
    h = hashlib.sha256()
    for name in sorted(weights):
        h.update(f"{name}\0{hashes[name]}\n".encode())
    return h.hexdigest()


def structure_sha256(ckpt: Checkpoint) -> str:
    """Identifies an architecture: SHA-256 over every tensor name and shape (not dtype, not values)."""
    h = hashlib.sha256()
    for name in sorted(ckpt.tensors):
        h.update(f"{name}\t{'x'.join(map(str, ckpt.tensors[name].shape))}\n".encode())
    return h.hexdigest()


def tensor_sha256(ckpt: Checkpoint, name: str) -> str:
    h = hashlib.sha256()
    for block in ckpt.iter_bytes(name):
        h.update(block)
    return h.hexdigest()


def fingerprint(ckpt: Checkpoint) -> list:
    """Cheap change detector for the source files: name, size and modification time."""
    weights, others = checkpoint_files(ckpt)
    return [[n, p.stat().st_size, p.stat().st_mtime_ns] for n, p in sorted({**weights, **others}.items())]


def decode(raw: bytes, dtype: str) -> np.ndarray:
    """Float64 values of raw little-endian tensor bytes (exact for every supported float dtype)."""
    if dtype == "BF16":
        bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
        bits <<= 16
        return bits.view(np.float32).astype(np.float64)
    return np.frombuffer(raw, dtype=FLOAT_DTYPES[dtype]).astype(np.float64)


def decode_stored(raw: bytes, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    """Values that `llmscan.io.encode` turns back into exactly `raw`."""
    if dtype == "BF16":
        bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32)
        bits <<= 16
        return bits.view(np.float32).reshape(shape)
    return np.frombuffer(raw, dtype=FLOAT_DTYPES[dtype]).reshape(shape)


def width_of(info) -> int:
    return info.nbytes // info.numel if info.numel else 0


def encoded_chunks(values: np.ndarray, dtype: str, chunk: int = DELTA_CHUNK) -> Iterator[bytes]:
    flat = np.asarray(values).reshape(-1)
    for i in range(0, flat.size, chunk):
        yield encode(flat[i:i + chunk], dtype)


def tensor_delta(a_dtype: str, b_dtype: str, a_chunks: Iterable[bytes], b_chunks: Iterable[bytes]) -> dict:
    """Compare two byte streams of one tensor, chunk-aligned by element.

    Always returns both SHA-256 values and the byte count; for float dtypes it adds exact
    statistics of the stored values: largest absolute change, L2 norm of the change and of the
    original, and how many elements differ.
    """
    ha, hb = hashlib.sha256(), hashlib.sha256()
    floats = a_dtype in FLOAT_DTYPES and b_dtype in FLOAT_DTYPES
    same_dtype = a_dtype == b_dtype
    max_abs = sq_delta = sq_before = 0.0
    elements_changed = bytes_a = non_finite = 0
    for a, b in zip(a_chunks, b_chunks, strict=True):
        ha.update(a)
        hb.update(b)
        bytes_a += len(a)
        if a == b and same_dtype:
            if floats:
                va = decode(a, a_dtype)
                sq_before += float(np.dot(va, va)) if np.isfinite(va).all() else float(np.nansum(np.where(np.isfinite(va), va, 0) ** 2))
            continue
        if not floats:
            continue
        va, vb = decode(a, a_dtype), decode(b, b_dtype)
        both = np.isfinite(va) & np.isfinite(vb)
        non_finite += int((~np.isfinite(vb)).sum())
        d = np.where(both, vb - va, 0.0)
        if d.size:
            max_abs = max(max_abs, float(np.max(np.abs(d))))
        sq_delta += float(np.dot(d, d))
        fa = np.where(np.isfinite(va), va, 0.0)
        sq_before += float(np.dot(fa, fa))
        if same_dtype:
            w = len(a) // max(1, va.size)
            ua, ub = np.frombuffer(a, dtype=f"<u{w}"), np.frombuffer(b, dtype=f"<u{w}")
            elements_changed += int(np.count_nonzero(ua != ub))
        else:
            elements_changed += int(np.count_nonzero(~((va == vb) | (np.isnan(va) & np.isnan(vb)))))
    out = {"before_sha256": ha.hexdigest(), "after_sha256": hb.hexdigest(), "nbytes": bytes_a,
           "identical": same_dtype and ha.digest() == hb.digest()}
    if floats:
        l2_before = math.sqrt(sq_before)
        out.update({
            "max_abs_change": max_abs, "l2_change": math.sqrt(sq_delta), "l2_before": l2_before,
            "relative_change": math.sqrt(sq_delta) / l2_before if l2_before else (0.0 if not sq_delta else None),
            "elements_changed": elements_changed, "non_finite_after": non_finite,
        })
        if not same_dtype:
            out["identical"] = elements_changed == 0
    return out


def stored_chunks(ckpt: Checkpoint, name: str, chunk: int = DELTA_CHUNK) -> Iterator[bytes]:
    t = ckpt.tensors[name]
    return ckpt.iter_bytes(name, max(1, chunk * max(1, width_of(t))))


def compare_tensor(a: Checkpoint, b: Checkpoint, name: str) -> dict:
    ta, tb = a.tensors[name], b.tensors[name]
    rec = tensor_delta(ta.dtype, tb.dtype, stored_chunks(a, name), stored_chunks(b, name))
    rec.update({"dtype": tb.dtype, "shape": list(tb.shape), "elements": tb.numel})
    if ta.dtype != tb.dtype:
        rec["before_dtype"] = ta.dtype
    return rec
