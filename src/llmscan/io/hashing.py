"""Streaming digests of checkpoint tensors and files.

Two digests per tensor:

- `bytes`: the stored bytes, exactly as on disk. Equal digests mean identical storage.
- `values`: the dtype-independent content: the shape followed by the values as little-endian
  float32 in the Hugging Face row layout, decoded in pieces. A tensor has the same value digest in safetensors and in GGUF,
  and before and after a lossless change of container or shard layout. F64 tensors are rounded
  to float32 for this digest; integer tensors use their stored bytes.

Nothing is held beyond one piece (1 MiB of bytes or 16 MiB of decoded values) per worker.
Workers each open the checkpoint themselves, so tensors hash in parallel; digests do not
depend on the worker count.
"""

from __future__ import annotations

import hashlib
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterable

from llmscan.safetensors_io import Checkpoint, CheckpointError

ALGORITHMS = ("sha256", "blake2b", "sha1", "md5", "sha512")
PIECE = 1 << 20


def _new(algorithm: str):
    if algorithm not in ALGORITHMS:
        raise CheckpointError(f"unknown hash algorithm {algorithm}; choose from {', '.join(ALGORITHMS)}")
    return hashlib.new(algorithm)


def file_digest(path: str | Path, algorithm: str = "sha256", check: Callable[[], None] | None = None) -> str:
    h = _new(algorithm)
    with Path(path).open("rb") as f:
        while data := f.read(PIECE):
            h.update(data)
            if check:
                check()
    return h.hexdigest()


def tensor_bytes_digest(ckpt: Checkpoint, name: str, algorithm: str = "sha256") -> str:
    h = _new(algorithm)
    for data in ckpt.iter_bytes(name, PIECE):
        h.update(data)
    return h.hexdigest()


def tensor_values_digest(ckpt: Checkpoint, name: str, algorithm: str = "sha256") -> str:
    t = ckpt.tensors[name]
    h = _new(algorithm)
    h.update(struct.pack(f"<Q{len(t.shape)}Q", len(t.shape), *t.shape))
    if ckpt.decodable(t.dtype):
        for piece in ckpt.iter_hf_float32(name):
            h.update(piece.astype("<f4", copy=False).tobytes())
    else:
        h.update(t.dtype.encode())
        for data in ckpt.iter_bytes(name, PIECE):
            h.update(data)
    return h.hexdigest()


def canonical_names(ckpt: Checkpoint) -> dict[str, str]:
    """Stored name -> Hugging Face name where known, else the stored name."""
    mapping = getattr(ckpt, "hf_names", None) or {}
    return {n: mapping.get(n, n) for n in ckpt.tensors}


def tensor_digests(ckpt: Checkpoint, *, algorithm: str = "sha256", values: bool = False,
                   names: Iterable[str] | None = None, workers: int = 1,
                   report: Callable[[float, str], None] | None = None) -> dict[str, dict]:
    """Per-tensor records {dtype, shape, nbytes, bytes[, values]} keyed by stored name, in
    name order. `report` is called from the calling thread and may raise to stop."""
    _new(algorithm)
    wanted = sorted(ckpt.tensors if names is None else names)
    for n in wanted:
        if n not in ckpt.tensors:
            raise CheckpointError(f"no tensor named {n}")
    total = sum(ckpt.tensors[n].nbytes for n in wanted) or 1

    def one(c: Checkpoint, name: str) -> dict:
        t = c.tensors[name]
        rec = {"dtype": t.dtype, "shape": list(t.shape), "nbytes": t.nbytes,
               "bytes": tensor_bytes_digest(c, name, algorithm)}
        if values:
            rec["values"] = tensor_values_digest(c, name, algorithm)
        return rec

    out: dict[str, dict] = {}
    done = 0
    if workers <= 1 or len(wanted) < 2:
        for n in wanted:
            out[n] = one(ckpt, n)
            done += ckpt.tensors[n].nbytes
            if report:
                report(done / total, n)
        return out

    # largest first, dealt round-robin, so workers finish together; each has its own maps
    lanes = [[] for _ in range(workers)]
    for i, n in enumerate(sorted(wanted, key=lambda n: -ckpt.tensors[n].nbytes)):
        lanes[i % workers].append(n)
    stop = False

    def lane(names_: list[str]) -> list[tuple[str, dict]]:
        with type(ckpt)(ckpt.path) as c:
            res = []
            for n in names_:
                if stop:
                    break
                res.append((n, one(c, n)))
            return res

    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(lane, names_) for names_ in lanes if names_]
        try:
            for fut in futures:
                for n, rec in fut.result():
                    out[n] = rec
                    done += rec["nbytes"]
                    if report:
                        report(done / total, n)
        except BaseException:
            stop = True
            raise
    return {n: out[n] for n in wanted}


def combined_digest(records: dict[str, dict], field: str, names: dict[str, str] | None = None,
                    algorithm: str = "sha256") -> str:
    """One digest over every tensor's (name, shape, digest), in name order. With `names`
    (stored -> canonical) it is comparable across formats."""
    h = _new(algorithm)
    rows = sorted(((names or {}).get(n, n), r) for n, r in records.items())
    for name, r in rows:
        h.update(f"{name}\0{','.join(map(str, r['shape']))}\0{r[field]}\n".encode())
    return h.hexdigest()


def manifest(ckpt: Checkpoint, *, algorithm: str = "sha256", values: bool = True, files: bool = False,
             workers: int = 1, report: Callable[[float, str], None] | None = None) -> dict:
    """A JSON-compatible record of a checkpoint's content, for later `verify`."""
    records = tensor_digests(ckpt, algorithm=algorithm, values=values, workers=workers, report=report)
    names = canonical_names(ckpt)
    out = {
        "algorithm": algorithm,
        "path": str(ckpt.path),
        "tensor_count": len(records),
        "bytes_digest": combined_digest(records, "bytes", None, algorithm),
        "tensors": {n: {**r, "hf_name": names[n]} for n, r in records.items()},
    }
    if values:
        out["values_digest"] = combined_digest(records, "values", names, algorithm)
    if files:
        out["files"] = {f.name: {"size": f.stat().st_size, "digest": file_digest(f, algorithm)} for f in ckpt.files}
    return out


def verify(ckpt: Checkpoint, expected: dict, *, field: str = "bytes", workers: int = 1,
           report: Callable[[float, str], None] | None = None) -> dict:
    """Compare a checkpoint with a manifest. With field="values" tensors are matched by
    Hugging Face name, so a safetensors manifest can verify a GGUF file and the reverse."""
    if field not in ("bytes", "values"):
        raise CheckpointError("field must be bytes or values")
    want = expected.get("tensors")
    if not isinstance(want, dict) or "algorithm" not in expected:
        raise CheckpointError("not a llmscan hash manifest")
    key = (lambda n, r: r.get("hf_name", n)) if field == "values" else (lambda n, r: n)
    want = {key(n, r): r for n, r in want.items()}
    if any(field not in r for r in want.values()):
        raise CheckpointError(f"the manifest has no {field} digests")
    got = tensor_digests(ckpt, algorithm=expected["algorithm"], values=field == "values", workers=workers, report=report)
    names = canonical_names(ckpt) if field == "values" else {n: n for n in got}
    got = {names[n]: r for n, r in got.items()}
    changed = sorted(n for n in got.keys() & want.keys() if got[n][field] != want[n][field])
    return {
        "match": not changed and got.keys() == want.keys(),
        "field": field,
        "checked": len(got.keys() & want.keys()),
        "changed": changed,
        "missing": sorted(want.keys() - got.keys()),
        "unexpected": sorted(got.keys() - want.keys()),
    }
