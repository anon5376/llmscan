"""Reversible patch files: the bytes needed to turn one checkpoint into another, exactly.

A patch file holds one or two *sides*. The `undo` side rebuilds the original from the export; the
optional `redo` side rebuilds the export from the original. A side records, for every weight file
of its target, the file's size and SHA-256 and its layout as a list of segments: literal bytes
(headers, padding, anything that is not a known tensor) and tensors by name. Tensors that differ
between the two checkpoints are stored in the patch; every other tensor is read from the
checkpoint the patch is applied to. This is format-agnostic: safetensors, sharded directories and
GGUF all work, because only byte ranges are used.

Layout: 8-byte magic, the stored bytes, a JSON index, the index length (u64 LE), the magic again.
Writing and applying are streamed in 1 MiB blocks, so peak memory does not depend on model size.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
from pathlib import Path

from llmscan import __version__, ops
from llmscan.checkpoint import open_checkpoint
from llmscan.patch.hashing import checkpoint_files, is_artifact, sha256
from llmscan.safetensors_io import Checkpoint, CheckpointError

MAGIC = b"LLMSCANP"
BLOCK = 1 << 20
MAX_INDEX = 1 << 30


class _Writer:
    def __init__(self, f):
        self.f = f
        self.pos = len(MAGIC)
        f.write(MAGIC)

    def put(self, chunks) -> tuple[int, int, str]:
        start, h = self.pos, hashlib.sha256()
        for c in chunks:
            self.f.write(c)
            h.update(c)
            self.pos += len(c)
        return start, self.pos - start, h.hexdigest()


def _file_range(path: Path, start: int, end: int):
    with path.open("rb") as f:
        f.seek(start)
        left = end - start
        while left:
            block = f.read(min(BLOCK, left))
            if not block:
                raise CheckpointError(f"{path}: unexpected end of file")
            left -= len(block)
            yield block


def _side(w: _Writer, target: Checkpoint, stored: list[str], hashes: dict[str, str] | None, job: ops.Job) -> dict:
    """Record `target`'s layout and store its bytes for the tensors in `stored`."""
    weights, others = checkpoint_files(target)
    keep = set(stored)
    side: dict = {"kind": "dir" if target.path.is_dir() else "file", "files": {}, "tensors": {}, "others": {}}
    total = sum(target.tensors[n].nbytes for n in keep) or 1
    done = 0
    for rel, path in weights.items():
        segments, pos = [], 0
        for t in sorted((t for t in target.tensors.values() if t.file == path), key=lambda t: t.start):
            if t.start > pos:
                off, n, _ = w.put(_file_range(path, pos, t.start))
                segments.append(["g", off, n])
            segments.append(["t", t.name, t.nbytes])
            if t.name in keep:
                off, n, digest = w.put(target.iter_bytes(t.name, BLOCK))
                side["tensors"][t.name] = {"dtype": t.dtype, "shape": list(t.shape), "offset": off, "nbytes": n, "sha256": digest}
                done += n
                job.report(done / total, t.name)
            pos = t.end
        size = path.stat().st_size
        if size > pos:
            off, n, _ = w.put(_file_range(path, pos, size))
            segments.append(["g", off, n])
        side["files"][rel] = {"size": size, "sha256": (hashes or {}).get(rel) or sha256(path), "segments": segments}
    for rel, path in others.items():
        side["others"][rel] = (hashes or {}).get(rel) or sha256(path)
    return side


def write_patch(dest: Path, original: Checkpoint, export: Checkpoint | None, changed: list[str], meta: dict,
                redo_changed: list[str] | None = None,
                original_hashes: dict[str, str] | None = None, export_hashes: dict[str, str] | None = None,
                job: ops.Job | None = None) -> dict:
    """Write a patch to `dest` (a new file). `export` is given only for a two-way patch.

    `changed` names the tensors of `original` that the export lacks or holds with other bytes;
    `redo_changed` the same for the export's tensors (default: the same names).
    """
    job = job or ops.Job()
    with open(dest, "wb") as f:
        w = _Writer(f)
        sides = {"undo": _side(w, original, changed, original_hashes, job)}
        if export is not None:
            sides["redo"] = _side(w, export, changed if redo_changed is None else redo_changed, export_hashes, job)
        index = {"version": 1, "llmscan": __version__, "meta": meta, "sides": sides}
        raw = json.dumps(index, separators=(",", ":")).encode()
        f.write(raw + struct.pack("<Q", len(raw)) + MAGIC)
        f.flush()
        os.fsync(f.fileno())
    return index


def read_index(path: Path) -> dict:
    path = Path(path)
    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            if size < 24 or f.read(8) != MAGIC:
                raise ops.OperationError(f"{path}: not an llmscan patch file")
            f.seek(size - 16)
            (n,) = struct.unpack("<Q", f.read(8))
            if f.read(8) != MAGIC or n > min(MAX_INDEX, size - 24):
                raise ops.OperationError(f"{path}: truncated or damaged llmscan patch file")
            f.seek(size - 16 - n)
            index = json.loads(f.read(n))
    except OSError as e:
        raise ops.OperationError(f"{path}: {e.strerror or e}") from None
    except ValueError:
        raise ops.OperationError(f"{path}: damaged llmscan patch index") from None
    if not isinstance(index, dict) or index.get("version") != 1 or not isinstance(index.get("sides"), dict):
        raise ops.OperationError(f"{path}: unsupported llmscan patch version")
    return index


def publish(build: Path, out: Path) -> None:
    """Move a finished build to `out` without ever replacing something that is already there."""
    if build.is_dir():
        if out.exists() or out.is_symlink():
            raise ops.OperationError(f"{out} already exists; llmscan never overwrites a checkpoint")
        os.rename(build, out)
        return
    try:
        os.link(build, out)  # fails if `out` exists, atomically
    except FileExistsError:
        raise ops.OperationError(f"{out} already exists; llmscan never overwrites a checkpoint") from None
    except OSError:  # a filesystem without hard links
        if out.exists() or out.is_symlink():
            raise ops.OperationError(f"{out} already exists; llmscan never overwrites a checkpoint") from None
        os.rename(build, out)
        return
    build.unlink()


def refuse_output(out: Path, *inputs: Path) -> None:
    """The rule for every writer here: a new path, outside every input."""
    if out.exists() or out.is_symlink():
        raise ops.OperationError(f"{out} already exists; llmscan never overwrites a checkpoint")
    resolved = out.resolve()
    for p in inputs:
        r = Path(p).resolve()
        if resolved == r or (r.is_dir() and r in resolved.parents):
            raise ops.OperationError(f"{out} is, or is inside, the input {p}; choose a new path")


def reconstruct(base_path: Path, patch_path: Path, side_name: str, out: Path, job: ops.Job | None = None,
                recipe: dict | None = None) -> dict:
    """Build the `side_name` target of a patch at `out` from the checkpoint at `base_path`.

    Every rebuilt weight file is hashed while it is written and compared with the SHA-256 the
    patch recorded; on any mismatch nothing is published. `base_path` is only read.
    """
    job = job or ops.Job()
    base_path, patch_path, out = Path(base_path), Path(patch_path), Path(out)
    index = read_index(patch_path)
    side = index["sides"].get(side_name)
    if side is None:
        raise ops.OperationError(f"{patch_path} has no {side_name} side (it was written one-way)")
    refuse_output(out, base_path, patch_path)
    try:
        base = open_checkpoint(base_path)
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None
    stored = side["tensors"]
    is_dir = side["kind"] == "dir"
    if not is_dir and len(side["files"]) != 1:
        raise ops.OperationError(f"{patch_path}: damaged patch (a single-file target with {len(side['files'])} files)")
    total = sum(f["size"] for f in side["files"].values()) or 1
    done = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    from llmscan.patch.journal import State
    from llmscan.patch.hashing import fingerprint

    state = State(out)  # lock; a kill leaves only OUT.llmscan-job/, which `patch.recover` handles
    other_mismatch: list[str] = []
    try:
        state.begin(base_path, recipe or {}, fingerprint(base), None, False)
        work = state.build
        with base, patch_path.open("rb") as pf:
            build = work / ("model" if is_dir else out.name)
            if is_dir:
                build.mkdir()
            for rel, spec in side["files"].items():
                if Path(rel).name != rel or is_artifact(rel):
                    raise ops.OperationError(f"{patch_path}: unsafe file name {rel!r} in patch")
                dest = build / rel if is_dir else build
                h = hashlib.sha256()
                with dest.open("wb") as f:
                    for seg in spec["segments"]:
                        job.check()
                        if seg[0] == "g":
                            chunks = _patch_range(pf, seg[1], seg[2])
                        elif seg[1] in stored:
                            chunks = _patch_range(pf, stored[seg[1]]["offset"], stored[seg[1]]["nbytes"])
                        else:
                            t = base.tensors.get(seg[1])
                            if t is None or t.nbytes != seg[2]:
                                raise ops.OperationError(
                                    f"{base_path} does not match this patch: tensor {seg[1]} is "
                                    + ("missing" if t is None else f"{t.nbytes} bytes, expected {seg[2]}"))
                            chunks = base.iter_bytes(seg[1], BLOCK)
                        for c in chunks:
                            f.write(c)
                            h.update(c)
                            done += len(c)
                        job.report(min(1.0, done / total), rel)
                    f.flush()
                    os.fsync(f.fileno())
                if dest.stat().st_size != spec["size"] or h.hexdigest() != spec["sha256"]:
                    raise ops.OperationError(
                        f"rebuilt {rel} does not match the SHA-256 recorded in the patch; {base_path} is not the "
                        "checkpoint this patch was made against, or one of the two files is damaged. Nothing was written.")
            if is_dir:
                _, others = checkpoint_files(base)
                for rel, path in others.items():
                    shutil.copyfile(path, build / rel)
                    if rel in side["others"] and sha256(build / rel) != side["others"][rel]:
                        other_mismatch.append(rel)
                other_mismatch += [rel for rel in side["others"] if rel not in others]
            publish(build, out)
    finally:
        state.release(keep=False)
    return {"output": str(out), "files": {rel: spec["sha256"] for rel, spec in side["files"].items()},
            "restored_tensors": len(stored), "other_files_differ": sorted(other_mismatch)}


def _patch_range(f, start: int, n: int):
    f.seek(start)
    while n:
        block = f.read(min(BLOCK, n))
        if not block:
            raise ops.OperationError("patch file ends early; it is truncated")
        n -= len(block)
        yield block
