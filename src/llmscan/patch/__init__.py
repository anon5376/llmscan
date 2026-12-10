"""Apply an edit to a copy of a checkpoint, record exactly what changed, and make it reversible.

`apply_edit` is the single path by which any llmscan operation produces modified weights. It
never touches the source and never replaces an existing path.

- `dry_run=True` evaluates the edit tensor by tensor and returns a preview: which tensors would
  change, by how much (after rounding to the stored dtype), and whether the disk has room.
- Otherwise it streams the result through `llmscan.io.write_like` into a private build directory
  and publishes it with one rename. Beside a file export (inside a directory export) it writes
  `llmscan-patch.json` (recipe, per-tensor change statistics and SHA-256, hashes of every source
  and output file) and `llmscan-undo.bin` (the original bytes of every changed tensor plus the
  source's headers), from which `rollback` rebuilds the source byte for byte.
- Operations whose purpose would be undone by that file (removing or embedding a watermark) run
  under `options(undo=False)`: no pre-edit bytes are written, the manifest says
  `"undo_withheld"`, and `rollback` refuses. `options(undo=PATH)` writes the undo data to a new
  path outside the export instead. `withholds_undo` and `UNDO_PARAM` give an operation both.
- A killed process leaves no output, only `OUT.llmscan-job/`; see `llmscan.patch.journal`.
  When the recipe is replayable (`recipe_for`), a re-run reuses every tensor already computed.
- Each export is appended to the local history (`llmscan.patch.history`).

Peak memory: one edited tensor as returned by `edit`, plus its encoded bytes twice while it is
cached and written; everything else (copying, hashing, change statistics, undo data) is streamed
in chunks of at most a few MiB. Disk: the export, plus the stored size of the changed tensors
once for undo data and once more, temporarily, for the resume cache.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from llmscan import __version__, atomic, ops
from llmscan.checkpoint import open_checkpoint
from llmscan.io import Edit, encode, write_like
from llmscan.names import kind_of, layer_of
from llmscan.patch import container, history
from llmscan.patch.hashing import (MANIFEST, UNDO, checkpoint_files, checkpoint_hashes, checkpoint_id, compare_tensor,
                                   decode_stored, encoded_chunks, file_hashes, fingerprint, sha256, stored_chunks,
                                   structure_sha256, tensor_delta)
from llmscan.patch.journal import State, replayable
from llmscan.safetensors_io import FLOAT_DTYPES, Checkpoint, CheckpointError

__all__ = ["MANIFEST", "UNDO", "apply_edit", "file_hashes", "manifest_path", "options", "read_manifest",
           "recipe_for", "sha256", "undo_path", "withholds_undo", "UNDO_PARAM", "SEED_PARAM", "SEED_WITHHELD"]

_OPTIONS: contextvars.ContextVar[dict] = contextvars.ContextVar("llmscan_patch_options", default={})
_DEFAULTS = {"reversible": True, "resumable": True, "history": True, "undo": True, "seed": True}


@contextlib.contextmanager
def options(**values):
    """Temporarily change how `apply_edit` behaves in this thread.

    `reversible=False` writes no undo data (saves the changed tensors' size on disk; no rollback),
    `resumable=False` keeps no resume cache, `history=False` appends nothing to the history.
    `undo=False` withholds undo data and says so in the manifest; `undo=PATH` writes it to that new
    path, which must lie outside the export, instead of beside the export. `seed=False` keeps the
    recipe's random seed out of the manifest, history and resume journal (`"seed": "withheld"`).
    """
    unknown = set(values) - set(_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown option {', '.join(sorted(unknown))}")
    token = _OPTIONS.set({**_OPTIONS.get(), **values})
    try:
        yield
    finally:
        _OPTIONS.reset(token)


def _option(name: str):
    return _OPTIONS.get().get(name, _DEFAULTS[name])


UNDO_PARAM = ops.Param(
    "undo", "path", "also write undo data (the weights as they were before this operation) to this new path, outside "
    "the output. By default none is kept: next to the output it would let anyone holding the output reverse the operation",
    default=None, advanced=True)


SEED_WITHHELD = "withheld"
SEED_PARAM = ops.Param(
    "seed", "int", "random seed, to repeat a run exactly. By default one is drawn from the operating system. "
    "It is never recorded: with it, anyone holding the output could invert the random part of the operation",
    default=None, minimum=0, advanced=True)


def _without_seed(value):
    if isinstance(value, dict):
        return {k: SEED_WITHHELD if k == "seed" else _without_seed(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_without_seed(v) for v in value]
    return value


def withholds_undo(fn):
    """For an operation that removes or embeds a watermark: nothing in or beside the export lets its holder reverse it.

    No undo data unless the caller names a path (`UNDO_PARAM`). If the operation takes a `seed`
    (`SEED_PARAM`), one is drawn from `os.urandom` when none is given, and the seed, given or
    drawn, is replaced by `"withheld"` in the manifest, the history, the journal and the result.
    Such an export is deliberately not reproducible from its recipe.
    """
    @functools.wraps(fn)
    def run(job, p):
        if "seed" not in p:
            with options(undo=p.get("undo") or False):
                return fn(job, p)
        if p["seed"] is None:
            p = {**p, "seed": int.from_bytes(os.urandom(8), "little") >> 1}
        with options(undo=p.get("undo") or False, seed=False):
            return _without_seed(fn(job, p))
    return run


def _undo_target(out: Path, source: Path) -> Path | None:
    """Where undo data goes when it is not kept with the export; refuses a path that exists or is in the way."""
    undo = _option("undo")
    if undo is True or undo is False or not _option("reversible"):
        return None
    target = Path(undo)
    container.refuse_output(target, source)
    o, t = out.resolve(), target.resolve()
    if t == o or o in t.parents or t in o.parents or t in (undo_path_for_file(out).resolve(), manifest_path_for_file(out).resolve()):
        raise ops.OperationError(f"undo: {target} is, or is inside, or contains the output {out}; choose a path elsewhere")
    if not target.parent.is_dir():
        raise ops.OperationError(f"undo: {target.parent} is not a directory")
    return target


def recipe_for(op_name: str, params: dict, source_param: str = "model", out_param: str = "out") -> dict:
    """The recipe an operation passes to `apply_edit` so that its export can be replayed.

    `params` are the operation's validated parameters. A recipe in this form lets llmscan resume
    the operation after a crash and re-apply it to another compatible model.
    """
    return {"op": op_name, "params": {k: v for k, v in params.items() if k != "dry_run"},
            "source_param": source_param, "out_param": out_param}


def manifest_path(out: Path) -> Path:
    out = Path(out)
    return out / MANIFEST if out.is_dir() else out.with_name(out.name + "." + MANIFEST)


def undo_path(out: Path) -> Path:
    out = Path(out)
    return out / UNDO if out.is_dir() else out.with_name(out.name + "." + UNDO)


def read_manifest(model: str | Path) -> dict | None:
    """The manifest of an export, or None if the path has none (an original, or a foreign file)."""
    try:
        m = json.loads(manifest_path(Path(model)).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return m if isinstance(m, dict) else None


def summarize(ckpt: Checkpoint, records: dict[str, dict], changed: list[str]) -> dict:
    by_kind: dict[str, int] = {}
    for n in changed:
        by_kind[kind_of(n)] = by_kind.get(kind_of(n), 0) + 1
    infos = ckpt.tensors
    return {
        "tensors_total": len(infos), "tensors_changed": len(changed),
        "parameters_total": sum(t.numel for t in infos.values()),
        "parameters_in_changed_tensors": sum(infos[n].numel for n in changed),
        "elements_changed": sum(records[n].get("elements_changed") or 0 for n in changed),
        "bytes_in_changed_tensors": sum(infos[n].nbytes for n in changed),
        "max_abs_change": max((records[n].get("max_abs_change") or 0.0 for n in changed), default=0.0),
        "non_finite_after": sum(records[n].get("non_finite_after") or 0 for n in changed),
        "changed_by_kind": dict(sorted(by_kind.items())),
        "layers_changed": sorted({layer_of(n) for n in changed} - {None}),
    }


def _space(ckpt: Checkpoint, where: Path) -> dict:
    weights, others = checkpoint_files(ckpt)
    need = sum(p.stat().st_size for p in (*weights.values(), *others.values()))
    probe = where
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        free = shutil.disk_usage(probe).free
    except OSError:
        free = None
    return {"output_bytes": need, "free_bytes": free, "enough_space": free is None or free >= need}


def _preview(ckpt: Checkpoint, source: Path, out: Path | None, edit: Edit, recipe: dict, job: ops.Job) -> dict:
    records, changed, same, max_abs = {}, [], [], {}
    names = list(ckpt.tensors)
    for i, name in enumerate(names):
        job.report(i / max(1, len(names)), name)
        info = ckpt.tensors[name]
        new = edit(name, info, ckpt)
        if new is None:
            continue
        new = np.asarray(new)
        if new.shape != info.shape:
            raise ops.OperationError(f"{name}: edit returned shape {new.shape}, stored shape is {info.shape}")
        rec = tensor_delta(info.dtype, info.dtype, stored_chunks(ckpt, name), encoded_chunks(new, info.dtype))
        rec.update({"dtype": info.dtype, "shape": list(info.shape), "elements": info.numel})
        records[name] = rec
        if rec["identical"]:
            same.append(name)
        else:
            changed.append(name)
            max_abs[name] = rec.get("max_abs_change", 0.0)
    return {"dry_run": True, "source": str(source), "changed": changed, "max_abs_change": max_abs,
            "unchanged_after_rounding": same,
            "tensors": {n: {k: v for k, v in records[n].items() if k != "identical"} for n in changed},
            "summary": summarize(ckpt, records, changed), "recipe": recipe,
            **_space(ckpt, Path(out).parent if out is not None else source.parent)}


def _open(path: Path) -> Checkpoint:
    try:
        return open_checkpoint(path)
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None


def seal(ckpt: Checkpoint, source: Path, built: Path, out: Path, touched: list[str], recipe: dict,
         state: State, job: ops.Job, steps: list | None = None) -> dict:
    """Measure `built` against its source, write the manifest and undo data, and publish it at `out`."""
    is_dir = built.is_dir()
    with _open(built) as b:
        records = {}
        for i, n in enumerate(touched):
            job.report(0.80 + 0.08 * i / max(1, len(touched)), "measuring " + n)
            records[n] = compare_tensor(ckpt, b, n)
    changed = [n for n in touched if not records[n]["identical"]]
    job.report(0.88, "hashing")
    source_hashes = checkpoint_hashes(ckpt)
    output_hashes = file_hashes(built)
    weights, _ = checkpoint_files(ckpt)
    source_id = checkpoint_id(source_hashes, weights)
    with _open(built) as b:
        output_id = checkpoint_id(output_hashes, [f.name for f in b.files])
    created = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    ident = hashlib.sha256(json.dumps([source_id, output_id, recipe, created], sort_keys=True, default=str).encode()).hexdigest()[:16]
    parent = read_manifest(source)
    record = {
        "llmscan": __version__, "manifest_version": 2, "id": ident, "created": created,
        "source": str(source.resolve()), "output": str(out.resolve()), "recipe": recipe, "changed": changed,
        "unchanged_after_rounding": [n for n in touched if records[n]["identical"]],
        "summary": summarize(ckpt, records, changed),
        "tensors": {n: {k: v for k, v in records[n].items() if k != "identical"} for n in changed},
        "source_sha256": source_hashes, "output_sha256": output_hashes,
        "source_id": source_id, "output_id": output_id, "source_structure_sha256": structure_sha256(ckpt),
        "parent": parent["id"] if parent and parent.get("output_id") == source_id and "id" in parent else None,
        "undo": None,
    }
    external = _undo_target(out, source)
    beside = _option("reversible") and _option("undo") is True
    if _option("reversible") and not beside:
        # pre-edit hashes of the changed tensors would confirm a guess of the original; the file hashes identify it
        record["tensors"] = {n: {k: v for k, v in t.items() if k != "before_sha256"} for n, t in record["tensors"].items()}
        record["undo_withheld"] = {"reason": "this operation removes or embeds a watermark; undo data would reverse it",
                                   "source_id": source_id, "kept_elsewhere": external is not None}
    if steps is not None:
        record["steps"] = steps
    undo_build = built / UNDO if is_dir else state.dir / "undo.bin"
    if external is not None:
        job.report(0.92, "writing undo data")
        staged = state.dir / "undo.external"
        container.write_patch(staged, ckpt, None, changed, {"manifest": ident, "source_id": source_id, "output_id": output_id},
                              original_hashes=source_hashes)
        record["undo_withheld"].update(sha256=sha256(staged), bytes=staged.stat().st_size)
        atomic.write(external, lambda tmp: shutil.copyfile(staged, tmp))
    if beside:
        job.report(0.92, "writing undo data")
        container.write_patch(undo_build, ckpt, None, changed, {"manifest": ident, "source_id": source_id, "output_id": output_id},
                              original_hashes=source_hashes)
        record["undo"] = {"file": UNDO if is_dir else out.name + "." + UNDO, "sha256": sha256(undo_build),
                          "bytes": undo_build.stat().st_size}
    text = json.dumps(record, indent=2) + "\n"
    final_manifest = out / MANIFEST if is_dir else out.with_name(out.name + "." + MANIFEST)
    job.report(0.98, "publishing")
    if is_dir:
        (built / MANIFEST).write_text(text, encoding="utf-8")
        container.publish(built, out)
    else:
        if out.exists() or out.is_symlink():
            raise ops.OperationError(f"{out} already exists; llmscan never overwrites a checkpoint")
        if record["undo"]:
            atomic.write(undo_path_for_file(out), lambda tmp: shutil.copyfile(undo_build, tmp))
        atomic.write_text(final_manifest, text)
        container.publish(built, out)  # last: an export that exists is complete
    result = {"dry_run": False, "output": str(out), "manifest": str(final_manifest), "changed": changed,
              "summary": record["summary"],
              "undo": str(undo_path_for_file(out) if not is_dir else out / UNDO) if record["undo"] else str(external) if external else None,
              "id": ident, "resumed_tensors": state.reused}
    if _option("history"):
        try:
            result["history_id"] = history.append({
                "kind": "modification", "op": recipe.get("op") if isinstance(recipe, dict) else None,
                "source": record["source"], "output": record["output"], "source_id": source_id, "output_id": output_id,
                "manifest_id": ident, "tensors_changed": len(changed), "summary": record["summary"], "recipe": recipe})
        except OSError as e:
            result["history_error"] = str(e)
    return result


def undo_path_for_file(out: Path) -> Path:
    return out.with_name(out.name + "." + UNDO)


def manifest_path_for_file(out: Path) -> Path:
    return out.with_name(out.name + "." + MANIFEST)


def apply_edit(source: str | Path, out: str | Path | None, edit: Edit, recipe: dict,
               dry_run: bool = False, job: ops.Job | None = None) -> dict:
    job = job or ops.Job()
    source = Path(source)
    if not _option("seed"):
        recipe = _without_seed(recipe)
    with _open(source) as ckpt:
        if dry_run:
            try:
                return _preview(ckpt, source, Path(out) if out is not None else None, edit, recipe, job)
            except CheckpointError as e:
                raise ops.OperationError(str(e)) from None
        if out is None:
            raise ops.OperationError("out is required unless dry_run is set")
        out = Path(out)
        container.refuse_output(out, source)
        _undo_target(out, source)
        space = _space(ckpt, out.parent)
        if not space["enough_space"]:
            raise ops.OperationError(f"{out.parent} has {space['free_bytes']} bytes free; the export needs at least {space['output_bytes']}")
        out.parent.mkdir(parents=True, exist_ok=True)
        state = State(out)
        keep = False
        try:
            before = fingerprint(ckpt)
            state.begin(source, recipe, before, job.workdir, _option("resumable") and _option("seed"))  # no seed in the key: no reuse

            def cached_edit(name, info, c):
                job.check()
                rec = state.cached(name)
                if rec is not None:
                    if rec["none"]:
                        return None
                    data = state.load(name)
                    if data is not None and len(data) == info.nbytes and info.dtype in FLOAT_DTYPES:
                        state.reused += 1
                        return decode_stored(data, info.dtype, info.shape)
                new = edit(name, info, c)
                if state.resumable:
                    if new is None:
                        state.store(name, None)
                    elif np.shape(new) == info.shape:
                        state.store(name, encode(np.asarray(new), info.dtype))
                return new

            built = state.build / out.name
            touched = write_like(ckpt, built, cached_edit, lambda f, m: job.report(0.8 * f, m))
            if fingerprint(ckpt) != before:
                raise ops.OperationError(f"{source} changed while it was being read; nothing was written")
            return seal(ckpt, source, built, out, touched, recipe, state, job)
        except (ops.Cancelled, KeyboardInterrupt):
            keep = state.resumable  # a cancelled replayable run can be resumed
            raise
        except CheckpointError as e:
            raise ops.OperationError(str(e)) from None
        finally:
            state.release(keep)
