"""Operations in groups `patch` and `history`: the registry view of `llmscan.patch`."""

from __future__ import annotations

import fnmatch
from pathlib import Path

import numpy as np

from llmscan import inventory, ops, patch
from llmscan.ops import Param
from llmscan.patch import container, history, journal, recipes, report
from llmscan.patch.hashing import checkpoint_files, checkpoint_hashes, checkpoint_id
from llmscan.safetensors_io import FLOAT_DTYPES

DRY = Param("dry_run", "bool", "report what would happen without writing anything", default=False)
STORE = Param("store", "path", "history directory (default: $LLMSCAN_HOME or ~/.llmscan)", advanced=True)


@ops.operation(
    "patch.scale",
    "Multiply every float tensor whose name matches a pattern by a factor (the smallest reversible edit).",
    [Param("model", "path", "model directory or .safetensors file", required=True),
     Param("out", "path", "new path for the edited copy"),
     Param("pattern", "str", "shell-style pattern on tensor names, e.g. *.layers.3.mlp.down_proj.weight", required=True),
     Param("factor", "float", "multiplier", required=True), DRY],
    writes=True,
)
def scale(job: ops.Job, p: dict) -> dict:
    """Peak memory: one matching tensor as float32 (float64 for F64) plus its encoded bytes."""
    def edit(name, info, ckpt):
        if info.dtype not in FLOAT_DTYPES or not fnmatch.fnmatchcase(name, p["pattern"]):
            return None
        with np.errstate(all="ignore"):  # non-finite results are counted in the report, not warned about
            return (ckpt.to_float64(name) if info.dtype == "F64" else ckpt.to_float32(name)) * p["factor"]

    return patch.apply_edit(p["model"], p["out"], edit, patch.recipe_for("patch.scale", p), p["dry_run"], job)


@ops.operation(
    "patch.hash",
    "SHA-256 of every file of a checkpoint, its weights id and structure id.",
    [Param("model", "path", "model directory, .safetensors or .gguf file", required=True),
     Param("tensors", "bool", "also hash every tensor and give a header-independent content hash", default=False)],
)
def hash_(job: ops.Job, p: dict) -> dict:
    return report.hash_checkpoint(p["model"], p["tensors"], job)


@ops.operation(
    "patch.diff",
    "Tensor-level report of how an export differs from its source.",
    [Param("export", "path", "the modified checkpoint", required=True),
     Param("source", "path", "the original (default: the source named in the export's manifest)"),
     Param("report", "path", "write every differing tensor to this new .json or .csv file"),
     Param("top", "int", "how many tensors to include in the result, largest change first (0 = all)", default=20, minimum=0)],
)
def diff(job: ops.Job, p: dict) -> dict:
    return report.diff(p["export"], p["source"], p["report"], p["top"], job)


@ops.operation(
    "patch.verify",
    "Check an export's files (and optionally its source) against the SHA-256 hashes in its manifest.",
    [Param("export", "path", "an llmscan export", required=True),
     Param("source", "str", "also check the original: a path, or 'auto' for the path in the manifest"),
     Param("tensors", "bool", "re-hash each changed tensor to localize damage", default=False, advanced=True)],
)
def verify(job: ops.Job, p: dict) -> dict:
    return report.verify(p["export"], p["source"], p["tensors"], job)


@ops.operation(
    "patch.validate",
    "Validate an export: headers, hashes, structure, finite values, and optionally load it and generate.",
    [Param("export", "path", "the checkpoint to validate", required=True),
     Param("source", "path", "the original, for the structure check (default: from the manifest)"),
     Param("deep", "bool", "scan every float tensor for NaN/Inf, not only the changed ones", default=False),
     Param("load", "bool", "load the model with the runtime and generate (needs llmscan[runtime])", default=False),
     Param("prompt", "str", "prompt for the runtime check", default="The capital of France is", advanced=True),
     Param("max_new_tokens", "int", "tokens to generate in the runtime check", default=16, minimum=1, maximum=512, advanced=True),
     Param("device", "str", "auto, cpu, cuda or mps", default="auto", advanced=True)],
)
def validate(job: ops.Job, p: dict) -> dict:
    return report.validate(p["export"], p["source"], p["deep"], p["load"], p["prompt"], p["max_new_tokens"], p["device"], job)


def _rollback_plan(export: Path, patch_file: Path) -> dict:
    index = container.read_index(patch_file)
    side = index["sides"]["undo"]
    return {"patch": str(patch_file), "restores_tensors": len(side["tensors"]),
            "restores_bytes": sum(t["nbytes"] for t in side["tensors"].values()),
            "files": {rel: {"size": f["size"], "sha256": f["sha256"]} for rel, f in side["files"].items()}}


@ops.operation(
    "patch.rollback",
    "Rebuild the original checkpoint, byte for byte, from an export and its undo data.",
    [Param("export", "path", "an llmscan export (or any checkpoint a patch file was made against)", required=True),
     Param("out", "path", "new path for the restored original"),
     Param("patch", "path", "patch file to use (default: the undo data stored with the export)", advanced=True), DRY],
    writes=True,
)
def rollback(job: ops.Job, p: dict) -> dict:
    """Peak memory: 1 MiB blocks. Every rebuilt file is checked against its recorded SHA-256 before it is published."""
    export = Path(p["export"])
    patch_file = Path(p["patch"]) if p["patch"] else patch.undo_path(export)
    withheld = (patch.read_manifest(export) or {}).get("undo_withheld")
    if not patch_file.is_file() and withheld:
        raise ops.OperationError(
            f"{export} was exported with undo data withheld ({withheld.get('reason', 'by the operation that made it')}); "
            f"it cannot be rolled back from the export alone. Its source has id {withheld.get('source_id')}"
            + ("; pass patch=<the file written with undo=...> to rebuild it" if withheld.get("kept_elsewhere") else ""))
    if not patch_file.is_file():
        raise ops.OperationError(f"{export} has no undo data ({patch_file}); it was exported without it or the file was removed")
    plan = _rollback_plan(export, patch_file)
    if p["dry_run"]:
        return {"dry_run": True, **plan}
    if not p["out"]:
        raise ops.OperationError("out is required unless dry_run is set")
    result = container.reconstruct(export, patch_file, "undo", Path(p["out"]), job, patch.recipe_for("patch.rollback", p, "export"))
    m = patch.read_manifest(export) or {}
    expected = m.get("source_sha256") or {}
    result["matches_manifest_source"] = all(expected.get(rel) == h for rel, h in result["files"].items()) if expected else None
    try:
        result["history_id"] = history.append({
            "kind": "rollback", "source": str(export.resolve()), "output": str(Path(p["out"]).resolve()),
            "source_id": m.get("output_id"), "output_id": m.get("source_id"), "manifest_id": m.get("id")})
    except OSError as e:
        result["history_error"] = str(e)
    return {"dry_run": False, **result}


@ops.operation(
    "patch.create",
    "Write a reversible patch file between any two checkpoints (e.g. a base model and a third-party fine-tune).",
    [Param("source", "path", "the original checkpoint", required=True),
     Param("export", "path", "the modified checkpoint", required=True),
     Param("out", "path", "new path for the patch file"),
     Param("two_way", "bool", "also store the export's changed tensors, so the patch can rebuild the export from the original", default=False),
     DRY],
    writes=True,
)
def create(job: ops.Job, p: dict) -> dict:
    """Peak memory: 1 MiB blocks. The patch is as large as the tensors that differ (twice that with two_way)."""
    source, export = Path(p["source"]), Path(p["export"])
    with patch._open(source) as a, patch._open(export) as b:
        if a.path.is_dir() != b.path.is_dir():
            raise ops.OperationError("source and export must both be files or both be directories")
        names = list(a.tensors)
        undo = []
        for i, n in enumerate(names):
            job.report(0.5 * i / max(1, len(names)), n)
            if n not in b.tensors or a.tensors[n].nbytes != b.tensors[n].nbytes or not inventory.bytes_equal(a, b, n):
                undo.append(n)
        same = set(names) - set(undo)
        redo = [n for n in b.tensors if n not in same]
        plan = {"tensors_stored": len(undo), "undo_bytes": sum(a.tensors[n].nbytes for n in undo),
                "redo_bytes": sum(b.tensors[n].nbytes for n in redo) if p["two_way"] else 0, "two_way": p["two_way"]}
        if p["dry_run"]:
            return {"dry_run": True, **plan}
        if not p["out"]:
            raise ops.OperationError("out is required unless dry_run is set")
        out = Path(p["out"])
        container.refuse_output(out, source, export)
        out.parent.mkdir(parents=True, exist_ok=True)
        ha, hb = checkpoint_hashes(a), checkpoint_hashes(b)
        meta = {"source": str(source.resolve()), "export": str(export.resolve()),
                "source_id": checkpoint_id(ha, checkpoint_files(a)[0]), "output_id": checkpoint_id(hb, checkpoint_files(b)[0])}
        state = journal.State(out)
        try:
            state.begin(source, patch.recipe_for("patch.create", p, "source"), [], None, False)
            built = state.build / out.name
            sub = ops.Job(progress=lambda f, m: job.report(0.5 + 0.5 * f, m), _stop=job._stop)
            container.write_patch(built, a, b if p["two_way"] else None, undo, meta, redo, ha, hb, sub)
            container.publish(built, out)
        finally:
            state.release(keep=False)
    return {"dry_run": False, "output": str(out), "bytes": out.stat().st_size, "sha256": patch.sha256(out), **plan, **meta}


@ops.operation(
    "patch.apply",
    "Apply a patch file to the checkpoint it was made against: 'redo' rebuilds the export, 'undo' the original.",
    [Param("model", "path", "the checkpoint to start from (the original for redo, the export for undo)", required=True),
     Param("patch", "path", "a patch file from patch.create, or an export's undo data", required=True),
     Param("out", "path", "new path for the rebuilt checkpoint", required=True),
     Param("side", "choice", "which checkpoint to rebuild", default="redo", choices=("redo", "undo"))],
    writes=True,
)
def apply(job: ops.Job, p: dict) -> dict:
    """Peak memory: 1 MiB blocks. Fails without writing if the result would not match the recorded SHA-256."""
    return container.reconstruct(Path(p["model"]), Path(p["patch"]), p["side"], Path(p["out"]), job,
                                 patch.recipe_for("patch.apply", p))


@ops.operation(
    "patch.recover",
    "List, clean up or resume writes that were interrupted (crash, kill, power loss).",
    [Param("path", "path", "an output path, or a directory to scan for interrupted jobs", required=True),
     Param("action", "choice", "what to do with interrupted jobs", default="list", choices=("list", "clean", "resume"))],
    writes=True,
)
def recover(job: ops.Job, p: dict) -> dict:
    return journal.recover(p["path"], p["action"], job)


@ops.operation(
    "patch.recipe_save",
    "Save how an export was made as a JSON recipe that can be applied to other compatible models.",
    [Param("export", "path", "an llmscan export", required=True), Param("out", "path", "new .json path for the recipe"), DRY],
    writes=True,
)
def recipe_save(job: ops.Job, p: dict) -> dict:
    if not p["dry_run"] and not p["out"]:
        raise ops.OperationError("out is required unless dry_run is set")
    return recipes.save(p["export"], p["out"], p["dry_run"])


@ops.operation(
    "patch.recipe_check",
    "Say whether a recipe can be applied to a model, and if not, why.",
    [Param("recipe", "path", "a recipe file", required=True), Param("model", "path", "the model to check", required=True),
     Param("strict", "bool", "require the same tensor names and shapes as the recipe's original model", default=True)],
)
def recipe_check(job: ops.Job, p: dict) -> dict:
    return recipes.check(recipes.load(p["recipe"]), p["model"], p["strict"])


@ops.operation(
    "patch.recipe_apply",
    "Apply a saved recipe to a compatible model; refuses an incompatible one before computing anything.",
    [Param("recipe", "path", "a recipe file", required=True), Param("model", "path", "the model to modify", required=True),
     Param("out", "path", "new path for the export"),
     Param("strict", "bool", "require the same tensor names and shapes as the recipe's original model", default=True), DRY],
    writes=True,
)
def recipe_apply(job: ops.Job, p: dict) -> dict:
    return recipes.apply(p["recipe"], p["model"], p["out"], p["dry_run"], p["strict"], job)


def _model_id(model: str, rehash: bool) -> str:
    m = patch.read_manifest(model)
    if m and m.get("output_id") and not rehash:
        return m["output_id"]
    with patch._open(Path(model)) as c:
        return checkpoint_id(checkpoint_hashes(c), checkpoint_files(c)[0])


@ops.operation(
    "history.list",
    "List recorded modifications, rollbacks and experiments, newest first.",
    [Param("kind", "choice", "only this kind of event", choices=("modification", "rollback", "experiment")),
     Param("model", "path", "only events that name this path"),
     Param("text", "str", "only events containing this text"),
     Param("limit", "int", "at most this many", default=50, minimum=1), STORE],
)
def history_list(job: ops.Job, p: dict) -> dict:
    found = history.find(p["store"], p["kind"], p["model"], None, p["text"], p["limit"])
    brief = [{k: e.get(k) for k in ("id", "time", "kind", "op", "name", "source", "output", "model", "tensors_changed") if e.get(k) is not None}
             for e in found]
    return {"store": str(history.store_path(p["store"])), "events": brief}


@ops.operation(
    "history.show",
    "Show one history event in full.",
    [Param("id", "str", "event id, or a unique prefix of it", required=True), STORE],
)
def history_show(job: ops.Job, p: dict) -> dict:
    return history.get(p["id"], p["store"])


@ops.operation(
    "history.record",
    "Record an experiment (parameters, results, notes) against a checkpoint in the local history.",
    [Param("name", "str", "short name of the experiment", required=True),
     Param("model", "path", "the checkpoint the experiment ran on"),
     Param("params", "json", "configuration used, as JSON"),
     Param("results", "json", "measurements, as JSON"),
     Param("notes", "str", "free text"),
     Param("tags", "json", "list of tags"),
     Param("rehash", "bool", "hash the model's files even if it has a manifest", default=False, advanced=True), STORE, DRY],
    writes=True,
)
def history_record(job: ops.Job, p: dict) -> dict:
    event = {"kind": "experiment", "name": p["name"], "params": p["params"], "results": p["results"],
             "notes": p["notes"], "tags": p["tags"] or []}
    if p["model"]:
        event["model"] = str(Path(p["model"]).resolve())
        event["model_id"] = _model_id(p["model"], p["rehash"])
    if p["dry_run"]:
        return {"dry_run": True, "event": event}
    return {"dry_run": False, "id": history.append(event, p["store"] or history.store_path()), "store": str(history.store_path(p["store"]))}


@ops.operation(
    "history.lineage",
    "Trace a checkpoint back through recorded modifications to its original, with experiments on the way.",
    [Param("model", "path", "a checkpoint", required=True),
     Param("rehash", "bool", "hash the model's files even if it has a manifest", default=False, advanced=True), STORE],
)
def history_lineage(job: ops.Job, p: dict) -> dict:
    """Uses the history store, then the chain of manifests on disk for steps the store does not know."""
    model_id = _model_id(p["model"], p["rehash"])
    out = history.lineage(model_id, p["store"])
    known = {s.get("manifest_id") for s in out["steps"]}
    chain, m = [], patch.read_manifest(p["model"])
    while m and m.get("id") not in known:
        chain.insert(0, {"manifest_id": m.get("id"), "time": m.get("created"), "source": m.get("source"), "output": m.get("output"),
                         "source_id": m.get("source_id"), "output_id": m.get("output_id"), "recipe": m.get("recipe"),
                         "tensors_changed": len(m.get("changed", []))})
        m = patch.read_manifest(m["source"]) if m.get("parent") else None
    out["manifest_steps"] = chain
    return out
