"""Modification recipes: a JSON description of how an export was made, replayable on other models.

A recipe file holds the ordered operations (name and parameters, without the model and output
paths) and what a model must look like for them to apply: the names and shapes of the tensors
the recipe changed, and the structure id of the model it was made on. `apply` refuses a model
that does not match, before anything is computed or written.

Multi-step recipes run each step into a private intermediate copy that is deleted as soon as the
next step has read it, so peak disk is the export plus one intermediate; the final export's
manifest and undo data are relative to the model the recipe was applied to. Peak memory is that
of the operations themselves.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from llmscan import __version__, atomic, inventory, ops
from llmscan import patch
from llmscan.patch import container
from llmscan.patch.hashing import MANIFEST, UNDO, fingerprint, structure_sha256
from llmscan.patch.journal import State, replayable

FORMAT = 1


def _strip(recipe: dict) -> dict:
    sp, op = recipe.get("source_param", "model"), recipe.get("out_param", "out")
    return {"op": recipe["op"], "params": {k: v for k, v in recipe["params"].items() if k not in (sp, op)},
            "source_param": sp, "out_param": op}


def from_export(export: str | Path) -> dict:
    """Build a recipe from an export's manifest, following the chain of manifests back to an original."""
    export = Path(export)
    m = patch.read_manifest(export)
    if m is None:
        raise ops.OperationError(f"{export} has no llmscan manifest; a recipe can only be saved from an llmscan export")
    chain = [m]
    while chain[0].get("parent"):
        parent = patch.read_manifest(chain[0]["source"])
        if not parent or parent.get("id") != chain[0]["parent"]:
            break
        chain.insert(0, parent)
    steps, tensors = [], {}
    for link in chain:
        recipes = link.get("steps") or [link.get("recipe")]
        for r in recipes:
            if not replayable(r):
                raise ops.OperationError(
                    f"the export {link.get('output')} was written without a replayable recipe "
                    "(its operation did not use llmscan.patch.recipe_for), so it cannot be saved as one")
            steps.append(_strip(r))
        for name, rec in (link.get("tensors") or {}).items():
            tensors[name] = {"shape": rec["shape"], "dtype": rec["dtype"]}
    root = chain[0]
    return {
        "llmscan_recipe": FORMAT, "llmscan": __version__, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "steps": steps,
        "compatible": {"structure_sha256": root.get("source_structure_sha256"), "tensors": tensors},
        "origin": {"source_id": root.get("source_id"), "output_id": m.get("output_id"), "manifest_id": m.get("id"),
                   "complete_chain": not root.get("parent")},
    }


def save(export: str | Path, out: str | Path, dry_run: bool = False) -> dict:
    recipe = from_export(export)
    if dry_run:
        return {"dry_run": True, "recipe": recipe}
    out = Path(out)
    container.refuse_output(out, Path(export))
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic.write_text(out, json.dumps(recipe, indent=2) + "\n")
    return {"dry_run": False, "output": str(out), "steps": len(recipe["steps"]),
            "operations": [s["op"] for s in recipe["steps"]], "tensors": len(recipe["compatible"]["tensors"])}


def load(path: str | Path) -> dict:
    try:
        recipe = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as e:
        raise ops.OperationError(f"{path}: {e.strerror or e}") from None
    except ValueError as e:
        raise ops.OperationError(f"{path}: not valid JSON ({e})") from None
    if not isinstance(recipe, dict) or recipe.get("llmscan_recipe") != FORMAT:
        raise ops.OperationError(f"{path}: not an llmscan recipe (format {FORMAT})")
    steps = recipe.get("steps")
    if not isinstance(steps, list) or not steps or not all(isinstance(s, dict) and replayable(s) for s in steps):
        raise ops.OperationError(f"{path}: recipe has no valid steps")
    if not isinstance(recipe.get("compatible"), dict):
        raise ops.OperationError(f"{path}: recipe does not say which models it applies to")
    return recipe


def check(recipe: dict, model: str | Path, strict: bool = True) -> dict:
    """Why `model` can or cannot take this recipe. `strict` also requires the same full structure."""
    want = recipe["compatible"]
    with patch._open(Path(model)) as c:
        missing, shapes = [], []
        for name, spec in (want.get("tensors") or {}).items():
            t = c.tensors.get(name)
            if t is None:
                missing.append(name)
            elif list(t.shape) != list(spec["shape"]):
                shapes.append({"name": name, "recipe": spec["shape"], "model": list(t.shape)})
        structure = structure_sha256(c)
    same = want.get("structure_sha256") in (None, structure)
    unknown = [s["op"] for s in recipe["steps"] if s["op"] not in {o.name for o in ops.all_operations()}]
    ok = not missing and not shapes and not unknown and (same or not strict)
    return {"compatible": ok, "missing_tensors": missing, "shape_mismatches": shapes, "same_structure": same,
            "unknown_operations": unknown, "strict": strict}


def _explain(model, c: dict) -> str:
    parts = []
    if c["unknown_operations"]:
        parts.append(f"this llmscan has no operation {', '.join(c['unknown_operations'])}")
    if c["missing_tensors"]:
        parts.append(f"{len(c['missing_tensors'])} tensors the recipe changes are missing (e.g. {c['missing_tensors'][0]})")
    if c["shape_mismatches"]:
        s = c["shape_mismatches"][0]
        parts.append(f"{len(c['shape_mismatches'])} tensors have another shape (e.g. {s['name']}: recipe {s['recipe']}, model {s['model']})")
    if not parts and not c["same_structure"]:
        parts.append("its tensor names and shapes differ from the model the recipe was made on (strict=false allows this)")
    return f"recipe is not compatible with {model}: " + "; ".join(parts)


def _run_step(step: dict, model: Path, out: Path | None, dry_run: bool, job: ops.Job):
    op = ops.get(step["op"])
    params = dict(step["params"])
    params[step.get("source_param", "model")] = str(model)
    if out is not None:
        params[step.get("out_param", "out")] = str(out)
    if any(p.name == "dry_run" for p in op.params):
        params["dry_run"] = dry_run
    elif dry_run:
        raise ops.OperationError(f"{op.name} has no dry run")
    return ops.run(op.name, params, job)


def apply(recipe_path: str | Path, model: str | Path, out: str | Path | None, dry_run: bool = False,
          strict: bool = True, job: ops.Job | None = None) -> dict:
    job = job or ops.Job()
    recipe = load(recipe_path)
    model = Path(model)
    compat = check(recipe, model, strict)
    if not compat["compatible"]:
        raise ops.OperationError(_explain(model, compat))
    steps = recipe["steps"]
    if dry_run:
        first = _run_step(steps[0], model, None, True, job)
        return {"dry_run": True, "compatibility": compat, "steps": [s["op"] for s in steps], "first_step": first,
                "note": None if len(steps) == 1 else "later steps depend on the result of earlier ones; only the first is previewed"}
    if out is None:
        raise ops.OperationError("out is required unless dry_run is set")
    out = Path(out)
    container.refuse_output(out, model)
    if len(steps) == 1:
        result = _run_step(steps[0], model, out, False, job)
        return {"dry_run": False, "compatibility": compat, "steps": [steps[0]["op"]], **result}
    out.parent.mkdir(parents=True, exist_ok=True)
    state = State(out)
    try:
        with patch._open(model) as src:
            me = patch.recipe_for("patch.recipe_apply", {"recipe": str(Path(recipe_path).resolve()), "model": str(model),
                                                         "out": str(out), "strict": strict})
            state.begin(model, me, fingerprint(src), None, False)
            current, previous = model, None
            for i, step in enumerate(steps):
                target = state.build / f"step{i}" / out.name
                target.parent.mkdir()
                sub = ops.Job(progress=lambda f, m, i=i: job.report(0.8 * (i + f) / len(steps), f"step {i + 1}/{len(steps)}: {m}"),
                              workdir=job.workdir, _stop=job._stop)
                with patch.options(history=False, reversible=False, resumable=False):
                    _run_step(step, current, target, False, sub)
                if previous is not None:
                    shutil.rmtree(previous, ignore_errors=True)
                current, previous = target, target.parent
            built = current
            for leftover in (built / MANIFEST, built / UNDO):
                if built.is_dir() and leftover.exists():
                    leftover.unlink()
            with patch._open(built) as b:
                if set(b.tensors) != set(src.tensors):
                    raise ops.OperationError("the recipe changed the set of tensors; such exports cannot be sealed against the original")
                touched = [n for n in src.tensors if not inventory.bytes_equal(src, b, n)]
            result = patch.seal(src, model, built, out, touched, me, state, job, steps=[
                {**s, "params": {**s["params"]}} for s in steps])
        return {"compatibility": compat, "steps": [s["op"] for s in steps], **result}
    finally:
        state.release(keep=False)
