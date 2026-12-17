"""Saved experiments: one file holds an operation, its parameters, the environment and the result.

`lab.experiment` runs any read-only operation and writes the file; `lab.replay` runs it again
and reports whether the result reproduces. Model directories and input files are fingerprinted so
a replay can say when it ran against different weights.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from llmscan import __version__, atomic, ops, patch

FORMAT = 1
SMALL = 64 << 20


def _fingerprint(path: Path, hash_weights: bool) -> dict:
    if path.is_dir():
        files = sorted(f for f in path.iterdir() if f.is_file())
        out = {"files": {f.name: f.stat().st_size for f in files}}
        if (path / "config.json").is_file():
            out["config_sha256"] = patch.sha256(path / "config.json")
        if hash_weights:
            out["sha256"] = {f.name: patch.sha256(f) for f in files}
        return out
    if path.is_file():
        size = path.stat().st_size
        return {"bytes": size} | ({"sha256": patch.sha256(path)} if size <= SMALL or hash_weights else {})
    return {"missing": True}


def _inputs(op: ops.Operation, params: dict, hash_weights: bool) -> dict:
    return {p.name: _fingerprint(Path(params[p.name]), hash_weights) for p in op.params
            if p.type == "path" and params.get(p.name) and p.name != "out"}


def _environment(params: dict) -> dict:
    env = {"llmscan": __version__, "python": sys.version.split()[0], "platform": platform.platform(),
           "machine": platform.machine(), "numpy": np.__version__}
    for mod in ("torch", "transformers"):
        try:
            env[mod] = __import__(mod).__version__
        except ImportError:
            env[mod] = None
    if env["torch"]:
        from llmscan import runtime
        env["device"] = runtime.pick_device(params.get("device") or "auto")
    return env


def _digest(result: Any) -> str:
    return hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()


def _runnable(name: str) -> ops.Operation:
    op = ops.get(name)
    if op.writes or name in ("lab.experiment", "lab.replay"):
        raise ops.OperationError(f"{name} writes files; only read-only operations can be saved as experiments")
    return op


def _differences(a: Any, b: Any, tol: float, path: str = "") -> tuple[float, list[str]]:
    """Largest numeric difference and the paths that differ beyond `tol` (relative to max(1, |x|))."""
    if isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str) or a is None or b is None:
        return (0.0, []) if a == b and type(a) is type(b) else (math.inf, [path or "."])
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        d = abs(a - b)
        return d, ([path or "."] if d > tol * max(1.0, abs(a), abs(b)) else [])
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return math.inf, [path or "."]
        pairs = [(f"{path}.{k}" if path else k, a[k], b[k]) for k in a]
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return math.inf, [path or "."]
        pairs = [(f"{path}[{i}]", x, y) for i, (x, y) in enumerate(zip(a, b))]
    else:
        return math.inf, [path or "."]
    worst, where = 0.0, []
    for sub, x, y in pairs:
        d, w = _differences(x, y, tol, sub)
        worst = max(worst, d)
        where.extend(w)
    return worst, where


@ops.operation(
    "lab.experiment",
    "Run a read-only operation and save it as an experiment file: operation, parameters, environment, input "
    "fingerprints and the result, so it can be replayed.",
    [ops.Param("op", "str", "operation to run, e.g. lab.intervene", required=True),
     ops.Param("params", "json", "that operation's parameters", required=True),
     ops.Param("out", "path", "experiment file to write (.json, must not exist)"),
     ops.Param("note", "str", "free text stored with the experiment"),
     ops.Param("hash_weights", "bool", "hash every model file (slow for large models) instead of sizes only",
               default=False, advanced=True),
     ops.Param("dry_run", "bool", "check the parameters and inputs without running", default=False)],
    writes=True,
)
def experiment(job: ops.Job, p: dict) -> dict:
    op = _runnable(p["op"])
    if not isinstance(p["params"], dict):
        raise ops.OperationError("params: expected an object")
    params = op.validate(p["params"])
    if p["dry_run"]:
        return {"dry_run": True, "op": op.name, "params": params, "inputs": _inputs(op, params, False)}
    if not p["out"]:
        raise ops.OperationError("out is required unless dry_run is set")
    out = Path(p["out"])
    if out.exists() or out.is_symlink():
        raise ops.OperationError(f"{out} already exists; choose a new name")
    result = json.loads(json.dumps(op.fn(job, params)))
    record = {"llmscan_experiment": FORMAT, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "note": p["note"], "op": op.name, "params": p["params"], "environment": _environment(params),
              "inputs": _inputs(op, params, p["hash_weights"]), "result_sha256": _digest(result), "result": result}
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic.write_text(out, json.dumps(record, indent=1) + "\n")
    return {"dry_run": False, "experiment": str(out), "op": op.name, "result_sha256": record["result_sha256"], "result": result}


@ops.operation(
    "lab.replay",
    "Run a saved experiment again and report whether its result reproduces.",
    [ops.Param("experiment", "path", "experiment file from lab.experiment", required=True),
     ops.Param("tolerance", "float", "allowed numeric difference, relative to max(1, |value|)", default=1e-3, minimum=0.0),
     ops.Param("device", "choice", "run on a different device than the one recorded", choices=("auto", "cpu", "cuda", "mps"),
               advanced=True),
     ops.Param("include_result", "bool", "return the new result as well", default=False, advanced=True)],
)
def replay(job: ops.Job, p: dict) -> dict:
    try:
        record = json.loads(Path(p["experiment"]).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ops.OperationError(f"cannot read {p['experiment']}: {e}") from None
    if not isinstance(record, dict) or record.get("llmscan_experiment") != FORMAT or not isinstance(record.get("params"), dict) \
            or not isinstance(record.get("op"), str) or "result" not in record:
        raise ops.OperationError(f"{p['experiment']} is not an llmscan experiment file")
    if _digest(record["result"]) != record.get("result_sha256"):
        raise ops.OperationError("the saved result does not match its recorded hash; the file was edited")
    op = _runnable(record["op"])
    raw = dict(record["params"])
    if p["device"] and any(q.name == "device" for q in op.params):
        raw["device"] = p["device"]
    params = op.validate(raw)
    hashed = any("sha256" in v and "files" in v for v in record.get("inputs", {}).values())
    now = _inputs(op, params, hashed)
    changed = sorted(k for k in set(now) | set(record.get("inputs", {})) if now.get(k) != record.get("inputs", {}).get(k))
    result = json.loads(json.dumps(op.fn(job, params)))
    worst, where = _differences(record["result"], result, p["tolerance"])
    env = _environment(params)
    out = {"experiment": str(p["experiment"]), "op": op.name, "reproduced": not where,
           "identical": _digest(result) == record["result_sha256"],
           "max_numeric_difference": None if math.isinf(worst) else worst, "tolerance": p["tolerance"],
           "differences": where[:20], "difference_count": len(where), "inputs_changed": changed,
           "environment_changed": {k: [record.get("environment", {}).get(k), v] for k, v in env.items()
                                   if record.get("environment", {}).get(k) != v}}
    if p["include_result"]:
        out["result"] = result
    return out
