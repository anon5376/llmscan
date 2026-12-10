"""Run registry operations in threads and keep what the UI needs to show about each run."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import secrets
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from llmscan import ops

KEEP = 50  # finished jobs remembered; older ones are dropped
INSTALL_HINT = {"torch": "pip install 'llmscan[runtime]'", "transformers": "pip install 'llmscan[runtime]'",
                "safetensors": "pip install 'llmscan[runtime]'"}


def cache_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "llmscan"


def clean(value: Any) -> Any:
    """Make a result strict JSON: NaN and infinities become null, unknown objects become text."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [clean(v) for v in value]
    if hasattr(value, "tolist"):  # numpy scalars and arrays
        return clean(value.tolist())
    if hasattr(value, "to_dict"):
        return clean(value.to_dict())
    return str(value)


def peak_rss() -> int | None:
    try:
        import resource
    except ImportError:  # Windows
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def missing_requirements(op: ops.Operation) -> list[str]:
    return [name for name in op.requires if importlib.util.find_spec(name.split(".")[0]) is None]


class Run:
    def __init__(self, op: ops.Operation, params: dict, workdir: Path | None):
        self.id = secrets.token_hex(8)
        self.op = op
        self.params = params
        self.state = "running"  # running | done | failed | cancelled
        self.fraction: float | None = None  # None until the operation first reports
        self.message = ""
        self.started = time.time()
        self.finished: float | None = None
        self.result: Any = None
        self.error: dict | None = None
        self.cancel_requested = False
        self.job = ops.Job(progress=self._progress, workdir=workdir)

    def _progress(self, fraction: float, message: str) -> None:
        self.fraction, self.message = fraction, message

    def describe(self) -> dict:
        elapsed = (self.finished or time.time()) - self.started
        eta = None
        if self.state == "running" and self.fraction and self.fraction >= 0.02 and elapsed >= 1:
            eta = elapsed * (1 - self.fraction) / self.fraction
        return {
            "id": self.id, "operation": self.op.name, "params": self.params, "state": self.state,
            "fraction": self.fraction, "message": self.message, "elapsed_seconds": elapsed, "eta_seconds": eta,
            "cancel_requested": self.cancel_requested, "result": self.result, "error": self.error,
            "peak_rss_bytes": peak_rss() if self.state != "running" else None,
        }


class Jobs:
    def __init__(self, workroot: Path | None = None):
        self._runs: dict[str, Run] = {}
        self._lock = threading.Lock()
        self.workroot = workroot

    def start(self, name: str, params: dict) -> Run:
        op = ops.get(name)
        values = op.validate(params)  # OperationError here reaches the caller before anything starts
        missing = missing_requirements(op)
        if missing:
            hint = INSTALL_HINT.get(missing[0])
            raise ops.OperationError(f"{op.name} needs {', '.join(missing)}, which is not installed"
                                     + (f". Install it with: {hint}" if hint else ""))
        workdir = None
        if self.workroot is not None:  # same operation and parameters -> same directory, so work can resume
            key = hashlib.sha256(json.dumps([name, clean(values)], sort_keys=True).encode()).hexdigest()[:16]
            workdir = self.workroot / key
        run = Run(op, clean(values), workdir)
        with self._lock:
            done = [r for r in self._runs.values() if r.state != "running"]
            for old in done[: max(0, len(done) - KEEP)]:
                del self._runs[old.id]
            self._runs[run.id] = run
        threading.Thread(target=self._work, args=(run, values), name=f"llmscan-job-{run.id}", daemon=True).start()
        return run

    def _work(self, run: Run, values: dict) -> None:
        state, result, error = "done", None, None
        try:
            if run.job.workdir is not None:
                run.job.workdir.mkdir(parents=True, exist_ok=True)
            result = clean(run.op.fn(run.job, values))
        except ops.Cancelled:
            state = "cancelled"
        except ops.OperationError as e:
            state, error = "failed", {"kind": "input", "message": str(e)}
        except MemoryError:
            state, error = "failed", {"kind": "memory", "message":
                                      "The computer ran out of memory during this operation. Close other programs, "
                                      "or choose a smaller model or a lighter setting."}
        except KeyboardInterrupt:
            state = "cancelled"
        except BaseException as e:  # noqa: BLE001 - a job thread must always end in a reported state
            text = str(e).strip()
            if isinstance(e, OSError) and e.strerror:
                text = f"{e.strerror}: {e.filename}" if e.filename else e.strerror
            state, error = "failed", {"kind": "internal", "message": text or type(e).__name__,
                                      "type": type(e).__name__, "detail": traceback.format_exc()}
        if run.job.workdir is not None:
            try:
                run.job.workdir.rmdir()  # only removes it when the operation left nothing to resume from
            except OSError:
                pass
        run.result, run.error, run.finished = result, error, time.time()
        if state == "done":
            run.fraction = 1.0
        run.state = state

    def get(self, run_id: str) -> Run | None:
        with self._lock:
            return self._runs.get(run_id)

    def cancel(self, run_id: str) -> Run | None:
        run = self.get(run_id)
        if run is not None and run.state == "running":
            run.cancel_requested = True
            run.job.cancel()
        return run

    def cancel_all(self) -> None:
        with self._lock:
            runs = list(self._runs.values())
        for run in runs:
            run.job.cancel()
