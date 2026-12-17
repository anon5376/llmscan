"""The job worker: `python -m llmscan.jobs.worker JOBDIR` runs one job directory to a final state.

It reads `config.json`, seeds the random number generators, runs the operation with a `Job`
whose progress goes to `events.jsonl` and whose `workdir` is `JOBDIR/work`, and records the
outcome in `state.json` and `result.json`. It stops cooperatively when `JOBDIR/cancel` appears,
on SIGTERM/SIGINT, or when the process it is attached to goes away.

Exit status: 0 done, 1 operation error, 3 missing optional dependency, 4 unexpected error,
130 cancelled. These are the CLI's exit codes.
"""

from __future__ import annotations

import os
import random
import signal
import sys
import threading
import time
import traceback
from pathlib import Path

from llmscan import jobs, ops

EXIT = {"done": 0, "operation": 1, "unavailable": 3, "internal": 4, "cancelled": 130}
PROGRESS_INTERVAL = 0.1  # seconds between progress events written to events.jsonl


def peak_rss() -> int | None:
    """Peak resident memory of this process in bytes, or None where the platform does not say."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                    (n, ctypes.c_size_t) for n in (
                        "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                        "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

            counters = Counters()
            counters.cb = ctypes.sizeof(Counters)
            process = ctypes.windll.kernel32.GetCurrentProcess()
            process_info = ctypes.windll.psapi.GetProcessMemoryInfo
            process_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
            if process_info(process, ctypes.byref(counters), counters.cb):
                return int(counters.PeakWorkingSetSize)
            return None
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak if sys.platform == "darwin" else peak * 1024)
    except Exception:
        return None


def seed_everything(seed: int, requires: tuple[str, ...]) -> None:
    random.seed(seed)
    import numpy

    numpy.random.seed(seed % 4294967296)
    if "torch" in requires:
        try:
            from llmscan import runtime as _runtime
            torch = _runtime._torch()

            torch.manual_seed(seed)
        except ImportError:
            pass


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m llmscan.jobs.worker JOBDIR", file=sys.stderr)
        return 2
    directory = Path(argv[0]).resolve()
    handle = jobs.JobHandle(directory)
    config = handle.config()
    previous = jobs.read_json(directory / "state.json") or {}
    if previous.get("state") == "running" and previous.get("pid") != os.getpid() and jobs.pid_alive(previous.get("pid")):
        print(f"job {handle.id} is already running as pid {previous['pid']}", file=sys.stderr)
        return 2
    attempt = int(previous.get("attempt") or 1)
    started_wall, started = jobs.now(), time.monotonic()
    job = ops.Job(workdir=handle.workdir)
    handle.workdir.mkdir(exist_ok=True)
    lock = threading.Lock()
    live = {"fraction": 0.0, "message": ""}
    state = {"state": "running", "pid": os.getpid(), "attempt": attempt, "started": started_wall}
    last_event = [0.0]

    def write_state(**extra) -> None:
        with lock:
            state.update(extra)
            jobs.write_json(directory / "state.json", {
                **state, **live, "heartbeat": time.time(), "seconds": round(time.monotonic() - started, 3),
                "peak_rss_bytes": peak_rss()})

    def progress(fraction: float, message: str) -> None:
        live.update(fraction=fraction, message=message)
        t = time.monotonic()
        if t - last_event[0] >= PROGRESS_INTERVAL or fraction >= 1.0:
            last_event[0] = t
            jobs._append_event(directory, {"type": "progress", "fraction": round(fraction, 6), "message": message})

    job.progress = progress
    done = threading.Event()
    attached = int(os.environ.get("LLMSCAN_JOB_ATTACHED") or 0)

    def watch() -> None:
        beat = 0.0
        while not done.wait(0.1):
            if (directory / "cancel").exists() or (attached and not jobs.pid_alive(attached)):
                job.cancel()
            if time.monotonic() - beat >= 1.0:
                beat = time.monotonic()
                try:
                    write_state()
                except OSError:
                    pass

    for name in ("SIGTERM", "SIGINT", "SIGHUP", "SIGBREAK"):
        if hasattr(signal, name):
            try:
                signal.signal(getattr(signal, name), lambda *_: job.cancel())
            except (ValueError, OSError):
                pass
    write_state()
    jobs._append_event(directory, {"type": "state", "state": "running", "attempt": attempt, "pid": os.getpid()})
    threading.Thread(target=watch, daemon=True).start()

    outcome, error, result = "done", None, None
    try:
        op = ops.get(config["operation"])
        missing = op.missing()
        if missing:
            raise ImportError(f"{op.name} needs {', '.join(missing)}; install the extra that provides it "
                              "(pip install 'llmscan[runtime]')")
        seed_everything(int(config.get("seed", 0)), op.requires)
        job.check()
        result = ops.run(op.name, config.get("params") or {}, job)
        jobs.write_json(directory / "result.json", result)
    except ops.Cancelled:
        outcome = "cancelled"
    except KeyboardInterrupt:
        outcome = "cancelled"
    except ops.OperationError as e:
        outcome, error = "operation", {"kind": "operation", "message": str(e)}
    except ImportError as e:
        outcome, error = "unavailable", {"kind": "unavailable", "message": str(e)}
    except MemoryError:
        outcome, error = "internal", {"kind": "memory", "message": "the operation ran out of memory"}
    except Exception as e:
        outcome, error = "internal", {"kind": "internal", "message": f"{type(e).__name__}: {e}",
                                      "traceback": traceback.format_exc()}
    done.set()
    final = {"done": "done", "cancelled": "cancelled"}.get(outcome, "failed")
    extra: dict = {"state": final, "finished": jobs.now()}
    if error:
        extra["error"] = error
    if final == "done":
        live.update(fraction=1.0)
        extra["outputs"] = outputs(config)
    write_state(**extra)
    event = {"type": "state", "state": final}
    if error:
        event["error"] = {k: v for k, v in error.items() if k != "traceback"}
    jobs._append_event(directory, event)
    return EXIT[outcome]


def outputs(config: dict) -> dict:
    """SHA-256 of every file under a `path` parameter that did not exist when the job was created."""
    op = ops.get(config["operation"])
    if not op.writes:
        return {}
    values = op.validate(config.get("params") or {})
    out = {}
    for p in op.params:
        if p.type == "path" and values.get(p.name) and p.name not in (config.get("inputs") or {}):
            target = Path(values[p.name])
            if target.exists():
                out[p.name] = jobs.fingerprint(target, sha256=True)
    return out


if __name__ == "__main__":
    sys.exit(main())
