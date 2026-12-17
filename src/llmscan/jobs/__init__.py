"""Run operations as jobs: a worker process, a persistent job directory, progress, cancellation.

    from llmscan import jobs
    handle = jobs.submit("inspect.stats", {"model": "path/to/model"})
    for event in handle.events(follow=True):      # progress, state changes, the result
        ...
    result = handle.result()                       # or: jobs.run(name, params, on_progress=...)

Every job owns one directory under `jobs.default_root()` (`$LLMSCAN_JOBS_DIR`, else
`~/.llmscan/jobs`):

    config.json    what to run: operation, parameters, seed, working directory, versions and
                   fingerprints of the input files. `llmscan replay` re-runs it.
    state.json     queued | running | done | failed | cancelled, attempt, progress, heartbeat,
                   wall time and peak resident memory of the worker.
    events.jsonl   append-only log of state changes, progress and the result.
    result.json    the operation's result, written once.
    work/          `job.workdir` of the operation; it survives a crash so a resumable operation
                   continues where it stopped.
    worker.log     the worker's stdout and stderr.
    cancel         its presence asks the worker to stop.

The worker is a separate Python process (`python -m llmscan.jobs.worker DIR`), so a crash or an
out-of-memory kill of an operation never takes the caller down, and a job that will not stop can
be killed without leaving the caller in an unknown state. A job whose worker died without
finishing reads as `crashed`; `resume` starts a new attempt in the same directory.

Peak memory of this module: the caller and the worker each hold one JSON document (config,
state, one event) at a time. The operation's own memory is measured and stored as
`peak_rss_bytes` in `state.json`.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import secrets
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterator

from llmscan import __version__, ops

SCHEMA = 1
ROOT_ENV = "LLMSCAN_JOBS_DIR"
FINAL_STATES = ("done", "failed", "cancelled")
SPAWN_SECONDS = 120.0  # a worker that has not taken its job over by then is taken for dead
TIMESTAMPED = ("llmscan-patch.json",)  # outputs that embed a creation time; never byte-identical


class JobError(ops.OperationError):
    """A job could not be created, found, resumed or completed."""


def default_root() -> Path:
    return Path(os.environ.get(ROOT_ENV) or Path.home() / ".llmscan" / "jobs")


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read_json(path: Path, default: Any = None) -> Any:
    """Read a JSON file another process may be replacing right now."""
    for _ in range(20):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return default
        except (PermissionError, ValueError):  # Windows mid-replace, or a torn read
            time.sleep(0.02)
    return default


def write_json(path: Path, value: Any) -> None:
    """Replace `path` in one step, so a reader never sees half a document."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # Windows: a reader has the destination open
            if attempt == 19:
                raise
            time.sleep(0.02)


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    if os.name == "nt":
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))  # QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:  # a finished child that nobody waited for still answers signal 0
        with open(f"/proc/{pid}/stat", encoding="ascii", errors="replace") as f:
            if f.read().rsplit(")", 1)[-1].split()[0] == "Z":
                return False
        return True
    except (OSError, IndexError):
        pass
    try:  # no /proc (macOS, BSD): ask ps for the process state
        out = subprocess.run(["ps", "-o", "stat=", "-p", str(int(pid))], capture_output=True, text=True, timeout=5)
        return out.returncode == 0 and not out.stdout.strip().startswith("Z")
    except (OSError, subprocess.SubprocessError):
        return True


def fingerprint(path: Path, sha256: bool = False) -> dict:
    """Size, file count and newest modification time of a file or directory, optionally SHA-256 per file."""
    files = sorted(f for f in path.rglob("*") if f.is_file()) if path.is_dir() else [path]
    out: dict[str, Any] = {
        "path": str(path.resolve()), "files": len(files),
        "bytes": sum(f.stat().st_size for f in files),
        "mtime_ns": max((f.stat().st_mtime_ns for f in files), default=0),
    }
    if sha256:
        out["sha256"] = {f.relative_to(path).as_posix() if path.is_dir() else ".": _sha256(f) for f in files}
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def environment() -> dict:
    import numpy

    env = {"llmscan": __version__, "python": platform.python_version(), "numpy": numpy.__version__,
           "platform": platform.platform(), "machine": platform.machine(), "cpus": os.cpu_count()}
    for package in ("torch", "transformers"):  # recorded only if already imported; never imported here
        if package in sys.modules:
            env[package] = getattr(sys.modules[package], "__version__", None)
    return env


def make_config(operation: str, params: dict | None = None, *, seed: int = 0, hash_inputs: bool = False,
                cwd: str | Path | None = None, replay_of: str | None = None) -> dict:
    """Validate `params` against the registry and describe the run completely enough to repeat it."""
    op = ops.get(operation)
    params = dict(params or {})
    cwd = Path(cwd or Path.cwd()).resolve()
    values = op.validate(params)  # raises OperationError before anything is written
    inputs = {}
    for p in op.params:
        if p.type == "path" and values.get(p.name):
            target = (cwd / values[p.name]) if not os.path.isabs(values[p.name]) else Path(values[p.name])
            if target.exists():
                inputs[p.name] = fingerprint(target, hash_inputs)
    config = {
        "schema": SCHEMA, "operation": op.name, "params": values, "seed": int(seed), "cwd": str(cwd),
        "created": now(), "environment": environment(), "inputs": inputs,
        "writes": op.writes, "experimental": op.experimental, "origin": op.origin,
    }
    if replay_of:
        config["replay_of"] = replay_of
    return config


class JobHandle:
    """One job directory. Cheap to create; every method reads the files again."""

    def __init__(self, directory: str | Path):
        self.dir = Path(directory)
        self.id = self.dir.name
        self._process: subprocess.Popen | None = None

    def __repr__(self) -> str:
        return f"JobHandle({str(self.dir)!r})"

    @property
    def workdir(self) -> Path:
        return self.dir / "work"

    def config(self) -> dict:
        config = read_json(self.dir / "config.json")
        if not isinstance(config, dict):
            raise JobError(f"{self.dir}: not a job directory (no config.json)")
        return config

    def status(self) -> dict:
        """`state.json` plus `id`, `dir`, `operation`; a dead worker reads as `crashed`."""
        state = read_json(self.dir / "state.json") or {"state": "queued", "attempt": 0}
        if self._process is not None:
            self._process.poll()  # reap our own child so it does not linger as a zombie
        if state.get("state") == "running" and not pid_alive(state.get("pid")):
            state = read_json(self.dir / "state.json") or state  # it may have finished just now
            if state.get("state") == "running":
                state["state"] = "crashed"
                state["error"] = {"kind": "crash", "message": "the worker process ended without finishing the job"}
        elif state.get("state") == "queued" and state.get("spawned"):
            exited = self._process is not None and self._process.returncode is not None
            if exited or time.time() - state["spawned"] > SPAWN_SECONDS:
                again = read_json(self.dir / "state.json") or state
                if again.get("state") == "queued":
                    state["state"] = "crashed"
                    state["error"] = {"kind": "crash", "message": "the worker process never started the job"}
                else:
                    return self.status()
        config = read_json(self.dir / "config.json") or {}
        return {"id": self.id, "dir": str(self.dir), "operation": config.get("operation"),
                "created": config.get("created"), **state}

    def _reader(self) -> Callable[[], list[dict]]:
        """A function that returns the events appended since it was last called."""
        path = self.dir / "events.jsonl"
        offset, pending = 0, b""

        def read() -> list[dict]:
            nonlocal offset, pending
            try:
                with path.open("rb") as f:
                    f.seek(offset)
                    data = f.read()
            except FileNotFoundError:
                return []
            offset += len(data)
            *lines, pending = (pending + data).split(b"\n")
            out = []
            for line in lines:
                if line.strip():
                    with contextlib.suppress(ValueError):
                        out.append(json.loads(line))
            return out
        return read

    def _settled(self) -> bool:
        return self.status()["state"] in FINAL_STATES + ("crashed",)

    def events(self, follow: bool = False, poll: float = 0.05) -> Iterator[dict]:
        """Events recorded so far; with `follow`, keep yielding until the job is final or crashed."""
        read = self._reader()
        while True:
            settled = not follow or self._settled()  # checked before reading, so nothing is missed
            yield from read()
            if settled:
                return
            time.sleep(poll)

    def wait(self, timeout: float | None = None, on_event: Callable[[dict], None] | None = None) -> dict:
        """Block until the job is final (or crashed) and return its status; `TimeoutError` otherwise."""
        deadline = None if timeout is None else time.monotonic() + timeout
        read = self._reader()
        while True:
            settled = self._settled()
            for event in read():
                if on_event:
                    on_event(event)
            if settled:
                return self.status()
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(f"job {self.id} is still {self.status()['state']} after {timeout} s")
            time.sleep(0.05)

    def result(self) -> Any:
        """The operation's result. Raises `OperationError`, `Cancelled` or `JobError` if there is none."""
        status = self.status()
        if status["state"] == "done":
            return read_json(self.dir / "result.json")
        error = status.get("error") or {}
        if status["state"] == "cancelled":
            raise ops.Cancelled()
        if status["state"] == "failed" and error.get("kind") == "operation":
            raise ops.OperationError(error.get("message", "operation failed"))
        if status["state"] in ("failed", "crashed"):
            raise JobError(f"job {self.id} {status['state']}: {error.get('message', '')}".rstrip(": "))
        raise JobError(f"job {self.id} is {status['state']}; it has no result yet")

    def cancel(self, grace: float | None = None) -> dict:
        """Ask the worker to stop at its next progress report.

        With `grace`, wait that many seconds and then kill a worker that is still running (an
        operation that never reports cannot stop cooperatively). Outputs are written atomically,
        so a killed job leaves no partial output file, only its `work/` directory.
        """
        (self.dir / "cancel").write_text(now(), encoding="utf-8")
        if grace is None:
            return self.status()
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            status = self.status()
            if status["state"] in FINAL_STATES or status["state"] == "crashed":
                return status
            time.sleep(0.05)
        status = self.status()
        pid = status.get("pid")
        if status["state"] in ("running", "queued") and pid_alive(pid):
            _kill(pid, self._process)
            state = read_json(self.dir / "state.json") or {}
            state.update(state="cancelled", finished=now(),
                         error={"kind": "killed", "message": f"did not stop within {grace} s and was killed"})
            write_json(self.dir / "state.json", state)
            _append_event(self.dir, {"type": "state", "state": "cancelled", "killed": True})
        return self.status()

    def resume(self, attached: bool = False) -> "JobHandle":
        """Start a new attempt of a crashed, cancelled or failed job in the same directory."""
        status = self.status()
        if status["state"] in ("running", "queued"):
            raise JobError(f"job {self.id} is {status['state']}; nothing to resume")
        if status["state"] == "done":
            raise JobError(f"job {self.id} already finished; use replay to run it again")
        with contextlib.suppress(FileNotFoundError):
            (self.dir / "cancel").unlink()
        _append_event(self.dir, {"type": "resume", "previous": status["state"], "attempt": status.get("attempt", 0) + 1})
        _spawn(self, attached, attempt=int(status.get("attempt", 0)) + 1)
        return self

    def remove(self) -> None:
        if self.status()["state"] in ("running", "queued"):
            raise JobError(f"job {self.id} is still running; cancel it first")
        remove_tree(self.dir)


def remove_tree(directory: str | Path, patience: float = 10.0) -> None:
    """Delete a job directory. On Windows a worker that just exited can still hold `worker.log` for a moment."""
    deadline = time.time() + patience
    while True:
        try:
            shutil.rmtree(directory)
            return
        except FileNotFoundError:
            return
        except PermissionError:
            if os.name != "nt" or time.time() >= deadline:
                raise
            time.sleep(0.05)


def _kill(pid: int, process: subprocess.Popen | None) -> None:
    if process is not None and process.pid == pid:
        process.kill()
        with contextlib.suppress(Exception):
            process.wait(5)
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True, check=False)
    else:
        import signal

        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
        for _ in range(100):
            if not pid_alive(pid):
                break
            time.sleep(0.02)


def _append_event(directory: Path, event: dict) -> None:
    line = json.dumps({"t": round(time.time(), 3), **event}, default=str) + "\n"
    with (directory / "events.jsonl").open("a", encoding="utf-8") as f:
        f.write(line)


def frozen_executable() -> str:
    """The file a frozen application is started from, for a worker that may outlive this process.

    Inside an AppImage `sys.executable` is on a mount that goes away when the process that mounted
    it exits, which would take a detached worker with it. The AppImage file itself stays.
    """
    image, mount = os.environ.get("APPIMAGE"), os.environ.get("APPDIR")
    if image and mount and os.path.isfile(image) and Path(mount) in Path(sys.executable).parents:
        return image
    return sys.executable


def worker_command(directory: Path) -> list[str]:
    """How to start a worker. A frozen application re-enters its own executable."""
    if getattr(sys, "frozen", False):
        return [frozen_executable(), "jobs", "worker", str(directory)]
    return [sys.executable, "-m", "llmscan.jobs.worker", str(directory)]


def _spawn(handle: JobHandle, attached: bool, attempt: int) -> None:
    config = handle.config()
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = str(config.get("seed", 0) % 4294967296)  # set/dict order is part of the run
    env["LLMSCAN_JOB_ATTACHED"] = str(os.getpid()) if attached else ""
    src = str(Path(__file__).resolve().parents[2])  # the worker must import this same llmscan
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [src, env.get("PYTHONPATH", "")]))
    cwd = config.get("cwd")
    options: dict[str, Any] = {}
    if os.name == "nt":
        options["creationflags"] = 0x00000200 | 0x08000000  # CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
    else:
        options["start_new_session"] = True  # Ctrl-C in the caller's terminal reaches only the caller
    write_json(handle.dir / "state.json", {"state": "queued", "attempt": attempt, "spawned": time.time()})
    with (handle.dir / "worker.log").open("ab") as log:
        process = subprocess.Popen(worker_command(handle.dir), stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                   cwd=cwd if cwd and os.path.isdir(cwd) else None, env=env, **options)
    handle._process = process


def new_job_dir(root: str | Path | None, operation: str, job_id: str | None = None) -> Path:
    root = Path(root) if root else default_root()
    root.mkdir(parents=True, exist_ok=True)
    for _ in range(100):
        name = job_id or f"{time.strftime('%Y%m%d-%H%M%S')}-{operation.replace('.', '-')}-{secrets.token_hex(3)}"
        try:
            (root / name).mkdir()
            return root / name
        except FileExistsError:
            if job_id:
                raise JobError(f"job {job_id} already exists in {root}") from None
    raise JobError(f"could not create a job directory in {root}")


def submit(operation: str, params: dict | None = None, *, root: str | Path | None = None, seed: int = 0,
           job_id: str | None = None, attached: bool = False, hash_inputs: bool = False,
           cwd: str | Path | None = None, replay_of: str | None = None, start: bool = True) -> JobHandle:
    """Create a job directory and start its worker. Returns at once.

    `attached=True` ties the job to this process: if the caller dies, the worker cancels itself.
    `start=False` only writes the directory; `handle.resume()` or `llmscan jobs resume` starts it.
    """
    config = make_config(operation, params, seed=seed, hash_inputs=hash_inputs, cwd=cwd, replay_of=replay_of)
    try:
        config["estimate"] = ops.estimate(operation, params)
    except Exception as e:  # an estimate is advice; it never blocks a job
        config["estimate"] = {"error": f"{type(e).__name__}: {e}"}
    directory = new_job_dir(root, config["operation"], job_id)
    handle = JobHandle(directory)
    handle.workdir.mkdir()
    config["id"] = handle.id
    write_json(directory / "config.json", config)
    write_json(directory / "state.json", {"state": "queued", "attempt": 0})
    _append_event(directory, {"type": "state", "state": "queued"})
    if start:
        _spawn(handle, attached, attempt=1)
    return handle


def get(job: str | Path, root: str | Path | None = None) -> JobHandle:
    """Find a job by directory, id, or unique id prefix/suffix."""
    path = Path(job)
    if path.is_dir() and (path / "config.json").is_file():
        return JobHandle(path)
    root = Path(root) if root else default_root()
    if (root / str(job) / "config.json").is_file():
        return JobHandle(root / str(job))
    matches = [d for d in (root.iterdir() if root.is_dir() else [])
               if (d / "config.json").is_file() and (d.name.startswith(str(job)) or d.name.endswith(str(job)))]
    if len(matches) == 1:
        return JobHandle(matches[0])
    raise JobError(f"{'ambiguous' if matches else 'no such'} job {job!r} in {root}")


def list_jobs(root: str | Path | None = None) -> list[dict]:
    """Status of every job under `root`, oldest first."""
    root = Path(root) if root else default_root()
    if not root.is_dir():
        return []
    return [JobHandle(d).status() for d in sorted(root.iterdir()) if (d / "config.json").is_file()]


def run(operation: str, params: dict | None = None, *, on_progress: Callable[[float, str], None] | None = None,
        on_event: Callable[[dict], None] | None = None, root: str | Path | None = None, seed: int = 0,
        grace: float = 10.0, handle_out: list | None = None) -> Any:
    """Run one job to completion in a worker process and return the operation's result.

    Raises what `ops.run` would: `OperationError` for a user-facing failure, `Cancelled` if the job
    was cancelled; `JobError` if the worker crashed. `KeyboardInterrupt` cancels the job (killing
    the worker after `grace` seconds) and is re-raised as `Cancelled`.
    """
    handle = submit(operation, params, root=root, seed=seed, attached=True)
    if handle_out is not None:
        handle_out.append(handle)

    def forward(event: dict) -> None:
        if on_event:
            on_event(event)
        if on_progress and event.get("type") == "progress":
            on_progress(event.get("fraction", 0.0), event.get("message", ""))

    try:
        handle.wait(on_event=forward)
    except KeyboardInterrupt:
        handle.cancel(grace=grace)
        raise ops.Cancelled() from None
    return handle.result()


def run_many(specs: list[dict], *, parallel: int = 1, root: str | Path | None = None, seed: int = 0,
             on_event: Callable[[JobHandle, dict], None] | None = None) -> list[JobHandle]:
    """Run `[{"operation": ..., "params": {...}}, ...]` with at most `parallel` workers at once.

    Every spec is validated before the first job starts. Returns the handles in input order once
    all jobs are final; inspect `handle.status()` for each outcome.
    """
    if parallel < 1:
        raise JobError("parallel must be at least 1")
    for spec in specs:
        if not isinstance(spec, dict) or "operation" not in spec:
            raise JobError("each batch entry must be an object with an 'operation'")
        ops.get(spec["operation"]).validate(spec.get("params") or {})
    handles = [submit(s["operation"], s.get("params"), root=root, seed=s.get("seed", seed), attached=True, start=False)
               for s in specs]

    def one(handle: JobHandle) -> None:
        _spawn(handle, True, attempt=1)
        handle.wait(on_event=(lambda e: on_event(handle, e)) if on_event else None)

    try:
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            list(pool.map(one, handles))
    except KeyboardInterrupt:
        for handle in handles:
            if handle.status()["state"] in ("running", "queued"):
                handle.cancel()
        for handle in handles:
            if handle.status()["state"] in ("running",):
                handle.cancel(grace=10.0)
        raise ops.Cancelled() from None
    return handles


def load_config(source: str | Path, root: str | Path | None = None) -> tuple[dict, JobHandle | None]:
    """A job id, a job directory or a config file -> (config, the original job if there is one)."""
    path = Path(source)
    if path.is_file():
        config = read_json(path)
        original = JobHandle(path.parent) if path.name == "config.json" and (path.parent / "state.json").exists() else None
    else:
        original = get(source, root)
        config = original.config()
    if not isinstance(config, dict) or "operation" not in config:
        raise JobError(f"{source}: not a job config (no 'operation')")
    return config, original


def replay(source: str | Path, overrides: dict | None = None, *, root: str | Path | None = None,
           attached: bool = False) -> JobHandle:
    """Start a new job from a recorded config, with optional parameter overrides.

    The new job keeps the seed and working directory of the original and records `replay_of`.
    Use `compare_replay` once it is done.
    """
    config, original = load_config(source, root)
    params = {**(config.get("params") or {}), **(overrides or {})}
    cwd = config.get("cwd") if config.get("cwd") and os.path.isdir(config["cwd"]) else None
    return submit(config["operation"], params, root=root, seed=config.get("seed", 0), attached=attached, cwd=cwd,
                  replay_of=str(original.dir if original else Path(source).resolve()))


def _differences(a: Any, b: Any, path: str = "", out: list | None = None, limit: int = 50) -> list[str]:
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b), key=str):
            if key not in a or key not in b:
                out.append(f"{path}/{key}")
            else:
                _differences(a[key], b[key], f"{path}/{key}", out, limit)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            _differences(x, y, f"{path}/{i}", out, limit)
    elif a != b and not (a != a and b != b):
        out.append(path or "/")
    return out[:limit]


def compare_replay(new: JobHandle, source: str | Path | None = None, overrides: dict | None = None) -> dict:
    """How a finished replay differs from the job (or config) it repeats.

    `identical` is true when the results are equal after ignoring the overridden parameter values,
    and every output file has the same SHA-256 as the original's (files named like
    `llmscan-patch.json` embed a creation time and are listed under `ignored_outputs`).
    `inputs_changed` lists inputs whose size or modification time differ from the recording, and
    `environment_changed` the recorded versions that differ, either of which explains a mismatch.
    """
    config = new.config()
    source = source or config.get("replay_of")
    old_config, original = load_config(source) if source else ({}, None)
    report: dict[str, Any] = {"job": new.id, "replay_of": str(source), "state": new.status()["state"]}
    report["inputs_changed"] = sorted(
        name for name, fp in (old_config.get("inputs") or {}).items()
        if name in config.get("inputs", {}) and any(
            fp.get(k) != config["inputs"][name].get(k) for k in ("path", "bytes", "mtime_ns")))
    old_env, new_env = old_config.get("environment") or {}, config.get("environment") or {}
    report["environment_changed"] = {k: [old_env.get(k), new_env.get(k)] for k in sorted(set(old_env) | set(new_env))
                                     if old_env.get(k) != new_env.get(k)}
    if original is None or original.status()["state"] != "done" or report["state"] != "done":
        report["identical"] = None
        report["reason"] = "no finished original result to compare with" if report["state"] == "done" \
            else f"the replay is {report['state']}"
        return report
    replaced = {str(old_config["params"].get(k)): str(v) for k, v in (overrides or {}).items()
                if old_config.get("params", {}).get(k) is not None}

    def normalise(value: Any) -> Any:  # an overridden output path appears in results; map it back
        if isinstance(value, str):
            for old, new_value in replaced.items():
                value = value.replace(new_value, old)
            return value
        if isinstance(value, dict):
            return {k: normalise(v) for k, v in value.items()}
        if isinstance(value, list):
            return [normalise(v) for v in value]
        return value

    report["result_differences"] = _differences(original.result(), normalise(new.result()))
    old_out = (read_json(original.dir / "state.json") or {}).get("outputs") or {}
    new_out = (read_json(new.dir / "state.json") or {}).get("outputs") or {}
    differing, ignored = [], []
    for name in sorted(set(old_out) | set(new_out)):
        a, b = (old_out.get(name) or {}).get("sha256") or {}, (new_out.get(name) or {}).get("sha256") or {}
        for file in sorted(set(a) | set(b)):
            if file.endswith(TIMESTAMPED):
                ignored.append(f"{name}:{file}")
            elif a.get(file) != b.get(file):
                differing.append(f"{name}:{file}")
    report["output_differences"] = differing
    report["ignored_outputs"] = ignored
    report["outputs_compared"] = sum(len((v or {}).get("sha256") or {}) for v in new_out.values())
    report["identical"] = not report["result_differences"] and not differing
    return report


def clean(root: str | Path | None = None, older_than_days: float = 0.0, states: tuple[str, ...] = FINAL_STATES) -> list[str]:
    """Delete job directories in a final state that finished at least `older_than_days` ago."""
    removed = []
    cutoff = time.time() - older_than_days * 86400
    for status in list_jobs(root):
        directory = Path(status["dir"])
        if status["state"] in states + ("crashed",) and directory.stat().st_mtime <= cutoff:
            remove_tree(directory)
            removed.append(status["id"])
    return removed
