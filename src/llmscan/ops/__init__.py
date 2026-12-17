"""The operation registry: the one interface the API, the CLI and the desktop app share.

An operation is a named function with declared parameters. It receives a `Job` (progress,
cancellation, a private work directory) and a dict of validated parameters, and returns a
JSON-serializable result. Front ends never call backend modules directly; they list operations,
render their parameters and run them, so all three produce the same result for the same input.

    from llmscan import ops
    result = ops.run("inspect.summary", {"model": "path/to/model"})

Modules register operations at import time with `@ops.operation(...)`; `ops.load_all()` imports
every module named in `MODULES`. A module whose optional dependency is missing is skipped and
listed by `ops.unavailable()` with the reason.

Third-party packages add operations without touching llmscan: they declare an entry point in the
`llmscan.operations` group that names a module (or a callable) which registers operations when
loaded. `LLMSCAN_PLUGINS=module[,module...]` loads modules the same way without packaging. A
plugin that fails to load never breaks the registry; it is listed by `ops.unavailable()`.

An operation may declare `estimate=fn(params) -> dict` (any of `peak_memory_bytes`,
`output_bytes`, `seconds`, `notes`), `formats=(...)` (checkpoint formats it accepts) and
`resumable=True` (it continues from `job.workdir` after an interruption). `ops.estimate(name,
params)` combines the declared estimate with input sizes and the free memory and disk of this
machine. `llmscan.jobs` runs operations in a worker process with a persistent job directory.
"""

from __future__ import annotations

import contextlib
import importlib
import os
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

# Modules that register operations. Each team appends its module here; nothing else is shared.
MODULES = [
    "llmscan.ops.inspect",
    "llmscan.patch.operations",
    "llmscan.lab",
    "llmscan.modify",
    "llmscan.io.ops",
    "llmscan.watermark.theory",
    "llmscan.watermark.blind_func.ops",
    "llmscan.watermark.blind_stat.ops",
    "llmscan.watermark.blind_removal",
    "llmscan.watermark.forensics",
    "llmscan.watermark.collusion",
    "llmscan.eval",
    "llmscan.merge",
    "llmscan.integrity",
    "llmscan.watermark.schemes",
]

PARAM_TYPES = {"str", "int", "float", "bool", "path", "choice", "json"}
PLUGIN_GROUP = "llmscan.operations"  # entry-point group third-party packages register under
PLUGIN_ENV = "LLMSCAN_PLUGINS"  # comma-separated modules to load as plugins
FORMATS = ("safetensors", "safetensors-sharded", "hf-dir", "gguf", "gguf-quantized")


class OperationError(ValueError):
    """A user-facing failure: bad parameters, an unsupported format, a refused overwrite."""


class Cancelled(Exception):
    """Raised inside an operation by `Job.check()` after the caller asked it to stop."""


@dataclass(frozen=True)
class Param:
    """One declared parameter of an operation: its name, type, help, default and limits."""

    name: str
    type: str  # one of PARAM_TYPES
    help: str = ""
    default: Any = None
    required: bool = False
    choices: tuple[str, ...] = ()
    advanced: bool = False  # front ends hide these until asked
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if self.type not in PARAM_TYPES:
            raise ValueError(f"parameter {self.name}: unknown type {self.type}")

    def coerce(self, value: Any) -> Any:
        try:
            if self.type == "int":
                if isinstance(value, bool) or (isinstance(value, float) and value != int(value)):
                    raise ValueError
                value = int(value)
            elif self.type == "float":
                if isinstance(value, bool):
                    raise ValueError
                value = float(value)
            elif self.type == "bool":
                if isinstance(value, str):
                    if value.lower() not in ("true", "false", "1", "0", "yes", "no"):
                        raise ValueError
                    value = value.lower() in ("true", "1", "yes")
                elif not isinstance(value, bool):
                    raise ValueError
            elif self.type in ("str", "path", "choice"):
                if not isinstance(value, (str, Path)):
                    raise ValueError
                value = str(value)
        except (TypeError, ValueError):
            raise OperationError(f"{self.name}: expected {self.type}, got {value!r}") from None
        if self.type == "choice" and value not in self.choices:
            raise OperationError(f"{self.name}: must be one of {', '.join(self.choices)}")
        if self.type in ("int", "float"):
            if value != value or (self.minimum is not None and value < self.minimum) \
                    or (self.maximum is not None and value > self.maximum):
                raise OperationError(f"{self.name}: {value} is outside the allowed range")
        return value


@dataclass
class Job:
    """What an operation may use to report progress and learn that it should stop."""

    progress: Callable[[float, str], None] | None = None  # fraction in [0, 1], short message
    workdir: Path | None = None  # private scratch space that survives a crash, for resumable work
    _stop: threading.Event = field(default_factory=threading.Event)

    def report(self, fraction: float, message: str = "") -> None:
        self.check()
        if self.progress is not None:
            self.progress(min(1.0, max(0.0, fraction)), message)

    def cancel(self) -> None:
        self._stop.set()

    @property
    def cancelled(self) -> bool:
        return self._stop.is_set()

    def check(self) -> None:
        if self._stop.is_set():
            raise Cancelled()


@dataclass(frozen=True)
class Operation:
    """A registered operation: metadata front ends render, and the function that runs it."""

    name: str  # "<group>.<verb>", e.g. "inspect.summary"
    summary: str
    params: tuple[Param, ...]
    fn: Callable[[Job, dict], Any]
    writes: bool = False  # creates or changes files; front ends offer a dry run first
    experimental: bool = False  # reliability not yet established; front ends label it
    requires: tuple[str, ...] = ()  # optional packages, e.g. ("torch",)
    estimate: Callable[[dict], dict] | None = None  # validated params -> resource estimate
    formats: tuple[str, ...] = ()  # checkpoint formats accepted (see FORMATS); empty = not declared
    resumable: bool = False  # continues from job.workdir when a job is resumed

    @property
    def group(self) -> str:
        return self.name.split(".", 1)[0]

    @property
    def verb(self) -> str:
        return self.name.split(".", 1)[1]

    @property
    def description(self) -> str:
        """The implementing function's docstring: the long help front ends show."""
        import inspect

        return inspect.getdoc(self.fn) or ""

    @property
    def origin(self) -> str:
        """`builtin`, or the plugin (entry point or module) that registered the operation."""
        return _ORIGIN.get(self.name, "builtin")

    def missing(self) -> list[str]:
        """Packages in `requires` that cannot be imported here."""
        import importlib.util

        out = []
        for package in self.requires:
            try:
                found = importlib.util.find_spec(package) is not None
            except (ImportError, ValueError):
                found = False
            if not found:
                out.append(package)
        return out

    def validate(self, values: dict) -> dict:
        known = {p.name: p for p in self.params}
        unknown = sorted(set(values) - set(known))
        if unknown:
            raise OperationError(f"{self.name}: unknown parameter {', '.join(unknown)}")
        out = {}
        for p in self.params:
            if p.name in values and values[p.name] is not None:
                out[p.name] = p.coerce(values[p.name])
            elif p.required:
                raise OperationError(f"{self.name}: {p.name} is required")
            else:
                out[p.name] = p.default
        _refuse_outputs_on_inputs(self, out)
        return out

    def describe(self) -> dict:
        return {
            "name": self.name, "group": self.group, "summary": self.summary, "writes": self.writes,
            "experimental": self.experimental, "requires": list(self.requires),
            "params": [{k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(p).items()} for p in self.params],
            "description": self.description, "formats": list(self.formats), "resumable": self.resumable,
            "has_estimate": self.estimate is not None, "origin": self.origin, "missing": self.missing(),
        }


OUTPUT_PARAMS = ("out", "csv", "report", "secret", "workdir", "undo")  # parameters an operation writes to
_INPUT_LISTS = ("models", "vectors")  # parameters that list input paths (JSON list or comma-separated)


def _strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, (list, tuple)):
        return [s for v in value for s in _strings(v)]
    return []


def refuse_output_on_inputs(label: str, target, inputs, nested=()) -> None:
    """Refuse an output path that is an input, or lies inside an input directory.

    `inputs` are paths the operation reads. `nested` are strings found inside JSON parameters, which may
    or may not be paths: they only count when the output names exactly that existing file or directory,
    or an existing file below it. Links are resolved, so an alias of an input is refused too.
    """
    from pathlib import Path

    try:
        out = Path(str(target))
        resolved = out.resolve()
        exists = out.exists()
    except (OSError, ValueError):
        return
    for raw, sure in [(i, True) for i in inputs] + [(i, False) for i in nested]:
        try:
            p = Path(str(raw))
            if not str(raw) or not p.exists():
                continue
            r = p.resolve()
            same = resolved == r or (exists and os.path.samefile(out, p))
            inside = r.is_dir() and r in resolved.parents and (sure or exists)
        except (OSError, ValueError):
            continue
        if same or inside:
            state = "already exists and is" if exists else "is"
            raise OperationError(f"{label}: {out} {state}, or is inside, the input {raw}; choose a new path")


def _refuse_outputs_on_inputs(op: Operation, values: dict) -> None:
    # "secret" is written by the operation that makes it and read by the one that checks it
    outputs = [n for n in OUTPUT_PARAMS if n != "secret" or op.writes]
    inputs, nested = [], []
    for p in op.params:
        v = values.get(p.name)
        if v is None or p.name in outputs:
            continue
        if p.type == "path":
            inputs.append(v)
        elif p.name in _INPUT_LISTS:
            inputs += [x for s in _strings(v) for x in (s.split(",") if p.type == "str" else [s])]
        elif p.type == "json":
            nested += _strings(v)
    for name in outputs:
        if values.get(name) is not None and any(p.name == name and p.type == "path" for p in op.params):
            refuse_output_on_inputs(f"{op.name}: {name}", values[name], inputs, nested)


_REGISTRY: dict[str, Operation] = {}
_UNAVAILABLE: dict[str, str] = {}
_ORIGIN: dict[str, str] = {}  # operation name -> plugin that registered it (builtins are absent)
_loaded = False
_loading_plugin: str | None = None
_lock = threading.RLock()


def operation(name: str, summary: str, params: tuple[Param, ...] | list[Param] = (), **flags):
    """Register the decorated `fn(job, params) -> result` as operation `name`.

    Flags: `writes`, `experimental`, `requires`, `estimate`, `formats`, `resumable`.
    """
    def decorate(fn):
        if name in _REGISTRY and _REGISTRY[name].fn.__module__ != fn.__module__:
            raise ValueError(f"operation {name} is already registered by {_REGISTRY[name].fn.__module__}")
        group, _, verb = name.partition(".")
        if not group or not verb:
            raise ValueError(f"operation name {name!r} must be '<group>.<verb>'")
        names = [p.name for p in params]
        if len(set(names)) != len(names):
            raise ValueError(f"operation {name}: duplicate parameter name")
        op = Operation(name, summary, tuple(params), fn, **flags)
        unknown = sorted(set(op.formats) - set(FORMATS))
        if unknown:
            raise ValueError(f"operation {name}: unknown format {', '.join(unknown)}")
        _REGISTRY[name] = op
        if _loading_plugin is not None:
            _ORIGIN[name] = _loading_plugin
        else:
            _ORIGIN.pop(name, None)
        return fn
    return decorate


def _plugin_entry_points() -> list:
    from importlib import metadata

    try:
        return sorted(metadata.entry_points(group=PLUGIN_GROUP), key=lambda e: (e.name, e.value))
    except Exception:  # a broken installed distribution must not take the registry down
        return []


def load_plugins() -> None:
    """Load every `llmscan.operations` entry point and every module in `LLMSCAN_PLUGINS`.

    An entry point names a module that registers operations on import, or a callable that does so
    when called with no arguments. A plugin that raises is skipped and reported by `unavailable()`;
    operations it registered before failing are removed.
    """
    global _loading_plugin
    sources: list[tuple[str, Callable[[], Any]]] = []
    for ep in _plugin_entry_points():
        dist = getattr(getattr(ep, "dist", None), "name", None)
        sources.append((f"plugin:{dist or ep.name}", ep.load))
    for module in filter(None, (m.strip() for m in os.environ.get(PLUGIN_ENV, "").split(","))):
        sources.append((f"plugin:{module}", lambda module=module: importlib.import_module(module)))
    with _lock:
        for label, load in sources:
            before = dict(_REGISTRY)
            _loading_plugin = label
            try:
                loaded = load()
                if callable(loaded) and not isinstance(loaded, type(sys)):
                    loaded()
                _UNAVAILABLE.pop(label, None)
            except Exception as e:  # third-party code: any failure is the plugin's, not llmscan's
                for added in set(_REGISTRY) - set(before):
                    _ORIGIN.pop(added, None)
                _REGISTRY.clear()
                _REGISTRY.update(before)
                _UNAVAILABLE[label] = f"{type(e).__name__}: {e}"
            finally:
                _loading_plugin = None


def load_all() -> None:
    global _loaded
    with _lock:
        if _loaded:
            return
        _loaded = True
        for module in MODULES:
            try:
                importlib.import_module(module)
            except ImportError as e:  # an optional dependency is missing
                _UNAVAILABLE[module] = str(e)
        load_plugins()


def all_operations() -> list[Operation]:
    """Every registered operation, sorted by name (loads built-in modules and plugins on first use)."""
    load_all()
    return [_REGISTRY[n] for n in sorted(_REGISTRY)]


def groups() -> dict[str, list[Operation]]:
    """Operations by group, both sorted by name."""
    out: dict[str, list[Operation]] = {}
    for op in all_operations():
        out.setdefault(op.group, []).append(op)
    return out


def unavailable() -> dict[str, str]:
    """Modules and plugins that could not be loaded, with the reason."""
    load_all()
    return dict(_UNAVAILABLE)


def get(name: str) -> Operation:
    """The operation called `name`; `OperationError` (with close matches) if there is none."""
    load_all()
    try:
        return _REGISTRY[name]
    except KeyError:
        import difflib

        near = difflib.get_close_matches(name, list(_REGISTRY), n=3, cutoff=0.6)
        hint = f" (did you mean {', '.join(near)}?)" if near else ""
        raise OperationError(f"unknown operation {name!r}{hint}") from None


def run(name: str, params: dict | None = None, job: Job | None = None) -> Any:
    """Validate `params` and run operation `name` in this process; returns its JSON-serialisable result."""
    op = get(name)
    return op.fn(job or Job(), op.validate(params or {}))


def _path_bytes(path: Path) -> int:
    try:
        if path.is_dir():
            return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        return path.stat().st_size
    except OSError:
        return 0


def available_memory() -> int | None:
    """Bytes of RAM a new process can use now, or None if this platform does not say."""
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/meminfo", encoding="ascii") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        elif sys.platform == "win32":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (n, ctypes.c_ulonglong) for n in ("total", "avail", "tpage", "apage", "tvirt", "avirt", "ext")]

            status = Status()
            status.length = ctypes.sizeof(Status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.avail)
        else:  # macOS and other POSIX: total physical memory is the best portable figure
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (OSError, ValueError, AttributeError):
        pass
    return None


def estimate(name: str, params: dict | None = None) -> dict:
    """Resources `name` is expected to need with `params`, next to what this machine has free.

    `input_bytes` is the size on disk of every existing `path` parameter. `peak_memory_bytes`,
    `output_bytes`, `seconds` and `notes` come from the operation's own `estimate` when it declares
    one (`declared: true`); otherwise `output_bytes` falls back to the input size for operations
    that write and the rest are null. `fits_memory` / `fits_disk` are null when either side of the
    comparison is unknown.
    """
    import shutil

    op = get(name)
    values = op.validate(params or {})
    inputs = {p.name: _path_bytes(Path(values[p.name])) for p in op.params
              if p.type == "path" and values.get(p.name) and Path(values[p.name]).exists()}
    out: dict[str, Any] = {
        "operation": op.name, "declared": op.estimate is not None, "inputs": inputs,
        "input_bytes": sum(inputs.values()), "peak_memory_bytes": None,
        "output_bytes": max(inputs.values(), default=0) if op.writes else 0, "seconds": None, "notes": [],
    }
    if op.estimate is not None:
        declared = op.estimate(values) or {}
        for key in ("peak_memory_bytes", "output_bytes", "seconds"):
            if declared.get(key) is not None:
                out[key] = declared[key]
        notes = declared.get("notes") or []
        out["notes"] = [notes] if isinstance(notes, str) else list(notes)
        out.update({k: v for k, v in declared.items() if k not in out})
    target = next((Path(values[p.name]) for p in op.params if p.type == "path" and values.get(p.name)
                   and not Path(values[p.name]).exists()), None) if op.writes else None
    probe = target if target is not None else Path.cwd()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        free_disk = shutil.disk_usage(probe).free
    except OSError:
        free_disk = None
    memory = available_memory()
    out["available_memory_bytes"] = memory
    out["free_disk_bytes"] = free_disk
    out["fits_memory"] = None if memory is None or out["peak_memory_bytes"] is None \
        else bool(out["peak_memory_bytes"] <= memory)
    out["fits_disk"] = None if free_disk is None or out["output_bytes"] is None \
        else bool(out["output_bytes"] <= free_disk)
    return out


def _registering_modules() -> set[str]:
    """Modules whose import registers operations: the listed ones and those defining a registered function."""
    return set(MODULES) | {op.fn.__module__ for op in _REGISTRY.values()}


def reset() -> None:
    """Forget every registration and load state. For tests and for reloading plugins."""
    global _loaded
    with _lock:
        for name in _registering_modules():  # so the next load re-imports and re-registers them
            sys.modules.pop(name, None)
        _REGISTRY.clear()
        _UNAVAILABLE.clear()
        _ORIGIN.clear()
        _loaded = False


@contextlib.contextmanager
def isolated():
    """Start from an unloaded registry and put the previous one back on exit. For tests that change
    plugins or register throwaway operations without disturbing operations other code registered."""
    global _loaded
    with _lock:
        modules = {name: sys.modules[name] for name in _registering_modules() if name in sys.modules}
        saved = (dict(_REGISTRY), dict(_UNAVAILABLE), dict(_ORIGIN), _loaded)
    reset()
    try:
        yield
    finally:
        reset()
        with _lock:
            _REGISTRY.update(saved[0])
            _UNAVAILABLE.update(saved[1])
            _ORIGIN.update(saved[2])
            _loaded = saved[3]
            sys.modules.update(modules)
