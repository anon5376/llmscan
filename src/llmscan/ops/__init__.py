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
"""

from __future__ import annotations

import importlib
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

# Modules that register operations. Each team appends its module here; nothing else is shared.
MODULES = [
    "llmscan.ops.inspect",
    "llmscan.watermark.forensics",
    "llmscan.watermark.collusion",
]

PARAM_TYPES = {"str", "int", "float", "bool", "path", "choice", "json"}


class OperationError(ValueError):
    """A user-facing failure: bad parameters, an unsupported format, a refused overwrite."""


class Cancelled(Exception):
    """Raised inside an operation by `Job.check()` after the caller asked it to stop."""


@dataclass(frozen=True)
class Param:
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
    name: str  # "<group>.<verb>", e.g. "inspect.summary"
    summary: str
    params: tuple[Param, ...]
    fn: Callable[[Job, dict], Any]
    writes: bool = False  # creates or changes files; front ends offer a dry run first
    experimental: bool = False  # reliability not yet established; front ends label it
    requires: tuple[str, ...] = ()  # optional packages, e.g. ("torch",)

    @property
    def group(self) -> str:
        return self.name.split(".", 1)[0]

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
        return out

    def describe(self) -> dict:
        return {
            "name": self.name, "group": self.group, "summary": self.summary, "writes": self.writes,
            "experimental": self.experimental, "requires": list(self.requires),
            "params": [{k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(p).items()} for p in self.params],
        }


_REGISTRY: dict[str, Operation] = {}
_UNAVAILABLE: dict[str, str] = {}
_loaded = False


def operation(name: str, summary: str, params: tuple[Param, ...] | list[Param] = (), **flags):
    """Register the decorated `fn(job, params) -> result` as operation `name`."""
    def decorate(fn):
        if name in _REGISTRY and _REGISTRY[name].fn.__module__ != fn.__module__:
            raise ValueError(f"operation {name} is already registered by {_REGISTRY[name].fn.__module__}")
        if "." not in name:
            raise ValueError(f"operation name {name!r} must be '<group>.<verb>'")
        _REGISTRY[name] = Operation(name, summary, tuple(params), fn, **flags)
        return fn
    return decorate


def load_all() -> None:
    global _loaded
    if _loaded:
        return
    _loaded = True
    for module in MODULES:
        try:
            importlib.import_module(module)
        except ImportError as e:  # an optional dependency is missing
            _UNAVAILABLE[module] = str(e)


def all_operations() -> list[Operation]:
    load_all()
    return [_REGISTRY[n] for n in sorted(_REGISTRY)]


def unavailable() -> dict[str, str]:
    load_all()
    return dict(_UNAVAILABLE)


def get(name: str) -> Operation:
    load_all()
    try:
        return _REGISTRY[name]
    except KeyError:
        raise OperationError(f"unknown operation {name!r}") from None


def run(name: str, params: dict | None = None, job: Job | None = None) -> Any:
    op = get(name)
    return op.fn(job or Job(), op.validate(params or {}))
