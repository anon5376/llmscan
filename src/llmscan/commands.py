"""`llmscan <command>`: the CLI view of the operation registry.

    llmscan help                               commands and operation groups
    llmscan <group>                            the operations of one group
    llmscan <group> <verb> --help              one operation's flags
    llmscan <group> <verb> --flag VALUE ...    run it (also: positional required values, key=value)
    llmscan run NAME key=value ...             run it by registry name; the result is JSON on stdout
    llmscan ops [NAME]                         list operations / describe one as JSON
    llmscan jobs [list|show|events|wait|cancel|resume|result|rm|clean]
    llmscan replay JOB|CONFIG [key=value ...]  re-run a recorded job and compare
    llmscan batch FILE.json [-j N]             run many operations, N at a time
    llmscan plugins                            operations registered by third-party packages
    llmscan docs [--check]                     regenerate docs/API.md and docs/CLI.md

Every flag of `llmscan <group> <verb>` is generated from the operation's declared parameters;
nothing here knows any particular operation. `llmscan --base ... --suspect ...` (no command)
remains the original scan.

Exit status: 0 success, 1 the operation failed or refused, 2 usage error, 3 a required optional
package is missing, 4 unexpected internal error, 130 cancelled.
"""

from __future__ import annotations

import argparse
import contextlib
import difflib
import json
import os
import shutil
import signal
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from llmscan import __version__, ops

EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_UNAVAILABLE, EXIT_INTERNAL, EXIT_CANCELLED = 0, 1, 2, 3, 4, 130
EXIT_CODES = {
    EXIT_OK: "success",
    EXIT_FAILED: "the operation failed or refused (bad parameter, unsupported format, refused overwrite, "
                 "a job that failed, a replay that differs)",
    EXIT_USAGE: "usage error: unknown command or operation, unknown flag, missing argument",
    EXIT_UNAVAILABLE: "the operation needs an optional package that is not installed",
    EXIT_INTERNAL: "unexpected internal error (a bug); re-run with --traceback",
    EXIT_CANCELLED: "cancelled (Ctrl-C, `llmscan jobs cancel`, SIGTERM)",
}
COMMANDS = {
    "help": "show commands and operation groups, or help for one group or operation",
    "ops": "list operations, or describe one as JSON",
    "run": "run an operation by registry name with key=value parameters; prints JSON",
    "jobs": "list, follow, cancel, resume and clean jobs",
    "replay": "re-run a recorded job from its config and compare the outcome",
    "batch": "run a list of operations from a JSON file, several at a time",
    "plugins": "list operations registered by third-party packages",
    "app": "open the desktop app (local only)",
    "docs": "regenerate docs/API.md and docs/CLI.md from the registry",
    "version": "print the llmscan version",
}
USAGE = ("usage: llmscan <group> <verb> [--flags] | llmscan run NAME [key=value ...] [--params FILE.json] | "
         "llmscan ops [NAME] | llmscan help")

# (name, argparse options) of the flags every operation command accepts. A flag whose name an
# operation parameter already uses is offered as --cli-<name> for that operation instead.
GLOBAL_FLAGS: tuple[tuple[str, dict], ...] = (
    ("json", dict(action="store_true", help="print the result as JSON (default for `llmscan run`)")),
    ("dry-run", dict(action="store_true", help="validate and show what would run, without running; an operation "
                                               "with its own dry_run parameter previews its changes instead")),
    ("estimate", dict(action="store_true", help="print the resource estimate and exit")),
    ("params", dict(metavar="FILE.json", help="read parameters from a JSON object; flags override it")),
    ("result-file", dict(metavar="FILE", help="also write the result as JSON to FILE")),
    ("quiet", dict(action="store_true", help="no progress on stderr")),
    ("job", dict(action=argparse.BooleanOptionalAction, default=None,
                 help="run in a worker process with a persistent job directory (default for operations "
                      "that write; --no-job runs in this process)")),
    ("detach", dict(action="store_true", help="start the job, print its id and return (implies --job)")),
    ("jobs-dir", dict(metavar="DIR", help="where job directories live (default: $LLMSCAN_JOBS_DIR or ~/.llmscan/jobs)")),
    ("seed", dict(type=int, metavar="N", help="seed recorded with the job and applied to Python, numpy and torch "
                                              "random state in the worker (default: 0)")),
    ("traceback", dict(action="store_true", help="show the Python traceback of an unexpected error")),
)


class Usage(Exception):
    """A command-line mistake: exit status 2."""


class _Done(Exception):
    """argparse finished by itself (it printed help)."""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str):
        raise Usage(f"{self.prog}: {message}\n{self.format_usage().rstrip()}")

    def exit(self, status: int = 0, message: str | None = None):
        if message:
            print(message, file=sys.stderr, end="")
        raise _Done()


def flag_of(name: str) -> str:
    return "--" + name.replace("_", "-")


def _json_value(text: str) -> Any:
    try:
        if text.startswith("@"):
            with open(text[1:], encoding="utf-8") as f:
                return json.load(f)
        return json.loads(text)
    except OSError as e:
        raise argparse.ArgumentTypeError(f"cannot read {text[1:]}: {e.strerror}") from None
    except ValueError:
        raise argparse.ArgumentTypeError(f"not JSON: {text!r} (quote strings, or pass @FILE)") from None


def param_help(p: ops.Param) -> str:
    parts = [p.help or p.type]
    if p.type == "choice":
        parts.append("one of: " + ", ".join(p.choices))
    limits = [f"{label} {value:g}" for label, value in (("min", p.minimum), ("max", p.maximum)) if value is not None]
    if limits:
        parts.append(", ".join(limits))
    if p.required:
        parts.append("required")
    elif p.default is not None:
        parts.append(f"default: {json.dumps(p.default) if not isinstance(p.default, str) else p.default}")
    if p.advanced:
        parts.append("advanced")
    return "; ".join(parts).replace("%", "%%")


def global_flags(op: ops.Operation) -> dict[str, str]:
    """Global flag name -> the spelling it has for this operation."""
    taken = {flag_of(p.name) for p in op.params} | {"--no-" + p.name.replace("_", "-") for p in op.params if p.type == "bool"}
    return {name: (f"--{name}" if f"--{name}" not in taken else f"--cli-{name}") for name, _ in GLOBAL_FLAGS}


def build_parser(op: ops.Operation, prog: str) -> _Parser:
    """The argument parser of one operation, generated from its declared parameters."""
    required = [p for p in op.params if p.required]
    notes = [op.summary]
    if op.description:
        notes.append(op.description)
    tags = [t for t, on in (("experimental: reliability not yet established", op.experimental),
                            ("writes files: never to an input; preview with --dry-run", op.writes),
                            ("resumable: `llmscan jobs resume` continues an interrupted job", op.resumable)) if on]
    if op.requires:
        tags.append("requires: " + ", ".join(op.requires))
    if op.formats:
        tags.append("formats: " + ", ".join(op.formats))
    if tags:
        notes.append("\n".join(tags))
    if required:
        notes.append("Required values may be given in order without their flag: "
                     + " ".join(p.name.upper() for p in required) + ". key=value words are accepted too.")
    parser = _Parser(prog=prog, description="\n\n".join(notes), allow_abbrev=False,
                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("words", nargs="*", metavar="VALUE", help=argparse.SUPPRESS)
    group = parser.add_argument_group("parameters")
    for p in op.params:
        flags = [flag_of(p.name)] + ([f"--{p.name}"] if "_" in p.name else [])
        options: dict[str, Any] = dict(dest=f"p_{p.name}", default=argparse.SUPPRESS, help=param_help(p))
        if p.type == "bool":
            options["action"] = argparse.BooleanOptionalAction
        elif p.type == "json":
            options.update(type=_json_value, metavar="JSON|@FILE")
        elif p.type == "choice":
            options.update(choices=p.choices, metavar="{" + ",".join(p.choices) + "}")
        else:
            options["metavar"] = {"path": "PATH", "int": "N", "float": "X"}.get(p.type, "TEXT")
        group.add_argument(*flags, **options)
    general = parser.add_argument_group("general")
    spelling = global_flags(op)
    has_dry_run = any(p.name == "dry_run" for p in op.params)
    for name, options in GLOBAL_FLAGS:
        if name == "dry-run" and has_dry_run:
            continue
        general.add_argument(spelling[name], dest="g_" + name.replace("-", "_"), **options)
    return parser


def collect(op: ops.Operation, args: argparse.Namespace) -> dict:
    """Parameter values from --params, flags, key=value words and positional values, in that order of precedence."""
    values: dict = {}
    if getattr(args, "g_params", None):
        try:
            with open(args.g_params, encoding="utf-8") as f:
                loaded = json.load(f)
        except (OSError, ValueError) as e:
            raise ops.OperationError(f"--params {args.g_params}: {e}") from None
        if not isinstance(loaded, dict):
            raise ops.OperationError(f"--params {args.g_params}: expected a JSON object")
        values.update(loaded.get("params", loaded) if "operation" in loaded else loaded)  # a job config works too
    flagged = {k[2:]: v for k, v in vars(args).items() if k.startswith("p_")}
    types = {p.name: p.type for p in op.params}
    positional = []
    for word in args.words:
        key, sep, text = word.partition("=")
        if sep and (key in types or key.replace("-", "_") in types or key.isidentifier()):
            key = key if key in types else key.replace("-", "_")
            if types.get(key) == "json":
                try:
                    flagged[key] = json.loads(text)
                except ValueError:
                    raise ops.OperationError(f"{key}: not JSON: {text!r}") from None
            else:
                flagged[key] = text
        else:
            positional.append(word)
    values.update(flagged)
    free = [p.name for p in op.params if p.required and p.name not in values]
    if len(positional) > len(free):
        extra = positional[len(free)]
        raise ops.OperationError(f"expected key=value, got {extra!r}" if not free else f"unexpected argument {extra!r}")
    values.update(zip(free, positional))
    return values


class Progress:
    """Progress on stderr: one updating line on a terminal, throttled lines otherwise."""

    def __init__(self, quiet: bool = False, stream=None):
        self.stream = stream or sys.stderr
        self.quiet = quiet
        self.tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self.last = 0.0
        self.open_line = False
        self.lock = threading.Lock()

    def __call__(self, fraction: float, message: str = "") -> None:
        if self.quiet:
            return
        with self.lock:
            now = time.monotonic()
            if fraction < 1.0 and now - self.last < (0.1 if self.tty else 1.0):
                return
            self.last = now
            if self.tty:
                width = shutil.get_terminal_size((80, 20)).columns
                bar = "#" * int(fraction * 20)
                line = f"[{bar:<20}] {fraction:6.1%} {message}"[:width - 1]
                self.stream.write("\r\x1b[2K" + line)
                self.open_line = True
            else:
                self.stream.write(f"{fraction:6.1%} {message}\n")
            self.stream.flush()

    def note(self, text: str) -> None:
        if not self.quiet:
            self.close()
            print(text, file=self.stream)

    def close(self) -> None:
        with self.lock:
            if self.open_line:
                self.stream.write("\r\x1b[2K")
                self.stream.flush()
                self.open_line = False


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (dict, list)):
        text = json.dumps(value, default=str)
        return text if len(text) <= 60 else text[:57] + "..."
    return str(value)


def render(value: Any, indent: int = 0) -> str:
    """A result as indented text; lists of flat records become tables. `--json` is the lossless form."""
    pad = "  " * indent
    if isinstance(value, dict):
        lines = []
        for key, item in value.items():
            if isinstance(item, dict) and item:
                lines.append(f"{pad}{key}:")
                lines.append(render(item, indent + 1))
            elif isinstance(item, list) and item and all(isinstance(i, dict) for i in item):
                lines.append(f"{pad}{key}:")
                lines.append(render(item, indent + 1))
            elif isinstance(item, list) and len(item) > 12:
                lines.append(f"{pad}{key}:")
                lines.extend(f"{pad}  {_cell(i)}" for i in item)
            elif isinstance(item, list):
                lines.append(f"{pad}{key}: {', '.join(_cell(i) for i in item) or '-'}")
            else:
                lines.append(f"{pad}{key}: {_cell(item)}")
        return "\n".join(lines)
    if isinstance(value, list) and value and all(isinstance(i, dict) for i in value):
        columns: list[str] = []
        for row in value:
            columns.extend(k for k in row if k not in columns)
        cells = [[_cell(row.get(c)) for c in columns] for row in value]
        widths = [max(len(c), *(len(r[i]) for r in cells)) for i, c in enumerate(columns)]
        numeric = [all(isinstance(row.get(c), (int, float)) or row.get(c) is None for row in value) for c in columns]
        fmt = lambda r: pad + "  ".join(x.rjust(w) if n else x.ljust(w) for x, w, n in zip(r, widths, numeric)).rstrip()
        return "\n".join([fmt(columns)] + [fmt(r) for r in cells])
    if isinstance(value, list):
        return "\n".join(f"{pad}{_cell(i)}" for i in value)
    return pad + _cell(value)


def emit(value: Any, as_json: bool) -> None:
    print(json.dumps(value, indent=2, default=str) if as_json else render(value))


def _fail(message: str, code: int) -> int:
    print(f"llmscan: {message}", file=sys.stderr)
    return code


@contextlib.contextmanager
def _interruptible(job: ops.Job, progress: Progress):
    """First Ctrl-C (or SIGTERM) asks the operation to stop at its next report; the second interrupts it."""
    previous = {}

    def handler(signum, frame):
        if job.cancelled:
            raise KeyboardInterrupt
        job.cancel()
        if not progress.quiet:  # the handler may interrupt Progress while it holds its lock or the stream's, so
            with contextlib.suppress(OSError, ValueError):  # write straight to the descriptor
                os.write(progress.stream.fileno(), b"\nllmscan: cancelling at the next safe point (Ctrl-C again to stop now)\n")

    for name in ("SIGINT", "SIGTERM"):
        try:
            previous[name] = signal.signal(getattr(signal, name), handler)
        except (ValueError, OSError, AttributeError):  # not the main thread, or no such signal here
            pass
    try:
        yield
    finally:
        for name, old in previous.items():
            signal.signal(getattr(signal, name), old)


def _job_failure(status: dict, show_traceback: bool) -> int:
    error = status.get("error") or {}
    kind = error.get("kind")
    if status["state"] == "cancelled":
        return _fail("cancelled", EXIT_CANCELLED)
    if kind == "operation":
        return _fail(error.get("message", "operation failed"), EXIT_FAILED)
    if kind == "unavailable":
        return _fail(error.get("message", "a required package is missing"), EXIT_UNAVAILABLE)
    if show_traceback and error.get("traceback"):
        print(error["traceback"], file=sys.stderr, end="")
    log = Path(status["dir"]) / "worker.log"
    return _fail(f"job {status['id']} {status['state']}: {error.get('message', 'no details')} (see {log})",
                 EXIT_FAILED if status["state"] == "crashed" else EXIT_INTERNAL)


def _follow(handle, progress: Progress, grace: float = 10.0) -> dict:
    """Wait for a job, showing its progress; Ctrl-C cancels it (and kills it after `grace` seconds)."""
    def on_event(event: dict) -> None:
        if event.get("type") == "progress":
            progress(event.get("fraction", 0.0), event.get("message", ""))

    previous = None
    with contextlib.suppress(ValueError, OSError, AttributeError):
        previous = signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        status = handle.wait(on_event=on_event)
    except KeyboardInterrupt:
        progress.note(f"llmscan: cancelling job {handle.id}")
        try:
            status = handle.cancel(grace=grace)
        except KeyboardInterrupt:
            status = handle.cancel(grace=0.0)
    finally:
        if previous is not None:
            with contextlib.suppress(ValueError, OSError):
                signal.signal(signal.SIGTERM, previous)
        progress.close()
    return status


def execute(op: ops.Operation, args: argparse.Namespace, always_json: bool) -> int:
    """Run one operation as the parsed command line asks. Shared by `llmscan run` and `llmscan <group> <verb>`."""
    g = lambda name, default=None: getattr(args, "g_" + name, default)
    as_json = always_json or bool(g("json"))
    values = collect(op, args)
    has_dry_run = any(p.name == "dry_run" for p in op.params)
    validated = op.validate(values)
    if g("result_file"):
        target = Path(g("result_file")).resolve()
        if any(p.type == "path" and validated.get(p.name) and Path(validated[p.name]).resolve() == target for p in op.params):
            raise ops.OperationError(f"--result-file {target} is also a parameter of the operation")
        ops.refuse_output_on_inputs("--result-file", g("result_file"), [
            validated[p.name] for p in op.params if p.type == "path" and validated.get(p.name)
            and (p.name not in ops.OUTPUT_PARAMS or Path(validated[p.name]).exists())])
    if g("estimate"):
        emit(ops.estimate(op.name, values), as_json)
        return EXIT_OK
    if g("dry_run") and not has_dry_run:
        plan = {"dry_run": True, "operation": op.name, "writes": op.writes, "experimental": op.experimental,
                "params": validated, "missing_packages": op.missing(), "estimate": ops.estimate(op.name, values),
                "note": "parameters are valid; nothing was run"
                        + (" (this operation declares no dry_run parameter, so its changes cannot be previewed)"
                           if op.writes else "")}
        emit(plan, as_json)
        return EXIT_OK
    missing = op.missing()
    if missing:
        return _fail(f"{op.name} needs {', '.join(missing)}, which is not installed "
                     "(pip install 'llmscan[runtime]' provides torch and transformers)", EXIT_UNAVAILABLE)
    progress = Progress(quiet=bool(g("quiet")))
    preview = has_dry_run and bool(validated.get("dry_run"))
    use_job = g("job")
    if g("detach"):
        if use_job is False:
            raise Usage("--detach needs a job; do not combine it with --no-job")
        use_job = True
    if use_job is None:
        use_job = op.writes and not preview and not always_json
    if use_job:
        from llmscan import jobs

        try:
            handle = jobs.submit(op.name, values, root=g("jobs_dir"), seed=g("seed") or 0, attached=not g("detach"))
        except OSError as e:
            if g("job") or g("detach"):
                return _fail(f"cannot create a job directory: {e}", EXIT_FAILED)
            progress.note(f"llmscan: cannot create a job directory ({e}); running in this process")
            handle = None
        if handle is not None:
            if g("detach"):
                emit({"job": handle.id, "dir": str(handle.dir), "state": handle.status()["state"]}, as_json)
                return EXIT_OK
            progress.note(f"llmscan: job {handle.id} ({handle.dir})")
            status = _follow(handle, progress)
            if status["state"] != "done":
                return _job_failure(status, bool(g("traceback")))
            result = handle.result()
            return _finish(result, as_json, g("result_file"))
    job = ops.Job(progress=progress)
    try:
        with _interruptible(job, progress):
            if g("seed") is not None:
                from llmscan.jobs.worker import seed_everything

                seed_everything(g("seed"), op.requires)
            result = op.fn(job, validated)
    finally:
        progress.close()
    return _finish(result, as_json, g("result_file"))


def _finish(result: Any, as_json: bool, result_file: str | None) -> int:
    if result_file:
        from llmscan import atomic

        path = Path(result_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_text(path, json.dumps(result, indent=2, default=str) + "\n")
    emit(result, as_json)
    return EXIT_OK


def overview() -> str:
    lines = ["llmscan: inspect, compare, modify and evaluate open-weight language models", "",
             "  llmscan --base B --suspect S [...]     the original base-vs-suspect scan (llmscan --help)",
             "  llmscan <group> <verb> [--flags]       run an operation (llmscan <group> <verb> --help)", "", "commands:"]
    lines += [f"  {name:10} {text}" for name, text in COMMANDS.items()]
    lines += ["", "operation groups:"]
    for group, members in ops.groups().items():
        verbs = ", ".join(op.verb for op in members)
        lines.append(f"  {group:10} {verbs}")
    for module, why in ops.unavailable().items():
        lines.append(f"  unavailable: {module} ({why})")
    lines += ["", "exit status:"] + [f"  {code:<4} {text}" for code, text in EXIT_CODES.items()]
    return "\n".join(lines)


def group_help(group: str) -> str:
    members = ops.groups()[group]
    width = max(len(op.verb) for op in members)
    lines = [f"usage: llmscan {group} <verb> [--flags]", "", f"{group} operations:"]
    for op in members:
        tags = "".join(f" [{t}]" for t, on in (("experimental", op.experimental), ("writes", op.writes)) if on)
        lines.append(f"  {op.verb:{width}}  {op.summary}{tags}")
    lines += ["", f"llmscan {group} <verb> --help shows the flags of one operation."]
    return "\n".join(lines)


def _split_ops_args(rest: list[str]) -> tuple[list[str], bool]:
    return [a for a in rest if a != "--json"], "--json" in rest


def _cmd_ops(rest: list[str]) -> int:
    names, as_json = _split_ops_args(rest)
    if not names:
        if as_json:
            print(json.dumps({"operations": [op.describe() for op in ops.all_operations()],
                              "unavailable": ops.unavailable()}, indent=2, default=str))
            return EXIT_OK
        for op in ops.all_operations():
            flag = " [experimental]" if op.experimental else ""
            print(f"{op.name:32} {op.summary}{flag}")
        for module, why in ops.unavailable().items():
            print(f"unavailable: {module} ({why})", file=sys.stderr)
        return EXIT_OK
    if len(names) == 1:
        print(json.dumps(ops.get(names[0]).describe(), indent=2, default=str))
        return EXIT_OK
    raise Usage("usage: llmscan ops [NAME] [--json]")


def _cmd_plugins(rest: list[str]) -> int:
    _, as_json = _split_ops_args(rest)
    rows = [{"operation": op.name, "plugin": op.origin.removeprefix("plugin:"), "summary": op.summary}
            for op in ops.all_operations() if op.origin != "builtin"]
    failed = {k.removeprefix("plugin:"): v for k, v in ops.unavailable().items() if k.startswith("plugin:")}
    if as_json:
        print(json.dumps({"operations": rows, "failed": failed, "entry_point_group": ops.PLUGIN_GROUP,
                          "environment_variable": ops.PLUGIN_ENV}, indent=2))
    else:
        print(render(rows) if rows else f"no plugin operations (entry-point group: {ops.PLUGIN_GROUP}; "
                                         f"or set {ops.PLUGIN_ENV}=module)")
        for name, why in failed.items():
            print(f"failed: {name} ({why})", file=sys.stderr)
    return EXIT_OK


def _jobs_parser() -> _Parser:
    parser = _Parser(prog="llmscan jobs", description="Inspect and control jobs.", allow_abbrev=False)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="print JSON")
    common.add_argument("--jobs-dir", metavar="DIR", help="job root (default: $LLMSCAN_JOBS_DIR or ~/.llmscan/jobs)")
    sub = parser.add_subparsers(dest="action", parser_class=_Parser)
    sub.add_parser("list", parents=[common], help="every job and its state (the default)")
    for name, text in (("show", "state, progress, timing, peak memory and config of one job"),
                       ("result", "print a finished job's result"),
                       ("resume", "start a new attempt of a crashed, cancelled or failed job and follow it"),
                       ("rm", "delete one job directory")):
        one = sub.add_parser(name, parents=[common], help=text)
        one.add_argument("job", help="job id, unique prefix or suffix, or job directory")
        if name == "resume":
            one.add_argument("--detach", action="store_true", help="do not wait for it")
            one.add_argument("--quiet", action="store_true", help="no progress on stderr")
    events = sub.add_parser("events", parents=[common], help="print a job's events, one JSON object per line")
    events.add_argument("job")
    events.add_argument("--follow", action="store_true", help="keep printing until the job is final")
    wait = sub.add_parser("wait", parents=[common], help="follow a job until it is final; exit like the operation would")
    wait.add_argument("job")
    wait.add_argument("--quiet", action="store_true")
    cancel = sub.add_parser("cancel", parents=[common], help="ask a job to stop at its next progress report")
    cancel.add_argument("job")
    cancel.add_argument("--kill-after", type=float, metavar="SECONDS",
                        help="kill the worker if it has not stopped by then (0 kills at once)")
    clean = sub.add_parser("clean", parents=[common], help="delete finished, failed, cancelled and crashed jobs")
    clean.add_argument("--older-than", type=float, default=0.0, metavar="DAYS")
    worker = sub.add_parser("worker")  # how a frozen application starts its worker; not for users
    worker.add_argument("job")
    return parser


def _job_row(status: dict) -> dict:
    return {"id": status["id"], "state": status["state"], "operation": status.get("operation"),
            "progress": f"{status.get('fraction', 0.0):.0%}", "seconds": status.get("seconds"),
            "peak_mib": round(status["peak_rss_bytes"] / 2**20) if status.get("peak_rss_bytes") else None,
            "attempt": status.get("attempt"), "created": status.get("created")}


def _cmd_jobs(rest: list[str]) -> int:
    from llmscan import jobs

    args = _jobs_parser().parse_args(rest or ["list"])
    action = args.action or "list"
    if action == "worker":
        from llmscan.jobs import worker

        return worker.main([args.job])
    root = args.jobs_dir
    if action == "list":
        statuses = jobs.list_jobs(root)
        if args.json:
            print(json.dumps(statuses, indent=2, default=str))
        else:
            print(render([_job_row(s) for s in statuses]) if statuses else f"no jobs in {root or jobs.default_root()}")
        return EXIT_OK
    if action == "clean":
        removed = jobs.clean(root, args.older_than)
        emit({"removed": removed}, args.json)
        return EXIT_OK
    handle = jobs.get(args.job, root)
    if action == "show":
        emit({**handle.status(), "config": handle.config()}, args.json)
    elif action == "result":
        emit(handle.result(), True)
    elif action == "events":
        for event in handle.events(follow=args.follow):
            print(json.dumps(event, default=str), flush=True)
    elif action == "cancel":
        status = handle.cancel(grace=args.kill_after)
        emit(_job_row(status) if not args.json else status, args.json)
    elif action == "rm":
        handle.remove()
        emit({"removed": [handle.id]}, args.json)
    elif action in ("wait", "resume"):
        if action == "resume":
            handle.resume(attached=not args.detach)
            if args.detach:
                emit(_job_row(handle.status()) if not args.json else handle.status(), args.json)
                return EXIT_OK
        status = _follow(handle, Progress(quiet=args.quiet))
        if status["state"] != "done":
            return _job_failure(status, False)
        emit(handle.result(), True)
    return EXIT_OK


def _key_values(words: list[str], operation: str | None = None) -> dict:
    types = {p.name: p.type for p in ops.get(operation).params} if operation else {}
    out = {}
    for word in words:
        key, sep, text = word.partition("=")
        if not sep:
            raise Usage(f"expected key=value, got {word!r}")
        try:
            out[key] = json.loads(text) if types.get(key) == "json" else text
        except ValueError:
            raise Usage(f"{key}: not JSON: {text!r}") from None
    return out


def _cmd_replay(rest: list[str]) -> int:
    from llmscan import jobs

    parser = _Parser(prog="llmscan replay", allow_abbrev=False, description=(
        "Re-run a recorded job from its config.json with the same parameters, seed and working directory, then "
        "compare the result and the SHA-256 of every output file with the original. key=value words override "
        "parameters (an operation that refuses to overwrite needs a new output path). Exit status 0 if the "
        "outcome is identical or there is no finished original to compare with, 1 if it differs."))
    parser.add_argument("source", help="job id, job directory, or a config.json")
    parser.add_argument("overrides", nargs="*", metavar="key=value")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--jobs-dir", metavar="DIR")
    args = parser.parse_args(rest)
    config, _ = jobs.load_config(args.source, args.jobs_dir)
    overrides = _key_values(args.overrides, config["operation"])
    handle = jobs.replay(args.source, overrides, root=args.jobs_dir, attached=True)
    progress = Progress(quiet=args.quiet)
    progress.note(f"llmscan: job {handle.id} replays {args.source}")
    status = _follow(handle, progress)
    if status["state"] != "done":
        return _job_failure(status, False)
    report = jobs.compare_replay(handle, args.source, overrides)
    emit(report, args.json)
    return EXIT_FAILED if report["identical"] is False else EXIT_OK


def _cmd_batch(rest: list[str]) -> int:
    from llmscan import jobs

    parser = _Parser(prog="llmscan batch", allow_abbrev=False, description=(
        "Run every entry of a JSON list [{\"operation\": NAME, \"params\": {...}}, ...] as its own job, at most "
        "-j at a time. All entries are validated before the first starts. Exit status 0 if every job finished."))
    parser.add_argument("file", help="JSON file with the list of operations")
    parser.add_argument("-j", "--parallel", type=int, default=1, metavar="N", help="jobs running at once (default: 1)")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--jobs-dir", metavar="DIR")
    args = parser.parse_args(rest)
    try:
        with open(args.file, encoding="utf-8") as f:
            specs = json.load(f)
    except (OSError, ValueError) as e:
        raise ops.OperationError(f"{args.file}: {e}") from None
    if not isinstance(specs, list):
        raise ops.OperationError(f"{args.file}: expected a JSON list")
    progress = Progress(quiet=args.quiet)

    def on_event(handle, event: dict) -> None:
        if event.get("type") == "state" and event.get("state") in ("running",) + jobs.FINAL_STATES:
            progress.note(f"llmscan: {handle.id} {event['state']}")

    handles = jobs.run_many(specs, parallel=args.parallel, root=args.jobs_dir, on_event=on_event)
    statuses = [h.status() for h in handles]
    if args.json:
        print(json.dumps(statuses, indent=2, default=str))
    else:
        print(render([_job_row(s) for s in statuses]))
    return EXIT_OK if all(s["state"] == "done" for s in statuses) else EXIT_FAILED


def _cmd_docs(rest: list[str]) -> int:
    from llmscan.ops import docs

    parser = _Parser(prog="llmscan docs", allow_abbrev=False, description=(
        "Write docs/API.md and docs/CLI.md from the operation registry. With --check, write nothing and exit 1 "
        "if the files on disk differ from what the registry generates."))
    parser.add_argument("--out", default="docs", metavar="DIR", help="directory to write into (default: docs)")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(rest)
    stale = docs.write(Path(args.out), check=args.check)
    if args.check and stale:
        return _fail("out of date: " + ", ".join(str(p) for p in stale) + " (run `llmscan docs`)", EXIT_FAILED)
    for path in docs.FILES:
        print(f"{'checked' if args.check else 'wrote'} {Path(args.out) / path}")
    for module, why in ops.unavailable().items():
        print(f"llmscan: {module} is unavailable here and is missing from the reference ({why})", file=sys.stderr)
    return EXIT_OK


def _cmd_help(rest: list[str]) -> int:
    if not rest:
        print(overview())
        return EXIT_OK
    groups = ops.groups()
    name = ".".join(rest) if len(rest) == 2 else rest[0]
    if name in groups:
        print(group_help(name))
        return EXIT_OK
    op = ops.get(name)
    build_parser(op, f"llmscan {op.group} {op.verb}").print_help()
    return EXIT_OK


def _dispatch(argv: list[str]) -> int:
    command, rest = argv[0], argv[1:]
    if command == "help":
        return _cmd_help(rest)
    if command == "version":
        print(__version__)
        return EXIT_OK
    if command == "ops":
        return _cmd_ops(rest)
    if command == "plugins":
        return _cmd_plugins(rest)
    if command == "app":
        from llmscan.app import main as app_main

        return app_main(rest)
    if command == "jobs":
        return _cmd_jobs(rest)
    if command == "replay":
        return _cmd_replay(rest)
    if command == "batch":
        return _cmd_batch(rest)
    if command == "docs":
        return _cmd_docs(rest)
    if command == "run":
        if not rest or rest[0].startswith("-"):
            raise Usage(USAGE)
        op = ops.get(rest[0])
        return execute(op, build_parser(op, f"llmscan run {op.name}").parse_args(rest[1:]), always_json=True)
    groups = ops.groups()
    if command in groups:
        if not rest or rest[0] in ("-h", "--help", "help"):
            print(group_help(command))
            return EXIT_OK
        verb = rest[0].replace("-", "_")
        op = next((o for o in groups[command] if o.verb in (rest[0], verb) or o.verb.replace("-", "_") == verb), None)
        if op is None:
            near = difflib.get_close_matches(rest[0], [o.verb for o in groups[command]], n=3, cutoff=0.5)
            raise Usage(f"llmscan {command}: unknown operation {rest[0]!r}"
                        + (f" (did you mean {', '.join(near)}?)" if near else "") + "\n" + group_help(command))
        return execute(op, build_parser(op, f"llmscan {op.group} {op.verb}").parse_args(rest[1:]), always_json=False)
    if "." in command and command in {op.name for op in ops.all_operations()}:  # llmscan inspect.summary ...
        op = ops.get(command)
        return execute(op, build_parser(op, f"llmscan {op.group} {op.verb}").parse_args(rest), always_json=False)
    near = difflib.get_close_matches(command, list(COMMANDS) + list(groups), n=3, cutoff=0.6)
    raise Usage(f"llmscan: unknown command {command!r}" + (f" (did you mean {', '.join(near)}?)" if near else "")
                + "\n" + USAGE)


def main(argv: list[str]) -> int:
    show_traceback = "--traceback" in argv or bool(os.environ.get("LLMSCAN_TRACEBACK"))
    try:
        return _dispatch(argv)
    except _Done:
        return EXIT_OK
    except Usage as e:
        print(e, file=sys.stderr)
        return EXIT_USAGE
    except ops.OperationError as e:
        return _fail(str(e), EXIT_FAILED)
    except (ops.Cancelled, KeyboardInterrupt):
        return _fail("cancelled", EXIT_CANCELLED)
    except BrokenPipeError:  # `llmscan ... | head`
        with contextlib.suppress(OSError):
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return EXIT_OK
    except ImportError as e:
        if show_traceback:
            traceback.print_exc()
        return _fail(f"a required package is missing: {e} (pip install 'llmscan[runtime]')", EXIT_UNAVAILABLE)
    except MemoryError:
        return _fail("out of memory", EXIT_INTERNAL)
    except Exception as e:
        if show_traceback:
            traceback.print_exc()
        return _fail(f"internal error: {type(e).__name__}: {e} (re-run with --traceback, and please report it)",
                     EXIT_INTERNAL)
