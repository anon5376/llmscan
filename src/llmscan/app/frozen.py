"""Entry point of a packaged (PyInstaller) build: one executable that is the app, the CLI and a worker.

    llmscan                      the desktop app (what a launcher icon starts)
    llmscan <command> ...        the full CLI, including `jobs worker DIR` (how `llmscan.jobs` re-enters)
    llmscan -m llmscan.x ...     \
    llmscan [-I -S -B] FILE ...   } what `sys.executable` is asked to do elsewhere in llmscan (the eval
    llmscan [-I -S -B] -c CODE   /  probe and sandbox): a frozen build has no separate interpreter

Interpreter flags are accepted and ignored: a frozen interpreter already ignores the user's
environment and site directory.
"""

from __future__ import annotations

import atexit
import contextlib
import os
import runpy
import sys

PYTHON_FLAGS = {"-I", "-S", "-B", "-E", "-s", "-u", "-P"}
PYTHON_FLAGS_WITH_VALUE = {"-X", "-W"}


def python_reentry(argv: list[str]) -> tuple[str, str, list[str]] | None:
    """`(kind, target, rest)` if `argv` is a Python command line (`-m MOD`, `-c CODE` or `[flags] FILE`), else None."""
    i = 0
    while i < len(argv):
        if argv[i] in PYTHON_FLAGS:
            i += 1
        elif argv[i] in PYTHON_FLAGS_WITH_VALUE:
            i += 2
        else:
            break
    if i < len(argv) - 1 and argv[i] in ("-m", "-c"):
        return ("module" if argv[i] == "-m" else "code"), argv[i + 1], argv[i + 2:]
    if 0 < i < len(argv) and not argv[i].startswith("-"):
        return "file", argv[i], argv[i + 1:]
    return None


def run_python(kind: str, target: str, rest: list[str]) -> int:
    if kind != "module":
        # A program gets what a fresh interpreter has: no exit handlers of this bundle's start-up
        # (PyInstaller's hooks register some), which would run under the program's own restrictions.
        atexit._run_exitfuncs()
    try:
        if kind == "module":
            sys.argv = [target, *rest]
            runpy.run_module(target, run_name="__main__", alter_sys=True)
        elif kind == "code":
            sys.argv = ["-c", *rest]
            exec(compile(target, "<string>", "exec"), {"__name__": "__main__", "__builtins__": __builtins__})
        else:
            sys.argv = [target, *rest]
            runpy.run_path(target, run_name="__main__")
    except SystemExit as e:
        if e.code is None or isinstance(e.code, int):
            return e.code or 0
        print(e.code, file=sys.stderr)
        return 1
    return 0


@contextlib.contextmanager
def system_library_path():
    """Inside the block, child processes get the library path the user had, not the bundle's.

    PyInstaller's bootloader points `LD_LIBRARY_PATH` at the bundle and keeps the old value in
    `LD_LIBRARY_PATH_ORIG`. A browser or `xdg-open` started with the bundle's libraries can fail to
    start. This process is unaffected: the dynamic loader read the variable when it started.
    """
    if not getattr(sys, "frozen", False) or "LD_LIBRARY_PATH" not in os.environ:
        yield
        return
    bundled, original = os.environ["LD_LIBRARY_PATH"], os.environ.get("LD_LIBRARY_PATH_ORIG")
    if original:
        os.environ["LD_LIBRARY_PATH"] = original
    else:
        del os.environ["LD_LIBRARY_PATH"]
    try:
        yield
    finally:
        os.environ["LD_LIBRARY_PATH"] = bundled


def main(argv: list[str] | None = None) -> int:
    import multiprocessing

    multiprocessing.freeze_support()  # a child of multiprocessing re-enters this executable too
    argv = sys.argv[1:] if argv is None else list(argv)
    python = python_reentry(argv)
    if python is not None:
        return run_python(*python)
    from llmscan.cli import main as cli_main

    return cli_main(argv or ["app"])


if __name__ == "__main__":
    sys.exit(main())
