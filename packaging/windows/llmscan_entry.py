"""Entry point of the frozen Windows executables (`llmscan.exe` and `llmscan-app.exe`).

Both executables dispatch the whole llmscan command line, because llmscan starts child processes
by re-running `sys.executable`, which in a frozen build is this program:

    <exe> jobs worker DIR            the job worker (`llmscan.jobs.worker_command`)
    <exe> -m llmscan.eval.probe ...  the evaluation speed probe
    <exe> -I -S -B program.py        the evaluation code sandbox
    <exe> -I -S -B -c CODE           the sandbox's isolation probe
    <exe> --multiprocessing-fork ... multiprocessing children (handled by `freeze_support`)

`llmscan-app.exe` has no console and opens the desktop app when started without arguments.
"""

from __future__ import annotations

import multiprocessing
import os
import runpy
import sys

PYTHON_FLAGS = {"-I", "-S", "-B", "-E", "-s", "-u"}  # interpreter options llmscan passes; no llmscan command uses them


def fix_streams() -> None:
    """A windowed executable has no stdout/stderr; give `print` somewhere to write."""
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))
    if sys.stdin is None:
        sys.stdin = open(os.devnull, encoding="utf-8")


def python_command(args: list[str]) -> int | None:
    """Run `args` as a Python command line (`[-I -S -B] -m MODULE ... | -c CODE ... | SCRIPT ...`).

    Returns None when `args` is not one, so the caller dispatches it as an llmscan command.
    """
    rest = list(args)
    flagged = False
    while rest and rest[0] in PYTHON_FLAGS:
        rest.pop(0)
        flagged = True
    if len(rest) >= 2 and rest[0] == "-m":
        sys.argv = rest[1:]
        runpy.run_module(rest[1], run_name="__main__", alter_sys=True)
        return 0
    if len(rest) >= 2 and rest[0] == "-c":
        sys.argv = ["-c", *rest[2:]]
        exec(compile(rest[1], "<string>", "exec"), {"__name__": "__main__", "__builtins__": __builtins__})
        return 0
    if flagged and rest and rest[0].endswith(".py"):
        sys.argv = rest
        sys.path.insert(0, os.path.dirname(os.path.abspath(rest[0])))
        runpy.run_path(rest[0], run_name="__main__")
        return 0
    return None


def is_app_executable(executable: str) -> bool:
    return os.path.basename(executable).lower().startswith("llmscan-app")


def main(args: list[str] | None = None, executable: str | None = None) -> int:
    fix_streams()
    args = sys.argv[1:] if args is None else args
    code = python_command(args)
    if code is not None:
        return code
    if not args and is_app_executable(executable or sys.executable):
        args = ["app"]
    from llmscan.cli import main as cli_main

    return cli_main(args) or 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
