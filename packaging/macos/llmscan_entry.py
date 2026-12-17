"""Entry point of the frozen macOS application.

One executable serves three callers:

- Finder (no arguments, or only the `-psn_...` argument old launchers add): open the desktop app.
- A terminal or the job runner (`llmscan <command> ...`, including `jobs worker DIR`): the full CLI.
- llmscan's own subprocesses that expect a Python interpreter at `sys.executable`
  (`-m module args...`, `[-I -S -B ...] script.py` and `-c code`): run them in this interpreter.
"""

import multiprocessing
import os
import runpy
import sys

PYTHON_FLAGS = {"-I", "-S", "-B", "-E", "-s", "-u"}


def as_python(argv: list[str]) -> int | None:
    """Emulate `python -m module ...`, `python script.py ...` and `python -c code`; None if argv is not one."""
    rest = list(argv)
    while rest and rest[0] in PYTHON_FLAGS:
        rest.pop(0)
    if len(rest) >= 2 and rest[0] == "-m":
        sys.argv = [rest[1]] + rest[2:]
        runpy.run_module(rest[1], run_name="__main__", alter_sys=True)
        return 0
    if len(rest) >= 2 and rest[0] == "-c":
        sys.argv = ["-c"] + rest[2:]
        exec(compile(rest[1], "<string>", "exec"), {"__name__": "__main__"})
        return 0
    if rest and rest[0].endswith(".py") and os.path.isfile(rest[0]):
        sys.argv = rest
        runpy.run_path(rest[0], run_name="__main__")
        return 0
    return None


def main() -> int:
    multiprocessing.freeze_support()
    argv = [a for a in sys.argv[1:] if not a.startswith("-psn_")]
    if not argv:
        from llmscan.app.cli import main as app_main

        return app_main([])
    code = as_python(argv)
    if code is not None:
        return code
    from llmscan.cli import main as cli_main

    return cli_main(argv)


if __name__ == "__main__":
    sys.exit(main())
