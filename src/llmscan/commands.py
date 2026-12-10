"""`llmscan <command>`: the CLI view of the operation registry.

    llmscan ops                              list every operation
    llmscan ops inspect.summary              show one operation's parameters
    llmscan run inspect.summary model=PATH   run it; the result is JSON on stdout
    llmscan app                              open the desktop app (local only)

`llmscan --base ... --suspect ...` (no command) remains the original scan.
"""

from __future__ import annotations

import json
import sys

from llmscan import ops

USAGE = "usage: llmscan ops [NAME] | llmscan run NAME [key=value ...] [--params FILE.json] | llmscan app"


def _params(op: ops.Operation, words: list[str]) -> dict:
    values: dict = {}
    it = iter(words)
    for word in it:
        if word == "--params":
            path = next(it, None)
            if path is None:
                raise ops.OperationError("--params needs a JSON file")
            with open(path, encoding="utf-8") as f:
                values.update(json.load(f))
        elif "=" in word:
            key, text = word.split("=", 1)
            kind = next((p.type for p in op.params if p.name == key), "str")
            values[key] = json.loads(text) if kind == "json" else text
        else:
            raise ops.OperationError(f"expected key=value, got {word!r}")
    return values


def main(argv: list[str]) -> int:
    command, rest = argv[0], argv[1:]
    if command == "app":
        from llmscan.app import main as app_main

        return app_main(rest)
    try:
        if command == "ops" and not rest:
            for op in ops.all_operations():
                flag = " [experimental]" if op.experimental else ""
                print(f"{op.name:32} {op.summary}{flag}")
            for module, why in ops.unavailable().items():
                print(f"unavailable: {module} ({why})", file=sys.stderr)
            return 0
        if command == "ops" and len(rest) == 1:
            print(json.dumps(ops.get(rest[0]).describe(), indent=2))
            return 0
        if command == "run" and rest:
            op = ops.get(rest[0])
            progress = lambda fraction, message: print(f"{fraction:6.1%} {message}", file=sys.stderr)
            result = ops.run(op.name, _params(op, rest[1:]), ops.Job(progress=progress))
            print(json.dumps(result, indent=2, default=str))
            return 0
    except ops.OperationError as e:
        print(f"llmscan: {e}", file=sys.stderr)
        return 1
    except (ops.Cancelled, KeyboardInterrupt):
        print("llmscan: cancelled", file=sys.stderr)
        return 130
    print(USAGE, file=sys.stderr)
    return 2
