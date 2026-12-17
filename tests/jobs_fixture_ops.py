"""Operations used by the job and CLI tests; loaded into workers through LLMSCAN_PLUGINS."""

from __future__ import annotations

import os
import random
import time
from pathlib import Path

import numpy as np

from llmscan import ops


@ops.operation("testjobs.slow", "Report progress slowly.",
               [ops.Param("steps", "int", default=5, minimum=1), ops.Param("delay", "float", default=0.0)])
def slow(job, p):
    for i in range(p["steps"]):
        time.sleep(p["delay"])
        job.report((i + 1) / p["steps"], f"step {i + 1}")
    return {"steps": p["steps"]}


@ops.operation("testjobs.crash", "Die on the first attempt, finish on the next.", [], resumable=True)
def crash(job, p):
    marker = Path(job.workdir) / "half-done"
    if not marker.exists():
        marker.write_text("1")
        os._exit(9)
    return {"resumed": True}


@ops.operation("testjobs.random", "Draw from the global generators.", [])
def draw(job, p):
    return {"python": random.random(), "numpy": float(np.random.rand()), "set": list({"a", "b", "c", "d", "e"})}


@ops.operation("testjobs.fail", "Refuse.", [])
def fail(job, p):
    raise ops.OperationError("refused on purpose")


@ops.operation("testjobs.bug", "Raise an unexpected error.", [])
def bug(job, p):
    raise RuntimeError("a bug")


@ops.operation("testjobs.write", "Write a file.",
               [ops.Param("output", "path", required=True), ops.Param("text", "str", default="hello"),
                ops.Param("dry_run", "bool", default=False), ops.Param("json", "str", default="x")], writes=True)
def write(job, p):
    if not p["dry_run"]:
        Path(p["output"]).write_text(p["text"])
    return {"output": p["output"], "written": not p["dry_run"], "json": p["json"]}


@ops.operation("testjobs.needs", "Needs a package nobody has.", [], requires=("llmscan_no_such_package",))
def needs(job, p):
    return {}
