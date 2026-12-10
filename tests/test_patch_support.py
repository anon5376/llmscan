"""Operations used by the patch tests (registered on import; also imported by the killed child process)."""

import fnmatch
import os
import tempfile
import time

# apply_edit appends to the local history; keep that out of the user's home directory.
os.environ.setdefault("LLMSCAN_HOME", tempfile.mkdtemp(prefix="llmscan-test-home-"))

from llmscan import ops, patch
from llmscan.ops import Param


@ops.operation(
    "testpatch.slow", "Scale matching tensors slowly, logging each computed tensor.",
    [Param("model", "path", required=True), Param("out", "path"), Param("pattern", "str", default="*"),
     Param("factor", "float", default=2.0), Param("delay", "float", default=0.0), Param("log", "path"),
     Param("dry_run", "bool", default=False)],
    writes=True,
)
def slow(job, p):
    def edit(name, info, ckpt):
        if not fnmatch.fnmatchcase(name, p["pattern"]):
            return None
        if p["log"]:
            with open(p["log"], "a") as f:
                f.write(name + "\n")
        time.sleep(p["delay"])
        return ckpt.to_float32(name) * p["factor"]

    return patch.apply_edit(p["model"], p["out"], edit, patch.recipe_for("testpatch.slow", p), p["dry_run"], job)


@ops.operation(
    "testpatch.add", "Add a constant to matching tensors.",
    [Param("model", "path", required=True), Param("out", "path"), Param("pattern", "str", default="*"),
     Param("value", "float", default=1.0), Param("dry_run", "bool", default=False)],
    writes=True,
)
def add(job, p):
    def edit(name, info, ckpt):
        return ckpt.to_float32(name) + p["value"] if fnmatch.fnmatchcase(name, p["pattern"]) else None

    return patch.apply_edit(p["model"], p["out"], edit, patch.recipe_for("testpatch.add", p), p["dry_run"], job)
