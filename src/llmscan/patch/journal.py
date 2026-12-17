"""Crash-safe state for one write: a lock, a journal and a cache of finished tensors.

While `apply_edit` builds `OUT`, a sibling directory `OUT.llmscan-job/` holds:

    lock           held (flock / msvcrt) by the writing process; the OS drops it when the process dies
    journal.json   source, output, recipe, source fingerprint, where the cache is
    index.jsonl    one line per tensor the edit has finished (appended after its bytes are on disk)
    cache/         the edited tensors' encoded bytes, one file each
    build/         the partial output; `OUT` itself appears only by a final rename

A killed process therefore leaves `OUT` absent and this directory behind. `recover` lists such
directories, removes them, or re-runs the recorded operation, which reuses every cached tensor.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

from llmscan import __version__, ops
from llmscan.patch.hashing import JOB_SUFFIX


def job_dir(out: Path) -> Path:
    return out.with_name(out.name + JOB_SUFFIX)


def _try_lock(fd: int) -> bool:
    try:
        import fcntl
    except ImportError:  # Windows
        import msvcrt
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def replayable(recipe: dict) -> bool:
    return isinstance(recipe, dict) and isinstance(recipe.get("op"), str) and isinstance(recipe.get("params"), dict)


class State:
    def __init__(self, out: Path):
        self.out = out
        self.dir = job_dir(out)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._fd = os.open(self.dir / "lock", os.O_RDWR | os.O_CREAT, 0o600)
        if not _try_lock(self._fd):
            os.close(self._fd)
            raise ops.OperationError(f"another llmscan process is writing {out}")
        self.cache = self.dir / "cache"
        self.index: dict[str, dict] = {}
        self.reused = 0
        self.resumable = False
        self._log = None

    @property
    def build(self) -> Path:
        return self.dir / "build"

    def begin(self, source: Path, recipe: dict, fingerprint: list, workdir: Path | None, resumable: bool) -> None:
        """Adopt a dead run's cache when it was the same operation on the same source; else start clean."""
        key = {"llmscan": __version__, "source": str(source.resolve()), "recipe": recipe, "fingerprint": fingerprint}
        old = read_journal(self.dir)
        self.resumable = resumable and replayable(recipe)
        if old and self.resumable and old.get("key") == key and Path(old.get("cache", "")).is_dir():
            self.cache = Path(old["cache"])
            self.index = read_index(self.dir)
        else:
            if old and old.get("cache"):
                shutil.rmtree(old["cache"], ignore_errors=True)
            for name in ("cache", "index.jsonl", "journal.json"):
                _remove(self.dir / name)
            if workdir is not None and self.resumable:
                self.cache = Path(workdir) / ("patch-cache-" + hashlib.sha256(str(self.out.resolve()).encode()).hexdigest()[:12])
        _remove(self.build)
        self.build.mkdir()
        if self.resumable:
            self.cache.mkdir(parents=True, exist_ok=True)
        journal = {"version": 1, "pid": os.getpid(), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "source": str(source.resolve()), "output": str(self.out.resolve()), "recipe": recipe,
                   "cache": str(self.cache.resolve()), "key": key, "resumable": replayable(recipe)}
        tmp = self.dir / "journal.json.tmp"
        tmp.write_text(json.dumps(journal, indent=2), encoding="utf-8")
        os.replace(tmp, self.dir / "journal.json")
        if self.resumable:
            self._log = open(self.dir / "index.jsonl", "a", encoding="utf-8")

    def cached(self, name: str) -> dict | None:
        return self.index.get(name)

    def blob(self, name: str) -> Path:
        return self.cache / (hashlib.sha256(name.encode()).hexdigest()[:24] + ".bin")

    def load(self, name: str) -> bytes | None:
        """A cached tensor's bytes, or None if the file is missing or does not match its recorded hash."""
        rec = self.index[name]
        try:
            data = self.blob(name).read_bytes()
        except OSError:
            return None
        if hashlib.sha256(data).hexdigest() != rec.get("sha256"):
            return None
        return data

    def store(self, name: str, data: bytes | None) -> None:
        if not self.resumable:
            return
        rec: dict = {"name": name, "none": data is None}
        if data is not None:
            tmp = self.blob(name).with_suffix(".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, self.blob(name))
            rec["sha256"] = hashlib.sha256(data).hexdigest()
        self._log.write(json.dumps(rec) + "\n")
        self._log.flush()

    def release(self, keep: bool) -> None:
        if self._log is not None:
            self._log.close()
            self._log = None
        if not keep:
            if self.cache != self.dir / "cache":
                shutil.rmtree(self.cache, ignore_errors=True)
            for item in list(self.dir.iterdir()):
                if item.name != "lock":
                    _remove(item)
        else:
            _remove(self.build)
        with contextlib.suppress(OSError):
            os.close(self._fd)
        if not keep:
            _remove(self.dir)


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    else:
        with contextlib.suppress(OSError):
            path.unlink()


def read_journal(directory: Path) -> dict | None:
    try:
        return json.loads((directory / "journal.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_index(directory: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    try:
        lines = (directory / "index.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for line in lines:
        try:
            rec = json.loads(line)
            out[rec["name"]] = rec
        except (ValueError, KeyError, TypeError):
            break  # a torn last line from the kill
    return out


def _size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.is_dir() else 0


def find(path: Path) -> list[Path]:
    path = Path(os.path.abspath(path))  # "." and "dir/" have no name to derive a job directory from
    if path.name.endswith(JOB_SUFFIX) and path.is_dir():
        return [path]
    if job_dir(path).is_dir():
        return [job_dir(path)]
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.is_dir() and p.name.endswith(JOB_SUFFIX))
    return []


def describe(directory: Path) -> dict:
    journal = read_journal(directory) or {}
    fd = os.open(directory / "lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        running = not _try_lock(fd)
    finally:
        os.close(fd)  # closing drops the probe lock
    index = read_index(directory)
    recipe = journal.get("recipe") or {}
    cache = Path(journal["cache"]) if journal.get("cache") else directory / "cache"
    return {
        "job": str(directory), "status": "running" if running else "interrupted",
        "output": journal.get("output") or str(directory.with_name(directory.name[:-len(JOB_SUFFIX)])),
        "source": journal.get("source"), "started": journal.get("started"), "pid": journal.get("pid"),
        "operation": recipe.get("op") if isinstance(recipe, dict) else None,
        "resumable": bool(journal.get("resumable")) and replayable(recipe),
        "tensors_finished": sum(1 for r in index.values() if not r.get("none")),
        "tensors_decided": len(index),
        "bytes_on_disk": _size(directory) + (_size(cache) if cache.parent != directory else 0),
    }


def recover(path: str | Path, action: str = "list", job: ops.Job | None = None) -> dict:
    """List, clean up or resume interrupted writes at `path` (an output path, or a directory to scan).

    `clean` deletes the partial output, cache and journal of every interrupted job; nothing else.
    `resume` re-runs the recorded operation with its recorded parameters; tensors the dead process
    had finished are read from the cache instead of being recomputed. Jobs whose process is still
    alive are reported as `running` and never touched. Peak memory: that of the resumed operation.
    """
    jobs = [describe(d) for d in find(Path(path))]
    results = []
    for info in jobs:
        if action == "list" or info["status"] == "running":
            results.append(info)
            continue
        directory = Path(info["job"])
        if action == "clean":
            journal = read_journal(directory) or {}
            if journal.get("cache"):
                shutil.rmtree(journal["cache"], ignore_errors=True)
            shutil.rmtree(directory, ignore_errors=True)
            results.append({**info, "status": "cleaned"})
        elif action == "resume":
            if not info["resumable"]:
                results.append({**info, "status": "not_resumable",
                                "reason": "the interrupted call did not record a replayable operation; clean it and run it again"})
                continue
            recipe = read_journal(directory)["recipe"]
            result = ops.run(recipe["op"], recipe["params"], job)
            results.append({**info, "status": "resumed", "result": result})
        else:
            raise ops.OperationError(f"action: must be one of list, clean, resume (got {action!r})")
    return {"path": str(path), "action": action, "jobs": results}
