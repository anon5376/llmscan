"""A local, append-only history of modifications and experiments. No network, no service.

One JSON object per line in `$LLMSCAN_HOME/history.jsonl` (default `~/.llmscan/history.jsonl`).
`apply_edit` appends a `modification` event for every export, rollbacks append `rollback`, and
`history.record` appends an `experiment` (any parameters and results a user or an evaluation
wants to keep against a checkpoint). Checkpoints are identified by the SHA-256 of their weight
files, so lineage survives moving or renaming a model. Set `LLMSCAN_HISTORY=off` to record nothing.
Peak memory: the history file is read line by line; listing keeps only the matching events.
"""

from __future__ import annotations

import json
import os
import secrets
import time
from pathlib import Path
from typing import Iterator

from llmscan import __version__, ops


def store_path(store: str | Path | None = None) -> Path:
    if store:
        p = Path(store)
        return p / "history.jsonl" if p.is_dir() or p.suffix != ".jsonl" else p
    return Path(os.environ.get("LLMSCAN_HOME") or Path.home() / ".llmscan") / "history.jsonl"


def enabled() -> bool:
    return os.environ.get("LLMSCAN_HISTORY", "").lower() not in ("0", "off", "false", "no")


def append(event: dict, store: str | Path | None = None) -> str | None:
    """Append one event; return its id. A single O_APPEND write, so concurrent writers interleave whole lines."""
    if store is None and not enabled():
        return None
    now = time.gmtime()
    record = {"id": time.strftime("%Y%m%dT%H%M%S", now) + "-" + secrets.token_hex(4),
              "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", now), "llmscan": __version__, **event}
    path = store_path(store)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = (json.dumps(record, separators=(",", ":"), default=str) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)
    return record["id"]


def events(store: str | Path | None = None) -> Iterator[dict]:
    try:
        f = open(store_path(store), encoding="utf-8")
    except OSError:
        return
    with f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                continue  # a torn line from a crash; every other event stays readable
            if isinstance(rec, dict) and "id" in rec:
                yield rec


def _ids(rec: dict) -> set:
    return {rec.get(k) for k in ("source_id", "output_id", "model_id")} - {None}


def _paths(rec: dict) -> set:
    return {rec.get(k) for k in ("source", "output", "model")} - {None}


def find(store=None, kind: str | None = None, model: str | None = None, model_id: str | None = None,
         text: str | None = None, limit: int | None = None) -> list[dict]:
    """Newest first. `model` matches a recorded path; `model_id` a weights id; `text` any substring."""
    resolved = str(Path(model).resolve()) if model else None
    out = []
    for rec in events(store):
        if kind and rec.get("kind") != kind:
            continue
        if resolved and resolved not in _paths(rec) and model not in _paths(rec):
            continue
        if model_id and model_id not in _ids(rec):
            continue
        if text and text.lower() not in json.dumps(rec).lower():
            continue
        out.append(rec)
    out.reverse()
    return out[:limit] if limit else out


def get(event_id: str, store=None) -> dict:
    matches = [r for r in events(store) if r["id"] == event_id or r["id"].startswith(event_id)]
    if not matches:
        raise ops.OperationError(f"no history event {event_id!r} in {store_path(store)}")
    if len({r["id"] for r in matches}) > 1:
        raise ops.OperationError(f"{event_id!r} matches {len(matches)} events; give more of the id")
    return matches[-1]


def lineage(model_id: str, store=None) -> dict:
    """Walk modification events back from `model_id` to a checkpoint no recorded step produced.

    Returns the steps oldest first and the experiments recorded against each checkpoint on the way.
    """
    produced: dict[str, dict] = {}
    experiments: dict[str, list] = {}
    for rec in events(store):
        if rec.get("kind") == "modification" and rec.get("output_id"):
            produced[rec["output_id"]] = rec
        elif rec.get("kind") == "experiment" and rec.get("model_id"):
            experiments.setdefault(rec["model_id"], []).append(rec)
    steps, seen, current = [], set(), model_id
    while current in produced and current not in seen:
        seen.add(current)
        steps.append(produced[current])
        current = produced[current].get("source_id")
    steps.reverse()
    chain = [current] + [s["output_id"] for s in steps]
    return {"model_id": model_id, "root_id": current, "steps": steps,
            "experiments": {i: experiments[i] for i in chain if i in experiments}}
