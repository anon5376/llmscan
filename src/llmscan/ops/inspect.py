"""Read-only facts about one checkpoint: files, metadata, architecture, breakdowns, statistics.

Every operation here needs only numpy and reads through the memory-mapped checkpoint readers.
Header-only operations (`summary`, `metadata`, `architecture`, `breakdown`) never touch tensor
data, so their memory is the tensor index (a few hundred bytes per tensor). `stats` and `tensor`
stream values in blocks of `BLOCK` elements; their peak is a few float64 blocks per worker
(about 40 MiB each), whatever the size of the tensor or the model.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import re
import struct
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from llmscan import names, ops
from llmscan.checkpoint import open_checkpoint
from llmscan.safetensors_io import FLOAT_DTYPES, Checkpoint, CheckpointError, TensorInfo

BLOCK = 1 << 20  # elements decoded at a time: 8 MiB as float64
BASELINE_BYTES = 64 << 20  # Python + numpy before any tensor is read
INT_DTYPES = {"I64": "<i8", "I32": "<i4", "I16": "<i2", "I8": "i1", "U64": "<u8", "U32": "<u4", "U16": "<u2",
              "U8": "u1", "BOOL": "u1"}
ALL_FORMATS = ops.FORMATS
MODEL = ops.Param("model", "path", "model directory, .safetensors or .gguf file, or a cached Hugging Face id",
                  required=True)

CONFIG_KEYS = ("model_type", "architectures", "hidden_size", "num_hidden_layers", "num_attention_heads",
               "num_key_value_heads", "intermediate_size", "vocab_size", "max_position_embeddings", "torch_dtype",
               "tie_word_embeddings", "hidden_act", "rope_theta", "sliding_window", "num_experts", "quantization_config")
GGUF_KEYS = {"block_count": "num_hidden_layers", "embedding_length": "hidden_size",
             "feed_forward_length": "intermediate_size", "attention.head_count": "num_attention_heads",
             "attention.head_count_kv": "num_key_value_heads", "context_length": "max_position_embeddings",
             "vocab_size": "vocab_size"}
COMPONENTS = (  # first match wins; applied to the lower-cased tensor name
    ("buffer", re.compile(r"attention\.bias$|attn\.bias$|masked_bias|inv_freq|position_ids")),
    ("embedding", re.compile(r"embed_tokens|token_embd|\bwte\b|\bwpe\b|embed_in|position_embd|embeddings?\.")),
    ("head", re.compile(r"lm_head|embed_out|^output\.|\bscore\b|classifier")),
    ("norm", re.compile(r"norm|\bln_?\w*\b|layernorm")),
    ("attention", re.compile(r"attn|attention|q_proj|k_proj|v_proj|o_proj")),
    ("mlp", re.compile(r"mlp|ffn|feed_forward|\bfc\w*\b|intermediate|gate_proj|up_proj|down_proj|dense")),
)


def _open(path: str) -> Checkpoint:
    try:
        target = Path(path).expanduser()
        if not target.exists():
            from llmscan.cli import resolve_model

            try:
                target = resolve_model(path)
            except SystemExit as e:
                raise ops.OperationError(str(e).removeprefix("llmscan: ")) from None
        return open_checkpoint(target)
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None


def format_of(ckpt: Checkpoint) -> str:
    """One of `ops.FORMATS`."""
    if hasattr(ckpt, "metadata"):
        quantized = any(t.dtype not in FLOAT_DTYPES for t in ckpt.tensors.values())
        return "gguf-quantized" if quantized else "gguf"
    if ckpt.path.is_dir() and (ckpt.path / "config.json").is_file():
        return "hf-dir"
    return "safetensors-sharded" if len(ckpt.files) > 1 else "safetensors"


def component_of(name: str) -> str:
    lower = name.lower()
    return next((label for label, pattern in COMPONENTS if pattern.search(lower)), "other")


def _base(ckpt: Checkpoint) -> dict:
    infos = list(ckpt.tensors.values())
    return {
        "path": str(ckpt.path), "format": format_of(ckpt), "files": [f.name for f in ckpt.files],
        "tensors": len(infos), "parameters": sum(t.numel for t in infos), "bytes": sum(t.nbytes for t in infos),
    }


def _header_estimate(p: dict) -> dict:
    return {"peak_memory_bytes": BASELINE_BYTES, "seconds": 1.0,
            "notes": ["reads headers only; memory grows with the number of tensors, not their size"]}


@ops.operation(
    "inspect.summary",
    "List a checkpoint's files, tensor count, parameter count and dtypes.",
    [MODEL, ops.Param("tensors", "bool", "include one row per tensor", default=False, advanced=True)],
    formats=ALL_FORMATS, estimate=_header_estimate,
)
def summary(job: ops.Job, p: dict) -> dict:
    """Header-only. Peak memory: the tensor index."""
    with _open(p["model"]) as ckpt:
        infos = list(ckpt.tensors.values())
        out = {
            "path": str(ckpt.path),
            "files": [f.name for f in ckpt.files],
            "tensors": len(infos),
            "parameters": sum(t.numel for t in infos),
            "bytes": sum(t.nbytes for t in infos),
            "dtypes": dict(sorted(Counter(t.dtype for t in infos).items())),
            "ignored": dict(ckpt.ignored),
            "format": format_of(ckpt),
        }
        if p["tensors"]:
            out["tensor_list"] = [{"name": t.name, "dtype": t.dtype, "shape": list(t.shape)} for t in infos]
    return out


def _shorten(value: Any, full: bool, limit: int = 400, items: int = 8) -> Any:
    """Keep metadata readable: long arrays and strings are summarised unless `full`."""
    if full:
        return value
    if isinstance(value, str) and len(value) > limit:
        return {"type": "string", "length": len(value), "head": value[:limit]}
    if isinstance(value, (list, tuple)) and len(value) > items:
        return {"type": "array", "length": len(value), "head": [_shorten(v, full, limit, items) for v in value[:items]]}
    if isinstance(value, (list, tuple)):
        return [_shorten(v, full, limit, items) for v in value]
    if isinstance(value, dict):
        if len(value) > 64:
            keys = list(value)
            return {"type": "object", "length": len(keys),
                    "head": {k: _shorten(value[k], full, limit, items) for k in keys[:items]}}
        return {k: _shorten(v, full, limit, items) for k, v in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, bytes):
        return {"type": "bytes", "length": len(value)}
    return value


def _safetensors_metadata(file: Path) -> dict:
    with file.open("rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    meta = header.get("__metadata__")
    return meta if isinstance(meta, dict) else {}


def _json_file(path: Path) -> Any:
    try:
        if path.stat().st_size > 64 << 20:
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@ops.operation(
    "inspect.metadata",
    "Show everything stored beside the weights: header metadata, GGUF key/values, config files.",
    [MODEL,
     ops.Param("full", "bool", "do not shorten long arrays and strings (tokenizer vocabularies, chat templates)",
               default=False, advanced=True)],
    formats=ALL_FORMATS, estimate=_header_estimate,
)
def metadata(job: ops.Job, p: dict) -> dict:
    """Header-only. Reports the safetensors `__metadata__` block of every shard, every GGUF
    key/value, the JSON configuration files of a Hugging Face directory, and the name and size of
    every other file in it. Peak memory: the headers and the JSON files (files over 64 MiB are
    listed, not parsed)."""
    full = p["full"]
    with _open(p["model"]) as ckpt:
        out = _base(ckpt)
        if hasattr(ckpt, "metadata"):
            out["gguf"] = {k: _shorten(v, full) for k, v in ckpt.metadata.items()}
        else:
            out["safetensors"] = {f.name: _shorten(_safetensors_metadata(f), full) for f in ckpt.files}
        directory = ckpt.path if ckpt.path.is_dir() else None
        if directory is not None:
            weights = {f.name for f in ckpt.files}
            out["config_files"] = {}
            out["other_files"] = []
            for file in sorted(directory.iterdir()):
                if not file.is_file() or file.name in weights:
                    continue
                parsed = _json_file(file) if file.suffix == ".json" and file.name != "tokenizer.json" else None
                if parsed is not None:
                    out["config_files"][file.name] = _shorten(parsed, full)
                else:
                    out["other_files"].append({"name": file.name, "bytes": file.stat().st_size})
    return out


def _stacks(ckpt: Checkpoint) -> dict[str, dict[int, list[TensorInfo]]]:
    stacks: dict[str, dict[int, list[TensorInfo]]] = {}
    for t in ckpt.tensors.values():
        layer = names.layer_of(t.name)
        if layer is not None:
            stacks.setdefault(names.stack_of(t.name), {}).setdefault(layer, []).append(t)
    return stacks


def _declared(ckpt: Checkpoint) -> tuple[str | None, dict]:
    """(source, fields) the checkpoint states about itself: config.json or GGUF metadata."""
    if hasattr(ckpt, "metadata"):
        meta = ckpt.metadata
        arch = meta.get("general.architecture")
        fields: dict[str, Any] = {"model_type": arch, "name": meta.get("general.name"),
                                  "file_type": meta.get("general.file_type"),
                                  "quantization_version": meta.get("general.quantization_version"),
                                  "tokenizer": meta.get("tokenizer.ggml.model")}
        for key, label in GGUF_KEYS.items():
            if f"{arch}.{key}" in meta:
                fields[label] = meta[f"{arch}.{key}"]
        tokens = meta.get("tokenizer.ggml.tokens")
        if isinstance(tokens, list) and "vocab_size" not in fields:
            fields["vocab_size"] = len(tokens)
        return "gguf metadata", {k: v for k, v in fields.items() if v is not None}
    config = _json_file((ckpt.path if ckpt.path.is_dir() else ckpt.path.parent) / "config.json")
    if isinstance(config, dict):
        return "config.json", {k: config[k] for k in CONFIG_KEYS if k in config}
    return None, {}


@ops.operation(
    "inspect.architecture",
    "Summarise the architecture: what the checkpoint declares and what its tensors show.",
    [MODEL],
    formats=ALL_FORMATS, estimate=_header_estimate,
)
def architecture(job: ops.Job, p: dict) -> dict:
    """Header-only. `declared` is read from `config.json` or the GGUF metadata. `derived` is
    measured from tensor names and shapes alone, so it works for a bare `.safetensors` file:
    layer stacks and their depth, the tensors of one block, embedding and vocabulary size, and
    parameters per component (embedding, attention, mlp, norm, head, buffer, other; assigned by name
    patterns, so unusual naming lands in `other`). `disagreements` lists declared fields that
    the tensors contradict. Peak memory: the tensor index."""
    with _open(p["model"]) as ckpt:
        out = _base(ckpt)
        source, declared = _declared(ckpt)
        out["declared_source"], out["declared"] = source, declared
        stacks = _stacks(ckpt)
        derived: dict[str, Any] = {"stacks": []}
        for prefix, layers in sorted(stacks.items(), key=lambda kv: -len(kv[1])):
            first = layers[min(layers)]
            signature = lambda ts: sorted((names.kind_of(t.name), t.shape) for t in ts)
            uniform = all(signature(ts) == signature(first) for ts in layers.values())
            derived["stacks"].append({
                "prefix": prefix.rstrip("."), "layers": len(layers),
                "contiguous": sorted(layers) == list(range(len(layers))),
                "uniform": uniform, "parameters": sum(t.numel for ts in layers.values() for t in ts),
                "block": [{"kind": names.kind_of(t.name), "shape": list(t.shape), "dtype": t.dtype} for t in first],
            })
        embeddings = [t for t in ckpt.tensors.values() if len(t.shape) == 2
                      and (names.kind_of(t.name) in names.EMBEDDINGS or component_of(t.name) == "embedding")]
        if embeddings:
            token = max(embeddings, key=lambda t: t.shape[0])
            derived.update(vocab_size=token.shape[0], hidden_size=token.shape[1], embedding=token.name)
        heads = [t.name for t in ckpt.tensors.values() if component_of(t.name) == "head" and len(t.shape) == 2]
        derived["output_head"] = heads[0] if heads else None
        derived["tied_embeddings"] = bool(ckpt.ignored) or (bool(embeddings) and not heads)
        main = derived["stacks"][0] if derived["stacks"] else None
        if main:
            derived["num_hidden_layers"] = main["layers"]
            wide = [b["shape"] for b in main["block"] if len(b["shape"]) == 2 and "hidden_size" in derived
                    and b["shape"][1] == derived["hidden_size"] and b["shape"][0] > derived["hidden_size"]]
            if wide:
                derived["intermediate_size"] = max(s[0] for s in wide)
        components = Counter()
        for t in ckpt.tensors.values():
            components[component_of(t.name)] += t.numel
        derived["component_parameters"] = dict(components.most_common())
        derived["dtypes"] = dict(sorted(Counter(t.dtype for t in ckpt.tensors.values()).items()))
        out["derived"] = derived
        out["disagreements"] = [
            {"field": key, "declared": declared[key], "derived": derived[key]}
            for key in ("num_hidden_layers", "hidden_size", "vocab_size", "intermediate_size")
            if key in declared and key in derived and declared[key] != derived[key]]
    return out


@ops.operation(
    "inspect.breakdown",
    "Count tensors, parameters and bytes per layer, matrix kind, component, dtype and file.",
    [MODEL,
     ops.Param("by", "choice", "which breakdown to return", default="all",
               choices=("all", "layer", "kind", "component", "dtype", "file"))],
    formats=ALL_FORMATS, estimate=_header_estimate,
)
def breakdown(job: ops.Job, p: dict) -> dict:
    """Header-only. `kind` is the canonical matrix kind (`q_proj`, `down_proj`, ...), `layer` the
    block index (`null` for tensors outside a layer stack), `component` the same name-pattern
    grouping as `inspect.architecture`. Peak memory: the tensor index."""
    keys = {
        "layer": lambda t: names.layer_of(t.name),
        "kind": lambda t: names.canonical_kind(names.kind_of(t.name)),
        "component": lambda t: component_of(t.name),
        "dtype": lambda t: t.dtype,
        "file": lambda t: t.file.name,
    }
    with _open(p["model"]) as ckpt:
        out = _base(ckpt)
        for label, key in keys.items():
            if p["by"] not in ("all", label):
                continue
            groups: dict[Any, dict] = {}
            for t in ckpt.tensors.values():
                g = groups.setdefault(key(t), {label: key(t), "tensors": 0, "parameters": 0, "bytes": 0, "shapes": Counter()})
                g["tensors"] += 1
                g["parameters"] += t.numel
                g["bytes"] += t.nbytes
                g["shapes"][t.shape] += 1
            rows = sorted(groups.values(), key=lambda g: (g[label] is None, g[label]) if label == "layer"
                          else (-g["parameters"], str(g[label])))
            for g in rows:
                shapes = g.pop("shapes")
                g["share"] = round(g["parameters"] / out["parameters"], 6) if out["parameters"] else 0.0
                if label == "kind":
                    g["shapes"] = [list(s) for s, _ in shapes.most_common(3)]
            out[f"by_{label}"] = rows
    return out


class _Moments:
    """Streaming count, sum, sum of squares, extremes and special-value counts."""

    def __init__(self) -> None:
        self.n = self.zeros = self.nan = self.inf = 0
        self.total = self.squares = self.absolute = 0.0
        self.low, self.high = math.inf, -math.inf

    def add(self, values: np.ndarray) -> None:
        self.n += values.size
        self.zeros += int(values.size - np.count_nonzero(values))
        finite = values
        if values.dtype.kind == "f":
            good = np.isfinite(values)
            if not good.all():
                self.nan += int(np.isnan(values).sum())
                self.inf += int(np.isinf(values).sum())
                finite = values[good]
        if finite.size:
            finite = finite.astype(np.float64, copy=False)
            self.total += float(finite.sum())
            self.squares += float(np.dot(finite, finite))
            self.absolute += float(np.abs(finite).sum())
            self.low = min(self.low, float(finite.min()))
            self.high = max(self.high, float(finite.max()))

    def row(self) -> dict:
        m = self.n - self.nan - self.inf
        if not m:
            return {"min": None, "max": None, "mean": None, "std": None, "l2_norm": None, "abs_mean": None,
                    "zero_fraction": (self.zeros / self.n) if self.n else None, "nan": self.nan, "inf": self.inf}
        mean = self.total / m
        return {"min": self.low, "max": self.high, "mean": mean,
                "std": math.sqrt(max(0.0, self.squares / m - mean * mean)),
                "l2_norm": math.sqrt(self.squares), "abs_mean": self.absolute / m,
                "zero_fraction": self.zeros / self.n, "nan": self.nan, "inf": self.inf}


def _blocks(ckpt: Checkpoint, t: TensorInfo):
    """Decoded value blocks of one tensor, or None if its dtype cannot be decoded here."""
    if t.dtype in FLOAT_DTYPES:
        return ckpt.iter_values(t.name, BLOCK)
    if t.dtype in INT_DTYPES and not hasattr(ckpt, "metadata"):
        dtype = np.dtype(INT_DTYPES[t.dtype])
        return (np.frombuffer(raw, dtype) for raw in ckpt.iter_bytes(t.name, BLOCK * dtype.itemsize))
    return None


def _tensor_row(ckpt: Checkpoint, t: TensorInfo, digest: bool, check) -> dict:
    row: dict[str, Any] = {"name": t.name, "dtype": t.dtype, "shape": list(t.shape), "parameters": t.numel,
                           "bytes": t.nbytes, "layer": names.layer_of(t.name),
                           "kind": names.canonical_kind(names.kind_of(t.name))}
    blocks = _blocks(ckpt, t)
    if blocks is None:
        row.update(decoded=False, reason=f"{t.dtype} values are not decoded; only header facts are reported")
    else:
        moments = _Moments()
        for block in blocks:
            check()
            moments.add(block)
        row.update(decoded=True, **moments.row())
    if digest:
        h = hashlib.sha256()
        for raw in ckpt.iter_bytes(t.name):
            check()
            h.update(raw)
        row["sha256"] = h.hexdigest()
    return row


def _stats_estimate(p: dict) -> dict:
    size = ops._path_bytes(Path(p["model"]).expanduser())
    workers = max(1, p.get("workers") or 1)
    return {"peak_memory_bytes": BASELINE_BYTES + workers * 5 * BLOCK * 8,
            "seconds": round(size / 400e6 * (2 if p.get("sha256") else 1), 1),
            "notes": ["memory is independent of model size: about 40 MiB per worker above the baseline",
                      "time assumes roughly 400 MB/s from a warm page cache or an SSD (measured: 6.2 GB of BF16 in 13.7 s on 8 "
                      "x86-64 cores); more workers did not shorten it in that measurement"]}


@ops.operation(
    "inspect.stats",
    "Per-tensor statistics (min, max, mean, std, norm, zeros, NaN/Inf), streamed in bounded memory.",
    [MODEL,
     ops.Param("pattern", "str", "only tensors whose name matches this glob, e.g. '*layers.0.*' or '*down_proj*'"),
     ops.Param("sha256", "bool", "also hash each tensor's stored bytes", default=False),
     ops.Param("sort", "choice", "order of the rows", default="name",
               choices=("name", "l2_norm", "std", "abs_max", "parameters", "zero_fraction")),
     ops.Param("limit", "int", "return at most this many rows (the totals still cover every matched tensor)",
               minimum=1),
     ops.Param("workers", "int", "tensors processed at once by threads; helps when storage is the bottleneck, measured no gain from a warm cache", default=1, minimum=1, maximum=64, advanced=True)],
    formats=ALL_FORMATS, estimate=_stats_estimate, resumable=True,
)
def stats(job: ops.Job, p: dict) -> dict:
    """One row per tensor, computed from the stored values in blocks of 2^20 elements, so memory
    does not depend on tensor or model size (about 40 MiB per worker above a 64 MiB baseline).
    Float tensors (F64, F32, F16, BF16) and safetensors integer tensors are decoded exactly;
    quantized GGUF tensors are listed with `decoded: false`. Statistics exclude NaN and Inf
    entries, which are counted separately. `flags` names tensors that contain NaN/Inf, are
    entirely zero, or are constant.

    Resumable: finished rows are appended to `job.workdir/stats.jsonl`, and a resumed job skips
    tensors already recorded for the same files (matched by size and modification time)."""
    with _open(p["model"]) as ckpt:
        out = _base(ckpt)
        selected = [t for t in ckpt.tensors.values() if not p["pattern"] or fnmatch.fnmatchcase(t.name, p["pattern"])]
        if not selected:
            raise ops.OperationError(f"no tensor matches {p['pattern']!r}")
        signature = json.dumps({"files": [[str(f.resolve()), f.stat().st_size, f.stat().st_mtime_ns] for f in ckpt.files],
                                "sha256": p["sha256"]}, sort_keys=True)
        cache, done = None, {}
        if job.workdir is not None:
            Path(job.workdir).mkdir(parents=True, exist_ok=True)
            cache = Path(job.workdir) / "stats.jsonl"
            if cache.exists():
                lines = cache.read_text(encoding="utf-8").splitlines()
                if lines and lines[0] == signature:
                    for line in lines[1:]:
                        try:
                            row = json.loads(line)
                            done[row["name"]] = row
                        except (ValueError, KeyError, TypeError):
                            pass  # a line cut short by a crash
            cache.write_text("".join([signature + "\n"] + [json.dumps(r) + "\n" for r in done.values()]), encoding="utf-8")
        resumed = sum(t.name in done for t in selected)
        total = sum(t.nbytes for t in selected) or 1
        finished = sum(t.nbytes for t in selected if t.name in done)
        lock = threading.Lock()
        local = threading.local()
        opened: list[Checkpoint] = []

        def one(t: TensorInfo) -> None:
            nonlocal finished
            job.check()
            if p["workers"] > 1:  # the readers keep per-checkpoint mmap state, so each thread opens its own
                if not hasattr(local, "ckpt"):
                    local.ckpt = open_checkpoint(ckpt.path)
                    with lock:
                        opened.append(local.ckpt)
                source = local.ckpt
            else:
                source = ckpt
            row = _tensor_row(source, t, p["sha256"], job.check)
            with lock:
                done[t.name] = row
                finished += t.nbytes
                if cache is not None:
                    with cache.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row) + "\n")
                fraction = finished / total
            job.report(fraction, t.name)

        todo = [t for t in selected if t.name not in done]
        try:
            if p["workers"] > 1:
                with ThreadPoolExecutor(p["workers"]) as pool:
                    futures = [pool.submit(one, t) for t in todo]
                    try:
                        for future in futures:
                            future.result()
                    except BaseException:
                        job.cancel()  # stop the other threads at their next block
                        for future in futures:
                            future.cancel()
                        raise
            else:
                for t in todo:
                    one(t)
        finally:
            for extra in opened:
                extra.close()
        rows = [done[t.name] for t in selected]
    for row in rows:
        if row.get("decoded") and row["min"] is not None:
            row["abs_max"] = max(abs(row["min"]), abs(row["max"]))
    flags = []
    for row in rows:
        if not row.get("decoded"):
            continue
        if row["nan"] or row["inf"]:
            flags.append({"name": row["name"], "flag": "non-finite", "nan": row["nan"], "inf": row["inf"]})
        elif row["zero_fraction"] == 1.0:
            flags.append({"name": row["name"], "flag": "all zero"})
        elif row["std"] == 0.0 and row["parameters"] > 1:
            flags.append({"name": row["name"], "flag": "constant", "value": row["min"]})
    decoded = [r for r in rows if r.get("decoded")]
    squares = sum(r["l2_norm"] ** 2 for r in decoded if r["l2_norm"] is not None)
    out.update({
        "matched": len(rows), "decoded": len(decoded), "not_decoded": len(rows) - len(decoded), "resumed": resumed,
        "matched_parameters": sum(r["parameters"] for r in rows),
        "global_l2_norm": math.sqrt(squares),
        "nan": sum(r["nan"] for r in decoded), "inf": sum(r["inf"] for r in decoded), "flags": flags,
    })
    if p["sort"] != "name":
        rows = sorted(rows, key=lambda r: -(r.get(p["sort"]) or 0))
    out["rows"] = rows[:p["limit"]] if p["limit"] else rows
    return out


@ops.operation(
    "inspect.tensor",
    "Describe one tensor: location, statistics, histogram, approximate quantiles, first values, SHA-256.",
    [MODEL,
     ops.Param("name", "str", "tensor name, as listed by inspect.summary tensors=true", required=True),
     ops.Param("bins", "int", "histogram bins", default=32, minimum=1, maximum=4096),
     ops.Param("head", "int", "leading values to include", default=8, minimum=0, maximum=4096, advanced=True)],
    formats=ALL_FORMATS,
    estimate=lambda p: {"peak_memory_bytes": BASELINE_BYTES + 5 * BLOCK * 8,
                        "notes": ["two streamed passes over one tensor; memory is independent of its size"]},
)
def tensor(job: ops.Job, p: dict) -> dict:
    """Two streamed passes over the tensor: the first for exact statistics, the second for a
    histogram over [min, max]. Quantiles are read from a 4096-bin histogram, so each is accurate
    to (max - min) / 4096; they are labelled approximate. Peak memory: about 40 MiB above the
    baseline, whatever the tensor's size."""
    with _open(p["model"]) as ckpt:
        if p["name"] not in ckpt.tensors:
            import difflib

            near = difflib.get_close_matches(p["name"], list(ckpt.tensors), n=3, cutoff=0.5)
            raise ops.OperationError(f"no tensor named {p['name']!r}" + (f" (did you mean {', '.join(near)}?)" if near else ""))
        t = ckpt.tensors[p["name"]]
        out = _tensor_row(ckpt, t, True, job.check)
        job.report(0.5, "statistics")
        out.update(file=t.file.name, offset=t.start, component=component_of(t.name), format=format_of(ckpt))
        if out.get("decoded") and out["min"] is not None:
            low, high = out["min"], out["max"]
            fine = np.zeros(4096, np.int64)
            coarse = np.zeros(p["bins"], np.int64)
            head: list[float] = []
            for block in _blocks(ckpt, t):
                job.check()
                if len(head) < p["head"]:
                    head.extend(float(v) for v in block[:p["head"] - len(head)])
                block = block[np.isfinite(block)] if block.dtype.kind == "f" else block
                if high > low:
                    fine += np.histogram(block, bins=4096, range=(low, high))[0]
                    coarse += np.histogram(block, bins=p["bins"], range=(low, high))[0]
                else:
                    fine[0] += block.size
                    coarse[0] += block.size
            edges = np.linspace(low, high, p["bins"] + 1)
            out["histogram"] = {"edges": [float(e) for e in edges], "counts": [int(c) for c in coarse]}
            cumulative = np.cumsum(fine)
            quantiles = {}
            for q in (0.001, 0.01, 0.25, 0.5, 0.75, 0.99, 0.999):
                i = int(np.searchsorted(cumulative, q * cumulative[-1]))
                quantiles[str(q)] = float(low + (min(i, 4095) + 0.5) * (high - low) / 4096) if high > low else float(low)
            out["approximate_quantiles"] = quantiles
            out["head"] = [v if math.isfinite(v) else repr(v) for v in head]
        job.report(1.0, "histogram")
    return out
