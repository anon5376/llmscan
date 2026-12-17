"""Convert checkpoints between safetensors precisions and GGUF types, out of core.

Every conversion is the same loop: lay out the output header from tensor names, types and
shapes alone (sizes are known before any value is read), then fill the data one tensor at a
time. A tensor whose type does not change is copied byte for byte; otherwise it is decoded in
pieces of `chunk` float32 values, encoded, and written. Peak memory is a few pieces times the
number of workers, independent of tensor and model size.

Output is written to `<out>.partial` beside a journal that records the last tensor known to be
on disk. A run that is cancelled, killed or loses power is continued by running the same
command again: the journal is trusted only if the source files and every parameter are
unchanged, the partial file is cut back to the journalled offset, and work resumes with the
next tensor. The bytes written do not depend on `workers`, `chunk` boundaries of resumed runs
or timing, so a resumed result is identical to an uninterrupted one.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from llmscan.io import ggml_quants
from llmscan.io.gguf_writer import FILE_TYPES, build_header, encode_values, kv_record, stored_nbytes
from llmscan.io.names import MODEL_TYPES, hf_to_gguf, row_orders
from llmscan.safetensors_io import DTYPE_BYTES, FLOAT_DTYPES, FP8_TABLES, Checkpoint, CheckpointError

CHUNK = 1 << 22  # float32 values decoded per piece (16 MiB)
SYNC_BYTES = 256 << 20  # journal after at least this much new output is flushed to disk
RUN_MARKER = ".llmscan-run"
COPY_CHUNK = 1 << 22
SAFETENSORS_FLOATS = ("F64", "F32", "F16", "BF16", "F8_E4M3", "F8_E5M2")
GGUF_TARGETS = ("F32", "F16", "BF16", *ggml_quants.ENCODERS)
WEIGHT_FILES = (".safetensors", ".gguf", ".bin", ".pt", ".pth", ".h5", ".msgpack", ".onnx", ".ot")


@dataclass(frozen=True)
class Out:
    """One tensor of the output: where its values come from and how they are stored."""
    name: str
    source: str
    dtype: str
    shape: tuple[int, ...]
    nbytes: int
    pad: int = 0  # zero bytes after the data
    order: object = None  # first-axis row permutation to apply while reading, or None


def _fingerprint(source: Checkpoint, params: dict, header: bytes) -> str:
    h = hashlib.sha256()
    for f in source.files:
        st = f.stat()
        h.update(f"{f.resolve()}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    h.update(json.dumps(params, sort_keys=True, default=str).encode())
    h.update(header)
    return h.hexdigest()


def _save_journal(journal: Path, state: dict) -> None:
    tmp = journal.with_name(journal.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, journal)


def write_stream(source: Checkpoint, dest: Path, header: bytes, outs: list[Out], *, key: str,
                 resume: bool = True, step: Callable[[Out, int], None] | None = None,
                 workers: int = 1, search: bool = True, chunk: int = CHUNK) -> dict:
    """Write `header` then every tensor of `outs` to `dest`, resumably. `step(out, nbytes)` is
    called as data is written (and once per tensor skipped on resume); it may raise to stop.
    Returns {"resumed_tensors", "copied", "converted"}."""
    partial = dest.with_name(dest.name + ".partial")
    journal = dest.with_name(dest.name + ".journal")
    done, offset = 0, len(header)
    if resume and partial.is_file() and journal.is_file():
        try:
            state = json.loads(journal.read_text(encoding="utf-8"))
        except ValueError:
            state = {}
        if state.get("key") == key and partial.stat().st_size >= state.get("offset", 1 << 62):
            done, offset = state["tensors"], state["offset"]
    stats = {"resumed_tensors": done, "copied": 0, "converted": 0}
    pool = ThreadPoolExecutor(workers) if workers > 1 else None
    # never write through a link that someone left on the partial file's name
    flags = (os.O_RDWR if done else os.O_WRONLY | os.O_CREAT | os.O_TRUNC) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    if not done and partial.is_symlink():
        partial.unlink()
    f = os.fdopen(os.open(partial, flags, 0o666), "r+b" if done else "wb")
    try:
        if done:
            f.truncate(offset)
            f.seek(offset)
        else:
            f.write(header)
            f.flush()
            os.fsync(f.fileno())
            _save_journal(journal, {"key": key, "tensors": 0, "offset": len(header)})
        synced = offset
        for i, o in enumerate(outs):
            if i < done:
                if step:
                    step(o, o.nbytes)
                continue
            t = source.tensors[o.source]
            if t.dtype == o.dtype and o.order is None:
                for data in source.iter_bytes(o.source, COPY_CHUNK):
                    f.write(data)
                    if step:
                        step(o, len(data))
                stats["copied"] += 1
            else:
                if not source.decodable(t.dtype):
                    raise CheckpointError(f"{o.source}: cannot convert {t.dtype} to {o.dtype}")
                pieces = (source.iter_float32(o.source, chunk) if o.order is None
                          else source.iter_rows_float32(o.source, o.order, chunk))
                if pool is None:
                    for piece in pieces:
                        data = encode_values(piece, o.dtype, search)
                        f.write(data)
                        if step:
                            step(o, len(data))
                else:
                    pending: deque = deque()
                    for piece in pieces:
                        pending.append(pool.submit(encode_values, piece, o.dtype, search))
                        if len(pending) >= workers:
                            data = pending.popleft().result()
                            f.write(data)
                            if step:
                                step(o, len(data))
                    while pending:
                        data = pending.popleft().result()
                        f.write(data)
                        if step:
                            step(o, len(data))
                stats["converted"] += 1
            if o.pad:
                f.write(b"\0" * o.pad)
            offset += o.nbytes + o.pad
            if f.tell() != offset:
                raise CheckpointError(f"{o.name}: wrote {f.tell() - offset + o.nbytes + o.pad} bytes, expected {o.nbytes + o.pad}")
            if offset - synced >= SYNC_BYTES:
                f.flush()
                os.fsync(f.fileno())
                _save_journal(journal, {"key": key, "tensors": i + 1, "offset": offset})
                synced = offset
        f.flush()
        os.fsync(f.fileno())
    finally:
        f.close()
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    os.replace(partial, dest)
    journal.unlink(missing_ok=True)
    return stats


def _refuse_existing(source: Checkpoint, out: Path) -> None:
    if out.exists() or out.is_symlink():
        raise CheckpointError(f"{out} already exists; llmscan never overwrites a checkpoint")
    for p in (source.path, *source.files):
        try:
            resolved, r = out.resolve(), p.resolve()
        except OSError:
            continue
        if resolved == r:
            raise CheckpointError(f"{out} is the source checkpoint")
        if r.is_dir() and r in resolved.parents:
            raise CheckpointError(f"{out} is inside the source checkpoint {p}; choose a new path")


def _progress(outs_total: int, report):
    done = 0

    def step(o: Out, n: int) -> None:
        nonlocal done
        done += n
        if report is not None:
            report(min(1.0, done / (outs_total or 1)), o.name)
    return step


def _hf_names(source: Checkpoint) -> dict[str, str]:
    """Source tensor name -> Hugging Face name (identity for safetensors)."""
    mapping = getattr(source, "hf_names", None)
    if mapping is None:
        return {n: n for n in source.tensors}
    return {n: mapping.get(n, n) for n in source.tensors}


def _safetensors_header(outs: list[Out], metadata: dict | None) -> bytes:
    header: dict = {"__metadata__": metadata} if metadata is not None else {}
    offset = 0
    for o in outs:
        header[o.name] = {"dtype": o.dtype, "shape": list(o.shape), "data_offsets": [offset, offset + o.nbytes]}
        offset += o.nbytes
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw


def _source_metadata(source: Checkpoint) -> dict:
    if getattr(source, "layout", None) is None:
        try:
            with source.files[0].open("rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                meta = json.loads(f.read(n)).get("__metadata__")
            if isinstance(meta, dict):
                return meta
        except (OSError, ValueError, struct.error):
            pass
    return {"format": "pt"}  # transformers refuses safetensors files without a format


def to_safetensors(source: Checkpoint, out: str | Path, *, dtype: str | None = None,
                   max_shard_bytes: int | None = None, config_from: str | Path | None = None,
                   resume: bool = True, workers: int = 1, chunk: int = CHUNK,
                   report: Callable[[float, str], None] | None = None, dry_run: bool = False) -> dict:
    """Write `source` (safetensors or GGUF) as safetensors with Hugging Face tensor names.

    `dtype` re-encodes every floating-point or quantized tensor (default: floats keep their
    type, GGUF quantized tensors become F32); integer tensors are copied. `out` ending in
    `.safetensors` is one file. Otherwise it is a model directory: `model.safetensors`, or
    shards of at most `max_shard_bytes` with `model.safetensors.index.json`, plus the
    non-weight files (config, tokenizer) of the source directory or of `config_from`.
    """
    out = Path(out)
    _refuse_existing(source, out)
    if dtype is not None and dtype not in SAFETENSORS_FLOATS:
        raise CheckpointError(f"dtype must be one of {', '.join(SAFETENSORS_FLOATS)}")
    names = _hf_names(source)
    orders = getattr(source, "row_order", {})
    if len(set(names.values())) != len(names):
        raise CheckpointError("two source tensors map to the same Hugging Face name")
    outs = []
    for name in sorted(source.tensors, key=lambda n: (source.tensors[n].file, source.tensors[n].start)):
        t = source.tensors[name]
        if source.decodable(t.dtype):
            target = dtype or (t.dtype if t.dtype in DTYPE_BYTES else "F32")
        elif t.dtype in DTYPE_BYTES:
            target = t.dtype
        else:
            raise CheckpointError(f"{name}: {t.dtype} cannot be decoded, so it cannot be stored in safetensors")
        outs.append(Out(names[name], name, target, t.shape, t.numel * DTYPE_BYTES[target], 0, orders.get(name)))

    single = out.suffix == ".safetensors"
    groups: list[list[Out]] = [[]]
    if single or not max_shard_bytes:
        groups = [outs]
    else:
        size = 0
        for o in outs:
            if groups[-1] and size + o.nbytes > max_shard_bytes:
                groups.append([])
                size = 0
            groups[-1].append(o)
            size += o.nbytes
    n = len(groups)
    files = ["model.safetensors"] if n == 1 else [f"model-{i + 1:05d}-of-{n:05d}.safetensors" for i in range(n)]
    metadata = _source_metadata(source)
    params = {"op": "to_safetensors", "dtype": dtype, "max_shard_bytes": max_shard_bytes, "single": single}
    step = _progress(sum(o.nbytes for o in outs), report)
    totals = {"resumed_tensors": 0, "copied": 0, "converted": 0}

    def run(group: list[Out], dest: Path) -> None:
        header = _safetensors_header(group, metadata)
        stats = write_stream(source, dest, header, group, key=_fingerprint(source, params, header),
                             resume=resume, step=step, workers=workers, chunk=chunk)
        for k in totals:
            totals[k] += stats[k]

    if dry_run:
        return {"out": str(out), "dry_run": True, "files": [out.name] if single else files, "tensors": len(outs),
                "bytes": sum(o.nbytes for o in outs), "dtypes": _count(o.dtype for o in outs),
                "copied": sum(source.tensors[o.source].dtype == o.dtype and o.order is None for o in outs)}
    out.parent.mkdir(parents=True, exist_ok=True)
    if single:
        run(outs, out)
        written = [out.name]
    else:
        build = out.with_name(out.name + ".partial")
        if build.exists() and not resume:
            shutil.rmtree(build)
        build.mkdir(exist_ok=True)
        # finished shards are reused only by a run with the same source and parameters
        run_key = _fingerprint(source, params, b"")
        marker = build / RUN_MARKER
        if not marker.is_file() or marker.read_text(encoding="utf-8") != run_key:
            shutil.rmtree(build)
            build.mkdir()
            marker.write_text(run_key, encoding="utf-8")
        for group, name in zip(groups, files):
            if not (build / name).is_file():  # a finished shard of an interrupted run
                run(group, build / name)
            else:
                for o in group:
                    step(o, o.nbytes)
                totals["resumed_tensors"] += len(group)
        if n > 1:
            index = {"metadata": {"total_size": sum(o.nbytes for o in outs)},
                     "weight_map": {o.name: name for group, name in zip(groups, files) for o in group}}
            (build / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
        extra = Path(config_from) if config_from else source.path if source.path.is_dir() else None
        copied = []
        if extra is not None:
            if not extra.is_dir():
                raise CheckpointError(f"{extra}: config_from must be a model directory")
            for item in sorted(extra.iterdir()):
                if item.is_file() and item.suffix not in WEIGHT_FILES and not item.name.endswith(".index.json"):
                    shutil.copyfile(item, build / item.name)
                    copied.append(item.name)
        marker.unlink()
        os.rename(build, out)
        written = files + copied
    return {"out": str(out), "files": written, "tensors": len(outs), "bytes": sum(o.nbytes for o in outs),
            "dtypes": _count(o.dtype for o in outs), **totals}


def _count(items) -> dict:
    out: dict = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return dict(sorted(out.items()))


# llama.cpp's substitute when a row is not a whole number of 256-value blocks. It uses IQ4_NL
# for Q2_K and Q3_K; llmscan has no IQ4_NL encoder and uses Q4_0, which has the same size.
BLOCK_FALLBACK = {"Q2_K": "Q4_0", "Q3_K": "Q4_0", "Q4_K": "Q5_0", "Q5_K": "Q5_1", "Q6_K": "Q8_0"}


def gguf_tensor_type(name: str, shape: tuple[int, ...], source_dtype: str, target: str) -> str:
    """The stored type of one tensor in a file converted to `target`, following llama.cpp:
    vectors and scalars stay F32 and matrices take the target type. A matrix whose row width
    is not a multiple of the type's block takes the 32-value type in `BLOCK_FALLBACK`, or F16
    if that does not fit either. Integer tensors are kept."""
    if source_dtype not in FLOAT_DTYPES and source_dtype not in ggml_quants.DECODERS and source_dtype not in FP8_TABLES:
        return source_dtype
    if len(shape) < 2:
        return "F32"
    for kind in (target, BLOCK_FALLBACK.get(target)):
        if kind and (kind not in ggml_quants.ENCODERS or shape[-1] % ggml_quants.BLOCK_TYPES[kind][1] == 0):
            return kind
    return "F16"


def _config_records(config: dict, arch: str, name: str) -> list[bytes]:
    """Architecture metadata llama.cpp needs, from a Hugging Face config.json. No tokenizer."""
    def get(*keys, default=None):
        for k in keys:
            if config.get(k) is not None:
                return config[k]
        return default
    heads = get("num_attention_heads")
    pairs = [
        ("general.architecture", arch), ("general.type", "model"), ("general.name", name),
        (f"{arch}.block_count", get("num_hidden_layers")),
        (f"{arch}.context_length", get("max_position_embeddings")),
        (f"{arch}.embedding_length", get("hidden_size")),
        (f"{arch}.feed_forward_length", get("intermediate_size")),
        (f"{arch}.attention.head_count", heads),
        (f"{arch}.attention.head_count_kv", get("num_key_value_heads", default=heads)),
        (f"{arch}.rope.freq_base", float(get("rope_theta", default=10000.0))),
        (f"{arch}.attention.layer_norm_rms_epsilon", float(get("rms_norm_eps", default=1e-6))),
        (f"{arch}.vocab_size", get("vocab_size")),
    ]
    return [kv_record(k, v) for k, v in pairs if v is not None]


def to_gguf(source: Checkpoint, out: str | Path, *, dtype: str = "F16",
            metadata_from: str | Path | None = None, search: bool = True, resume: bool = True,
            workers: int = 1, chunk: int = CHUNK,
            report: Callable[[float, str], None] | None = None, dry_run: bool = False) -> dict:
    """Write `source` as one GGUF file whose weight matrices are stored as `dtype`.

    A GGUF source keeps its metadata and tensor names (a requantization). A safetensors source
    must be an architecture in `llmscan.io.names.ARCHITECTURES`; its tensors are renamed, and
    the metadata comes from `metadata_from`, a GGUF of the same model (tokenizer, chat template,
    hyperparameters). Without `metadata_from` only the hyperparameters in config.json are
    written: the file is a valid GGUF that tools can inspect, but llama.cpp cannot run it
    because it has no tokenizer.
    """
    from llmscan.gguf_io import GGUFCheckpoint
    out = Path(out)
    _refuse_existing(source, out)
    if dtype not in GGUF_TARGETS:
        raise CheckpointError(f"dtype must be one of {', '.join(GGUF_TARGETS)}")
    is_gguf = isinstance(source, GGUFCheckpoint)
    warnings: list[str] = []
    orders: dict = {}
    template = GGUFCheckpoint(metadata_from) if metadata_from else source if is_gguf else None
    if is_gguf:
        names = {n: n for n in source.tensors}
        entries = [(n, n) for n in sorted(source.tensors, key=lambda n: source.tensors[n].start)]
    else:
        try:
            config = json.loads((source.path / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise CheckpointError(f"{source.path}: exporting to GGUF needs a model directory with config.json") from None
        arch = MODEL_TYPES.get(config.get("model_type"))
        if arch is None:
            raise CheckpointError(f"model_type {config.get('model_type')!r} has no GGUF tensor layout in llmscan; "
                                  "use llama.cpp's convert_hf_to_gguf.py")
        names = hf_to_gguf(source.tensors, arch)
        unknown = sorted(set(source.tensors) - set(names))
        if unknown:
            raise CheckpointError(f"no GGUF name for {len(unknown)} tensors, e.g. {unknown[0]}")
        order = list(source.tensors)
        heads = config.get("num_attention_heads")
        orders = row_orders({n: n for n in names}, {n: t.shape[0] for n, t in source.tensors.items() if t.shape},
                            arch, heads, config.get("num_key_value_heads"), "gguf")
        if arch == "llama" and not orders:
            raise CheckpointError("config.json has no num_attention_heads, needed to lay out q_proj/k_proj for GGUF")
        if template is not None:
            # llama.cpp reads tensors by name, but keeping the template's order makes the file
            # comparable with a reference conversion
            rank = {n: i for i, n in enumerate(sorted(template.tensors, key=lambda n: template.tensors[n].start))}
            order.sort(key=lambda n: rank.get(names[n], len(rank)))
            t_arch = template.metadata.get("general.architecture")
            if t_arch != arch:
                raise CheckpointError(f"{metadata_from} is a {t_arch} model, the source is {arch}")
            entries = [(names[n], n) for n in order]
            # llama.cpp stores the output matrix even when the model ties it to the embedding
            embed = next((n for n in order if names[n] == "token_embd.weight"), None)
            if ("output.weight" in rank and "output.weight" not in names.values() and embed is not None
                    and config.get("tie_word_embeddings", True)):
                entries.append(("output.weight", embed))
                entries.sort(key=lambda e: rank.get(e[0], len(rank)))
            written = {g for g, _ in entries}
            missing = sorted(set(rank) - written)
            extra = sorted(written - set(rank))
            if extra:
                raise CheckpointError(f"{metadata_from} does not describe this model: it lacks {extra[0]}")
            if missing:
                warnings.append(f"the metadata file has {len(missing)} tensors the source lacks, e.g. {missing[0]}")
            for g, n in entries:
                if template.tensors[g].shape != source.tensors[n].shape:
                    raise CheckpointError(f"{metadata_from} does not describe this model: {g} has another shape")
        else:
            entries = [(names[n], n) for n in order]
            warnings.append("no metadata_from: the file has no tokenizer and llama.cpp cannot run it")

    if template is not None:
        alignment = template.layout["alignment"]
        records = []
        with template.files[0].open("rb") as f:
            for k, (a, b) in template.layout["kv_spans"].items():
                f.seek(a)
                records.append((k, f.read(b - a)))
    else:
        alignment = 32
        records = [(None, r) for r in _config_records(config, arch, source.path.name)]
    replace = {"general.file_type": FILE_TYPES.get(dtype),
               "general.quantization_version": 2 if dtype in ggml_quants.ENCODERS else None}
    present = {k for k, _ in records}
    # a replaced record keeps its place, so an unchanged type reproduces the template's header
    records = [kv_record(k, replace[k]) if replace.get(k) is not None else r for k, r in records]
    records += [kv_record(k, v) for k, v in replace.items() if v is not None and k not in present]

    plan = []
    for g, n in entries:
        t = source.tensors[n]
        target = gguf_tensor_type(g, t.shape, t.dtype, dtype)
        plan.append((g, n, target, t.shape, stored_nbytes(target, t.numel)))
    header, pads = build_header(records, [(name, d, shape, size) for name, _, d, shape, size in plan], alignment)
    outs = [Out(name, src, d, shape, size, pad, orders.get(src)) for (name, src, d, shape, size), pad in zip(plan, pads)]
    params = {"op": "to_gguf", "dtype": dtype, "search": search, "permuted": sorted(orders),
              "metadata_from": str(Path(metadata_from).resolve()) if metadata_from else None}
    if dry_run:
        if template is not None and template is not source:
            template.close()
        return {"out": str(out), "dry_run": True, "tensors": len(outs),
                "bytes": len(header) + sum(o.nbytes + o.pad for o in outs),
                "dtypes": _count(o.dtype for o in outs), "warnings": warnings}
    out.parent.mkdir(parents=True, exist_ok=True)
    stats = write_stream(source, out, header, outs, key=_fingerprint(source, params, header), resume=resume,
                         step=_progress(sum(o.nbytes for o in outs), report), workers=workers, search=search,
                         chunk=chunk)
    if template is not None and template is not source:
        template.close()
    return {"out": str(out), "tensors": len(outs), "bytes": out.stat().st_size,
            "dtypes": _count(o.dtype for o in outs), "warnings": warnings, **stats}
