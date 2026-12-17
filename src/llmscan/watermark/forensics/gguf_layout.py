"""Layout channels of one GGUF file, and a canonical rewrite.

Parses the header keeping the byte span of every key/value pair and tensor record, so a rewrite
can copy values verbatim without re-encoding them. Tensor data is never loaded: padding and gaps
are read in small pieces and tensor bytes are streamed. Peak memory: the header (tokenizer arrays,
tens of MiB) plus one 8 MiB copy buffer.
"""

from __future__ import annotations

import mmap
import struct
from dataclasses import dataclass
from pathlib import Path

from llmscan.gguf_io import ARRAY, DEFAULT_ALIGNMENT, GGML_TYPES, MAGIC, SCALARS, STRING, _Reader, read_gguf
from llmscan.safetensors_io import CheckpointError
from llmscan.watermark.forensics.common import ANOMALOUS, CANONICAL, VARIABLE, Finding, entropy_bits, identifiers, log2_factorial

COPY = 8 << 20
# keys llama.cpp and other loaders read to run the model; everything else under general.* is descriptive
FUNCTIONAL_GENERAL = {"general.architecture", "general.alignment", "general.file_type", "general.quantization_version",
                      "general.type"}
KNOWN_NAMESPACES = ("general.", "tokenizer.", "quantize.", "split.", "adapter.", "clip.", "imatrix.", "training.")


@dataclass
class KV:
    key: str
    vtype: int
    start: int  # byte offset of the record (key length field) in the file
    end: int
    value: object  # decoded; long arrays are kept as decoded lists


@dataclass
class TensorRec:
    name: str
    dims: list[int]
    ggml_type: int
    offset: int  # relative to data_start
    nbytes: int


@dataclass
class Layout:
    version: int
    kvs: list[KV]
    tensors: list[TensorRec]
    alignment: int
    header_end: int
    data_start: int
    size: int


def parse(path: Path) -> Layout:
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        read_gguf(mm, path)  # full validation by the hardened reader first
        r = _Reader(mm, path)
        r.take("<4s")
        version = r.take("<I")
        n_tensors, n_kv = r.take("<Q"), r.take("<Q")
        kvs = []
        for _ in range(n_kv):
            start = r.pos
            key = r.string()
            vtype = r.take("<I")
            value = r.value(vtype)
            kvs.append(KV(key, vtype, start, r.pos, value))
        meta = {k.key: k.value for k in kvs}
        alignment = meta.get("general.alignment", DEFAULT_ALIGNMENT)
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            dims = [r.take("<Q") for _ in range(r.take("<I"))]
            ggml_type, offset = r.take("<I"), r.take("<Q")
            _, block, block_bytes = GGML_TYPES[ggml_type]
            numel = 1
            for d in dims:
                numel *= d
            tensors.append(TensorRec(name, dims, ggml_type, offset, numel // block * block_bytes))
        return Layout(version, kvs, tensors, alignment, r.pos, -(-r.pos // alignment) * alignment, len(mm))


def _nonzero(f, start: int, end: int) -> int:
    """Number of non-zero bytes in [start, end) of open file f."""
    f.seek(start)
    n, left = 0, end - start
    while left > 0:
        data = f.read(min(COPY, left))
        if not data:
            break
        n += len(data) - data.count(0)
        left -= len(data)
    return n


def regions(lay: Layout) -> list[tuple[str, int, int]]:
    """Byte ranges no tensor or header field covers: (label, start, end)."""
    out = [("header padding", lay.header_end, lay.data_start)]
    pos = lay.data_start
    for t in sorted(lay.tensors, key=lambda t: t.offset):
        start = lay.data_start + t.offset
        if start > pos:
            out.append((f"before {t.name}", pos, start))
        pos = max(pos, start + t.nbytes)
    if lay.size > pos:
        out.append(("after the last tensor", pos, lay.size))
    return [r for r in out if r[2] > r[1]]


def _describe(v, limit=120) -> str:
    if isinstance(v, list):
        return f"array[{len(v)}]"
    s = repr(v)
    return s if len(s) <= limit else s[:limit] + "..."


def droppable(key: str) -> bool:
    """True for descriptive metadata that loaders do not need (dropped at level standard)."""
    if key in FUNCTIONAL_GENERAL:
        return False
    if key.startswith(("general.", "quantize.", "imatrix.", "training.")):
        return True
    return False


def scan_file(path: Path, where: str) -> list[Finding]:
    lay = parse(path)
    out: list[Finding] = []
    n, k = len(lay.tensors), len(lay.kvs)
    meta = {kv.key: kv.value for kv in lay.kvs}
    arch = meta.get("general.architecture")
    known = KNOWN_NAMESPACES + ((f"{arch}.",) if isinstance(arch, str) else ())

    descriptive = [kv for kv in lay.kvs if droppable(kv.key)]
    if descriptive:
        ids = []
        for kv in descriptive:
            if isinstance(kv.value, str):
                ids += [f"{kv.key}: {kind} {ex!r}" for kind, ex in identifiers(kv.value)]
        chars = sum(len(kv.value) for kv in descriptive if isinstance(kv.value, str))
        out.append(Finding(
            "gguf.kv.descriptive", where, VARIABLE, None,
            f"{len(descriptive)} descriptive fields no loader needs ({chars} characters of text): "
            + ", ".join(f"{kv.key}={_describe(kv.value, 40)}" for kv in descriptive[:6])
            + (f"; identifier-shaped values: {'; '.join(ids[:4])}" if ids else "")))
    unknown = [kv for kv in lay.kvs if not kv.key.startswith(known)]
    if unknown:
        out.append(Finding(
            "gguf.kv.unknown_namespace", where, ANOMALOUS, None,
            f"{len(unknown)} fields outside the namespaces loaders read: "
            + ", ".join(f"{kv.key}={_describe(kv.value, 40)}" for kv in unknown[:6])))
    keys = [kv.key for kv in lay.kvs]
    out.append(Finding("gguf.kv.order", where, CANONICAL if keys == sorted(keys) else VARIABLE, log2_factorial(k),
                       f"{k} key/value pairs, " + ("sorted by key" if keys == sorted(keys) else "in the writer's order (loaders look keys up by name)")))
    names = [t.name for t in lay.tensors]
    by_offset = [t.name for t in sorted(lay.tensors, key=lambda t: t.offset)]
    out.append(Finding("gguf.tensor_info.order", where, CANONICAL if names == sorted(names) else VARIABLE, log2_factorial(n),
                       f"{n} tensor records, " + ("sorted by name" if names == sorted(names) else "in the writer's order (loaders look tensors up by name)")))
    out.append(Finding("gguf.tensor_data.order", where, CANONICAL if by_offset == names else VARIABLE, log2_factorial(n),
                       "tensor data is laid out in record order" if by_offset == names else
                       "tensor data is laid out in a different order from the tensor records"))
    if lay.alignment != DEFAULT_ALIGNMENT:
        out.append(Finding("gguf.alignment", where, VARIABLE, 4, f"general.alignment is {lay.alignment}, not the default {DEFAULT_ALIGNMENT}", "kept"))

    slack_bytes = nonzero = oversized = 0
    worst = []
    with path.open("rb") as f:
        for label, start, end in regions(lay):
            length = end - start
            slack_bytes += length
            nz = _nonzero(f, start, end)
            nonzero += nz
            if length >= lay.alignment or label == "after the last tensor":
                oversized += length
            if nz or length >= lay.alignment or label == "after the last tensor":
                worst.append(f"{label}: {length} bytes, {nz} non-zero")
    state = ANOMALOUS if nonzero or oversized else CANONICAL
    out.append(Finding(
        "gguf.padding", where, state, slack_bytes * 8.0,
        f"{slack_bytes} bytes outside every tensor and header field; {nonzero} of them are non-zero"
        + (f"; {oversized} bytes are more than alignment requires (gaps or trailing data)" if oversized else "")
        + (": " + "; ".join(worst[:5]) if worst else "")))
    arrays = [kv for kv in lay.kvs if isinstance(kv.value, list) and kv.key.startswith("tokenizer.") and len(kv.value) > 100]
    if arrays:
        out.append(Finding("gguf.tokenizer_arrays", where, VARIABLE, None,
                           "tokenizer arrays (" + ", ".join(f"{kv.key}[{len(kv.value)}]" for kv in arrays[:4])
                           + "); the text and score of any token the model never uses is free", "kept"))
    tmpl = meta.get("tokenizer.chat_template")
    if isinstance(tmpl, str):
        from llmscan.watermark.forensics.textfiles import scan_template
        out.extend(scan_template(tmpl, where + ":tokenizer.chat_template"))
    return out


def _string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def rewrite(src: Path, dest: Path, level: str, progress=None) -> dict:
    """Write a canonical copy of GGUF file `src` to `dest` (which must not exist).

    Every kept key/value record and every tensor's bytes are copied verbatim. Padding is zero and
    minimal, gaps and trailing bytes are gone, tensor data follows record order. At level
    'standard' and above, records are sorted by name and descriptive fields are dropped.
    """
    lay = parse(src)
    kvs, tensors = list(lay.kvs), list(lay.tensors)
    dropped = []
    if level != "layout":
        dropped = [kv.key for kv in kvs if droppable(kv.key) or not kv.key.startswith(
            KNOWN_NAMESPACES + ((f"{dict((k.key, k.value) for k in kvs).get('general.architecture')}.",)))]
        kvs = sorted((kv for kv in kvs if kv.key not in set(dropped)), key=lambda kv: kv.key)
        tensors = sorted(tensors, key=lambda t: t.name)
    align = lay.alignment
    total = sum(t.nbytes for t in tensors) or 1
    with src.open("rb") as f, dest.open("xb") as g:
        g.write(MAGIC + struct.pack("<IQQ", lay.version, len(tensors), len(kvs)))
        for kv in kvs:
            f.seek(kv.start)
            g.write(f.read(kv.end - kv.start))
        offset = 0
        for t in tensors:
            g.write(_string(t.name) + struct.pack("<I", len(t.dims)) + b"".join(struct.pack("<Q", d) for d in t.dims))
            g.write(struct.pack("<IQ", t.ggml_type, offset))
            offset += t.nbytes + (-t.nbytes % align)
        g.write(b"\0" * (-g.tell() % align))
        done = 0
        for t in tensors:
            f.seek(lay.data_start + t.offset)
            left = t.nbytes
            while left:
                data = f.read(min(COPY, left))
                if not data:
                    raise CheckpointError(f"{src}: unexpected end of file in {t.name}")
                g.write(data)
                left -= len(data)
            g.write(b"\0" * (-t.nbytes % align))
            done += t.nbytes
            if progress:
                progress(done / total, t.name)
        g.flush()
    return {"dropped_fields": dropped, "tensors": len(tensors), "fields": len(kvs)}


def tensor_digests(path: Path) -> dict[str, str]:
    """SHA-256 of each tensor's stored bytes together with its type and dims, by name."""
    import hashlib
    lay = parse(path)
    out = {}
    with path.open("rb") as f:
        for t in lay.tensors:
            h = hashlib.sha256(f"{t.ggml_type}:{t.dims}:".encode())
            f.seek(lay.data_start + t.offset)
            left = t.nbytes
            while left:
                data = f.read(min(COPY, left))
                h.update(data)
                left -= len(data)
            out[t.name] = h.hexdigest()
    return out


def kv_digests(path: Path) -> dict[str, str]:
    """SHA-256 of each key/value record's raw bytes, by key."""
    import hashlib
    lay = parse(path)
    with path.open("rb") as f:
        out = {}
        for kv in lay.kvs:
            f.seek(kv.start)
            out[kv.key] = hashlib.sha256(f.read(kv.end - kv.start)).hexdigest()
    return out
