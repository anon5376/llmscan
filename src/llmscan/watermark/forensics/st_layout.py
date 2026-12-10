"""Layout channels of one safetensors file: everything in the header that no reader interprets.

The reference format is `u64 header length | JSON header | tensor bytes`. The reference writer
(safetensors `serialize`) emits compact JSON with `__metadata__` first, tensors ordered by
descending dtype alignment then name, each entry as dtype/shape/data_offsets, and pads the header
with spaces to a multiple of 8. Any other choice loads identically, so each is a channel.
Peak memory: the header (at most 16 MiB by the reader's limit).
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

from llmscan.safetensors_io import DTYPE_BYTES, TensorInfo, read_header
from llmscan.watermark.forensics.common import ANOMALOUS, CANONICAL, VARIABLE, Finding, entropy_bits, identifiers, log2_factorial

ENTRY_KEYS = ["dtype", "shape", "data_offsets"]
STANDARD_METADATA = {"format": {"pt", "tf", "flax", "np", "mlx"}}


def canonical_order(infos: list[TensorInfo]) -> list[TensorInfo]:
    """The reference writer's order: widest dtype first, then name."""
    return sorted(infos, key=lambda t: (-DTYPE_BYTES[t.dtype], t.name))


def canonical_header(infos: list[TensorInfo], metadata: dict | None) -> bytes:
    """Header bytes (without the length prefix) for `infos` laid out contiguously in the given order."""
    header: dict = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    offset = 0
    for t in infos:
        header[t.name] = {"dtype": t.dtype, "shape": list(t.shape), "data_offsets": [offset, offset + t.nbytes]}
        offset += t.nbytes
    raw = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return raw + b" " * (-len(raw) % 8)


def raw_header(file: Path) -> tuple[bytes, dict]:
    with file.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        raw = f.read(n)
    return raw, json.loads(raw)


def scan_file(file: Path, where: str) -> list[Finding]:
    infos = list(read_header(file).values())  # validates: tensors tile the payload, no trailing bytes
    raw, header = raw_header(file)
    n = len(infos)
    by_offset = sorted(infos, key=lambda t: t.start)
    meta = header.get("__metadata__")
    out: list[Finding] = []

    # free-form metadata
    if meta is None:
        out.append(Finding("safetensors.metadata", where, CANONICAL, None, "no __metadata__ block", "n/a"))
    else:
        extra = {k: v for k, v in meta.items() if not (k in STANDARD_METADATA and v in STANDARD_METADATA[k])}
        ids = identifiers(json.dumps(extra, ensure_ascii=False)) if extra else []
        if not extra:
            out.append(Finding("safetensors.metadata", where, CANONICAL, None,
                               f"only the standard entries {json.dumps(meta)}; any string-to-string entry is allowed here", "kept"))
        else:
            size = sum(len(k) + len(str(v)) for k, v in extra.items())
            out.append(Finding("safetensors.metadata", where, VARIABLE, None,
                               f"{len(extra)} free-form entries ({size} characters, about {entropy_bits(json.dumps(extra)):.0f} bits): "
                               f"keys {sorted(extra)[:8]}" + (f"; identifier-shaped values: {ids[:4]}" if ids else "")))

    # byte-exact comparison with the canonical serialization of the same content settles the rest at once
    canon = canonical_header(by_offset, meta)
    canon_sorted = canonical_header(canonical_order(infos), meta)
    names = [k for k in header if k != "__metadata__"]
    data_order_canonical = [t.name for t in by_offset] == [t.name for t in canonical_order(infos)]
    out.append(Finding(
        "safetensors.tensor_order", where, CANONICAL if data_order_canonical else VARIABLE, log2_factorial(n),
        ("tensor bytes are in the reference writer's order (dtype width, then name)" if data_order_canonical else
         "tensor bytes are not in the reference writer's order; another writer, or a permutation payload")
        + f"; {n} tensors can be stored in {n}! orders"))
    header_follows_data = names == [t.name for t in by_offset]
    header_sorted = names == [t.name for t in canonical_order(infos)]
    out.append(Finding(
        "safetensors.header.key_order", where, CANONICAL if header_sorted else VARIABLE, log2_factorial(n),
        ("header keys are in the reference order" if header_sorted else
         "header keys follow the data order" if header_follows_data else
         "header keys are in an order unrelated to both the data order and the reference order")
        + "; the JSON key order is independent of the data order"))
    if list(header)[:1] != ["__metadata__"] and meta is not None:
        out.append(Finding("safetensors.header.metadata_position", where, VARIABLE, log2_factorial(n + 1) - log2_factorial(n),
                           f"__metadata__ is key {list(header).index('__metadata__')} of the header, not the first"))
    odd_entries = sum(list(header[k]) != ENTRY_KEYS for k in names)
    extra_fields = sorted({f for k in names for f in header[k] if f not in ENTRY_KEYS})
    out.append(Finding(
        "safetensors.header.entry_key_order", where, CANONICAL if not odd_entries else VARIABLE, n * 2.585,
        f"{odd_entries} of {n} tensor entries list their fields in an order other than dtype, shape, data_offsets"
        + (f"; unknown entry fields {extra_fields[:6]}" if extra_fields else "")))
    if extra_fields:
        out.append(Finding("safetensors.header.entry_extra_fields", where, ANOMALOUS, None,
                           f"tensor entries carry fields no reader uses: {extra_fields[:6]}"))

    # padding and whitespace: bytes beyond the compact JSON
    stripped = raw.rstrip(b" ")
    pad = len(raw) - len(stripped)
    minimal = -len(stripped) % 8
    odd_pad_bytes = sum(b not in (0x20,) for b in raw[len(stripped):])
    pad_state = CANONICAL if pad == minimal else VARIABLE if pad < 64 + minimal else ANOMALOUS
    out.append(Finding("safetensors.header.padding", where, pad_state, None,
                       f"{pad} trailing space bytes; the minimum that aligns the data to 8 bytes is {minimal}"
                       + ("; the amount of padding is free and unread" if pad != minimal else "")))
    del odd_pad_bytes
    ordered_like_file = {k: header[k] for k in header}
    compact = json.dumps(ordered_like_file, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if stripped != compact:
        ascii_compact = json.dumps(ordered_like_file, separators=(",", ":"), ensure_ascii=True).encode()
        spaced = (json.dumps(ordered_like_file).encode(), json.dumps(ordered_like_file, ensure_ascii=False).encode("utf-8"))
        if stripped in spaced:
            why = "the header uses \", \" and \": \" separators (a general JSON library's default, not the reference writer's compact form)"
            state = VARIABLE
        elif stripped == ascii_compact:
            why = "non-ASCII names are written as \\u escapes (1 bit per such character is free)"
            state = VARIABLE
        else:
            ws = sum(stripped.count(c) for c in (b" ", b"\n", b"\t", b"\r")) - sum(compact.count(c) for c in (b" ", b"\n", b"\t", b"\r"))
            why = (f"the header JSON is not the compact encoding of its content: {len(stripped) - len(compact):+d} bytes, "
                   f"{ws:+d} whitespace characters (whitespace, escapes and number spellings are free)")
            state = ANOMALOUS if abs(len(stripped) - len(compact)) > 2 * n + 16 else VARIABLE
        out.append(Finding("safetensors.header.encoding", where, state, None, why))
    else:
        out.append(Finding("safetensors.header.encoding", where, CANONICAL, None, "the header is compact JSON with no free bytes"))
    out.append(Finding("safetensors.header.exact", where, CANONICAL if raw == canon_sorted else VARIABLE, 0,
                       "header bytes equal the canonical serialization of this content" if raw == canon_sorted else
                       ("header bytes equal a compact serialization in the stored tensor order" if raw == canon else
                        "header bytes differ from the canonical serialization"), "n/a"))
    return out
