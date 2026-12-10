"""Build GGUF headers and write an edited copy of a GGUF file.

A GGUF file is a header (magic, version, counts, metadata records, tensor records), padding to
the alignment, then each tensor's bytes padded to the alignment. `build_header` assembles the
header from already-encoded metadata records, so records taken from another file are copied
bit for bit and their value types never change. `write_like_gguf` keeps the source header as
is and re-encodes only the tensors the edit returns, in their stored type.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

import numpy as np

from llmscan.io import ggml_quants
from llmscan.safetensors_io import FLOAT_DTYPES, FP8_TABLES, CheckpointError

GGUF_VERSION = 3
ENCODE_CHUNK = 1 << 20  # values quantized per step when a whole tensor is re-encoded
U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 = 4, 5, 6, 7, 8, 9, 10, 11, 12
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", U32: "<I", I32: "<i", F32: "<f", BOOL: "<?", U64: "<Q", I64: "<q", F64: "<d"}

# `general.file_type` (llama.cpp's LLAMA_FTYPE) for a file whose weight matrices use one type
FILE_TYPES = {
    "F32": 0, "F16": 1, "Q4_0": 2, "Q4_1": 3, "Q8_0": 7, "Q5_0": 8, "Q5_1": 9, "Q2_K": 10,
    "Q3_K": 11, "Q4_K": 14, "Q5_K": 16, "Q6_K": 18, "BF16": 32,
}


def _string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _infer(value) -> int:
    if isinstance(value, bool):
        return BOOL
    if isinstance(value, int):
        return U32 if 0 <= value < 1 << 32 else I32 if -(1 << 31) <= value < 0 else U64 if value > 0 else I64
    if isinstance(value, float):
        return F32
    if isinstance(value, str):
        return STRING
    if isinstance(value, (list, tuple)):
        return ARRAY
    raise CheckpointError(f"cannot store {type(value).__name__} as GGUF metadata")


def _value(vtype: int, value) -> bytes:
    if vtype == STRING:
        return _string(value)
    if vtype == ARRAY:
        kinds = {_infer(v) for v in value} or {U32}
        if kinds <= {U32, I32, U64, I64} and len(kinds) > 1:
            kinds = {I64}
        if len(kinds) != 1:
            raise CheckpointError("GGUF metadata arrays must hold one value type")
        (elem,) = kinds
        return struct.pack("<IQ", elem, len(value)) + b"".join(_value(elem, v) for v in value)
    return struct.pack(_SCALAR[vtype], value)


def kv_record(key: str, value, vtype: int | None = None) -> bytes:
    """One encoded metadata record. The value type is inferred (int -> uint32, float -> float32)
    unless `vtype` gives the GGUF value type id."""
    vtype = _infer(value) if vtype is None else vtype
    return _string(key) + struct.pack("<I", vtype) + _value(vtype, value)


def stored_nbytes(dtype: str, numel: int) -> int:
    from llmscan.gguf_io import GGML_IDS
    _, block, size = GGML_IDS[dtype]
    return numel // block * size


def build_header(records: list[bytes], tensors: list[tuple[str, str, tuple[int, ...], int]],
                 alignment: int = 32, version: int = GGUF_VERSION) -> tuple[bytes, list[int]]:
    """The file's bytes up to the data section, and each tensor's padding after its data.

    `tensors` are (name, ggml type name, row-major shape, stored byte count) in file order."""
    from llmscan.gguf_io import GGML_IDS
    head = [b"GGUF", struct.pack("<IQQ", version, len(tensors), len(records)), *records]
    pads, offset = [], 0
    for name, dtype, shape, nbytes in tensors:
        head.append(_string(name) + struct.pack("<I", len(shape)))
        head.append(b"".join(struct.pack("<Q", d) for d in reversed(shape)))
        head.append(struct.pack("<IQ", GGML_IDS[dtype][0], offset))
        pads.append(-nbytes % alignment)
        offset += nbytes + pads[-1]
    raw = b"".join(head)
    return raw + b"\0" * (-len(raw) % alignment), pads


def encode_values(values: np.ndarray, dtype: str, search: bool = True) -> bytes:
    """Bytes of flat float values stored as `dtype`: a float type, an 8-bit float or a GGML
    quantization. Quantized types need a whole number of blocks."""
    from llmscan.io.writer import encode
    if dtype in FLOAT_DTYPES:
        return encode(values, dtype)
    if dtype in FP8_TABLES:
        return encode_fp8(values, dtype)
    if dtype not in ggml_quants.ENCODERS:
        raise CheckpointError(f"cannot write values as {dtype}")
    if values.size % ggml_quants.BLOCK_TYPES[dtype][1]:
        raise CheckpointError(f"{dtype} needs a multiple of {ggml_quants.BLOCK_TYPES[dtype][1]} values")
    return ggml_quants.encode(dtype, values, search).tobytes()


_FP8_SORTED: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def encode_fp8(values: np.ndarray, dtype: str) -> bytes:
    """Round to the nearest representable 8-bit float (ties to the even code), saturating at
    the largest finite value; NaN stays NaN."""
    if dtype not in _FP8_SORTED:
        table = FP8_TABLES[dtype].astype(np.float64)
        codes = np.array([c for c in range(256) if np.isfinite(table[c]) and not (c == 0x80)], dtype=np.uint8)
        order = np.argsort(table[codes], kind="stable")
        _FP8_SORTED[dtype] = table[codes][order], codes[order]
    grid, codes = _FP8_SORTED[dtype]
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    nan = np.isnan(x)
    x = np.clip(np.where(nan, 0.0, x), grid[0], grid[-1])
    hi = np.clip(np.searchsorted(grid, x), 1, len(grid) - 1)
    lo = hi - 1
    below, above = x - grid[lo], grid[hi] - x
    pick_hi = (above < below) | ((above == below) & (codes[hi] % 2 == 0))
    out = np.where(pick_hi, codes[hi], codes[lo]).astype(np.uint8)
    negative_zero = (out == 0) & np.signbit(np.asarray(values, dtype=np.float64).reshape(-1))
    out[negative_zero] = 0x80
    if nan.any():
        out[nan] = int(np.flatnonzero(np.isnan(FP8_TABLES[dtype]))[0])
    return out.tobytes()


def write_gguf_copy(source, dest: Path, edit, changed: list[str], progress) -> None:
    """Write `source` (a GGUFCheckpoint) to `dest` with `edit` applied. Header, metadata, tensor
    order, types and padding are the source's; kept tensors are copied byte for byte."""
    from llmscan.io.writer import COPY_CHUNK
    infos = sorted(source.tensors.values(), key=lambda t: t.start)
    file = source.files[0]
    size = file.stat().st_size
    with file.open("rb") as src, dest.open("wb") as f:
        def copy(start: int, end: int) -> None:
            src.seek(start)
            while start < end:
                data = src.read(min(COPY_CHUNK, end - start))
                if not data:
                    raise CheckpointError(f"{file}: file shrank while it was being copied")
                f.write(data)
                start += len(data)

        pos = 0
        for t in infos:
            copy(pos, t.start)  # header, or the padding after the previous tensor
            values = edit(t.name, t, source)
            if values is None:
                copy(t.start, t.end)
            else:
                values = np.asarray(values)
                if values.shape != t.shape:
                    raise CheckpointError(f"{t.name}: edit returned shape {values.shape}, stored shape is {t.shape}")
                if t.dtype not in FLOAT_DTYPES and t.dtype not in ggml_quants.ENCODERS:
                    raise CheckpointError(f"cannot write edited values as {t.dtype}")
                flat = values.reshape(-1)
                for lo in range(0, flat.size, ENCODE_CHUNK):
                    f.write(encode_values(flat[lo:lo + ENCODE_CHUNK], t.dtype))
                changed.append(t.name)
            pos = t.end
            progress(t)
        copy(pos, size)
        f.flush()
        os.fsync(f.fileno())
