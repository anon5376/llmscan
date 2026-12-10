"""Read single-file GGUF checkpoints lazily: parse the header, mmap tensor bytes on demand.

No `gguf` package: the format is a little-endian header (magic, version, counts), a
key/value metadata block, one info record per tensor, then the tensor data section, which
starts at the next multiple of `general.alignment`. GGUF lists dims fastest-varying first, so
a PyTorch weight [out, in] is stored as dims [in, out]; `TensorInfo.shape` is the reversed
(row-major) shape, as in safetensors.

Quantized tensors (`llmscan.io.ggml_quants.DECODERS`) are dequantized block by block: a stored
row is a whole number of blocks, so any row range or value range decodes on its own and peak
memory is one piece (`iter_float32`), not one tensor. `hf_names` maps each stored name to the
Hugging Face name of the same weight when the architecture's layout is known.
"""

from __future__ import annotations

import math
import mmap
import re
import struct
from pathlib import Path

import numpy as np

from llmscan.io import ggml_quants
from llmscan.io.names import gguf_to_hf, row_orders
from llmscan.safetensors_io import FLOAT32_CHUNK, FLOAT_DTYPES, Checkpoint, CheckpointError, TensorInfo

MAGIC = b"GGUF"
VERSIONS = (2, 3)
DEFAULT_ALIGNMENT = 32
MAX_ARRAY_DEPTH = 32
MAX_DIMS = 4  # GGML_MAX_DIMS
MAX_STRING_BYTES = 16 * 1024 * 1024
MAX_ARRAY_ELEMENTS = 4_000_000
MAX_KV = 100_000
MAX_TENSORS = 300_000
MAX_DECODED_BYTES = 512 * 1024 * 1024

# ggml type id -> (name, elements per block, bytes per block)
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 30: ("BF16", 1, 2),
    2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    # no decoder: listed, hashed and copied as bytes
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 29: ("IQ1_M", 256, 56),
    20: ("IQ4_NL", 32, 18), 23: ("IQ4_XS", 256, 136), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
    24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
}
GGML_IDS = {name: (type_id, block, size) for type_id, (name, block, size) in GGML_TYPES.items()}

# metadata value type id -> struct format; 8 (string) and 9 (array) are handled separately
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
STRING, ARRAY = 8, 9

SPLIT_NAME = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)


class _Reader:
    """A bounds-checked cursor over the mapped file."""

    def __init__(self, mm: mmap.mmap, path: Path):
        self.mm, self.path, self.pos = mm, path, 0
        self.decoded_bytes = 0

    def charge(self, size: int) -> None:
        if size > MAX_DECODED_BYTES - self.decoded_bytes:
            raise CheckpointError(f"{self.path}: decoded GGUF header exceeds the {MAX_DECODED_BYTES}-byte limit")
        self.decoded_bytes += size

    def take(self, fmt: str):
        size = struct.calcsize(fmt)
        self.need(size)
        (v,) = struct.unpack_from(fmt, self.mm, self.pos)
        self.pos += size
        return v

    def need(self, n: int) -> None:
        if n > len(self.mm) - self.pos:
            raise CheckpointError(f"{self.path}: truncated GGUF (needs {n} bytes at offset {self.pos})")

    def string(self) -> str:
        n = self.take("<Q")
        self.need(n)
        if n > MAX_STRING_BYTES:
            raise CheckpointError(f"{self.path}: GGUF string length {n} exceeds the {MAX_STRING_BYTES}-byte limit")
        self.charge(64 + 4 * n)
        raw = self.mm[self.pos:self.pos + n]
        self.pos += n
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            raise CheckpointError(f"{self.path}: invalid UTF-8 string at offset {self.pos - n}") from None

    def value(self, vtype: int, depth: int = 0):
        if vtype in SCALARS:
            self.charge(32)
            return self.take("<" + SCALARS[vtype])
        if vtype == STRING:
            return self.string()
        if vtype != ARRAY:
            raise CheckpointError(f"{self.path}: unknown metadata value type {vtype}")
        if depth >= MAX_ARRAY_DEPTH:
            raise CheckpointError(f"{self.path}: metadata arrays nested deeper than {MAX_ARRAY_DEPTH}")
        elem, count = self.take("<I"), self.take("<Q")
        if elem not in SCALARS and elem not in (STRING, ARRAY):
            raise CheckpointError(f"{self.path}: unknown metadata array element type {elem}")
        if elem in SCALARS:
            width = struct.calcsize("<" + SCALARS[elem])
            self.need(count * width)
            if count > MAX_ARRAY_ELEMENTS:
                raise CheckpointError(f"{self.path}: metadata array length {count} exceeds the {MAX_ARRAY_ELEMENTS}-element limit")
            # Scalar objects plus list slots (32 bytes), and temporary tuple slots (8).
            self.charge(128 + count * 40)
            fmt = f"<{count}{SCALARS[elem]}"
            out = list(struct.unpack_from(fmt, self.mm, self.pos))
            self.pos += struct.calcsize(fmt)
            return out
        minimum = 8 if elem == STRING else 12
        self.need(count * minimum)
        if count > MAX_ARRAY_ELEMENTS:
            raise CheckpointError(f"{self.path}: metadata array length {count} exceeds the {MAX_ARRAY_ELEMENTS}-element limit")
        self.charge(64 + count * 8)
        return [self.value(elem, depth + 1) for _ in range(count)]


def split_message(path: Path, metadata: dict | None = None) -> str | None:
    count = (metadata or {}).get("split.count", 1)
    if SPLIT_NAME.search(path.name) or (isinstance(count, int) and count > 1):
        return f"{path}: split GGUF files are not supported yet; merge the shards into a single file first"
    return None


def _read_gguf(mm: mmap.mmap, path: Path) -> tuple[dict, dict[str, TensorInfo], dict]:
    """Parse the header of a mapped GGUF file into (metadata, tensors, layout). `layout` holds
    what a writer needs to reproduce the file: version, alignment, the data section start and
    the byte span of every metadata record."""
    r = _Reader(mm, path)
    if r.take("<4s") != MAGIC:
        raise CheckpointError(f"{path}: not a GGUF file (bad magic)")
    version = r.take("<I")
    if version not in VERSIONS:
        if struct.unpack(">I", struct.pack("<I", version))[0] in VERSIONS:
            raise CheckpointError(f"{path}: big-endian GGUF is not supported")
        raise CheckpointError(f"{path}: unsupported GGUF version {version} (supported: {', '.join(map(str, VERSIONS))})")
    tensor_count, kv_count = r.take("<Q"), r.take("<Q")
    if kv_count > MAX_KV:
        raise CheckpointError(f"{path}: metadata entry count {kv_count} exceeds the {MAX_KV}-entry limit")
    if tensor_count > MAX_TENSORS:
        raise CheckpointError(f"{path}: tensor count {tensor_count} exceeds the {MAX_TENSORS}-tensor limit")

    metadata: dict = {}
    spans: dict[str, tuple[int, int]] = {}
    r.charge(kv_count * 128)
    for _ in range(kv_count):
        begin = r.pos
        key = r.string()
        if key in metadata:
            raise CheckpointError(f"{path}: duplicate metadata key {key!r}")
        metadata[key] = r.value(r.take("<I"))
        spans[key] = (begin, r.pos)
    if message := split_message(path, metadata):
        raise CheckpointError(message)
    alignment = metadata.get("general.alignment", DEFAULT_ALIGNMENT)
    if not isinstance(alignment, int) or isinstance(alignment, bool) or alignment <= 0:
        raise CheckpointError(f"{path}: invalid general.alignment {alignment!r}")

    records = []
    r.charge(tensor_count * 512)
    for _ in range(tensor_count):
        name = r.string()
        n_dims = r.take("<I")
        if n_dims > MAX_DIMS:
            raise CheckpointError(f"{path}: tensor {name} has {n_dims} dims; GGML supports at most {MAX_DIMS}")
        r.need(n_dims * 8)
        r.charge(64 + n_dims * 32)
        dims = [r.take("<Q") for _ in range(n_dims)]
        ggml_type, offset = r.take("<I"), r.take("<Q")
        records.append((name, dims, ggml_type, offset))

    data_start = -(-r.pos // alignment) * alignment
    size = len(mm)
    tensors: dict[str, TensorInfo] = {}
    for name, dims, ggml_type, offset in records:
        if ggml_type not in GGML_TYPES:
            raise CheckpointError(f"{path}: tensor {name} has unsupported ggml type id {ggml_type}")
        dtype, block, block_bytes = GGML_TYPES[ggml_type]
        if 0 in dims:
            raise CheckpointError(f"{path}: tensor {name} has a zero-width dimension {dims}")
        if block > 1 and not dims:
            raise CheckpointError(f"{path}: quantized tensor {name} has no dimensions")
        if dims and dims[0] % block:
            raise CheckpointError(f"{path}: tensor {name} has row width {dims[0]}, not a multiple of the {dtype} block size {block}")
        if offset % alignment:
            raise CheckpointError(f"{path}: tensor {name} offset {offset} is not a multiple of the alignment {alignment}")
        numel = math.prod(dims)
        start = data_start + offset
        end = start + numel // block * block_bytes
        if end > size:
            raise CheckpointError(f"{path}: tensor {name} lies outside the file")
        if name in tensors:
            raise CheckpointError(f"{path}: tensor {name} appears twice")
        tensors[name] = TensorInfo(name, dtype, tuple(reversed(dims)), path, start, end)
    ordered = sorted(tensors.values(), key=lambda t: t.start)
    for a, b in zip(ordered, ordered[1:]):
        if b.start < a.end:
            raise CheckpointError(f"{path}: tensors {a.name} and {b.name} overlap")
    layout = {"version": version, "alignment": alignment, "data_start": data_start, "kv_spans": spans}
    return metadata, tensors, layout


def read_gguf(mm: mmap.mmap, path: Path) -> tuple[dict, dict[str, TensorInfo], dict]:
    try:
        return _read_gguf(mm, path)
    except RecursionError:
        raise CheckpointError(f"{path}: metadata arrays nested deeper than {MAX_ARRAY_DEPTH}") from None


class GGUFCheckpoint(Checkpoint):
    """One GGUF file. Nothing is read until a tensor is requested."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if message := split_message(self.path):
            raise CheckpointError(message)
        if not self.path.is_file():
            raise CheckpointError(f"{self.path}: no such file")
        self.files = [self.path]
        self.ignored: dict[str, str] = {}
        self._maps: dict[Path, tuple[int, mmap.mmap]] = {}
        if self.path.stat().st_size == 0:
            raise CheckpointError(f"{self.path}: empty file")
        with self.path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            self.metadata, self.tensors, self.layout = read_gguf(mm, self.path)
        arch = self.metadata.get("general.architecture")
        arch = arch if isinstance(arch, str) else None
        self.hf_names: dict[str, str] = gguf_to_hf(self.tensors, arch)
        # stored name -> for each Hugging Face row, the stored row that holds it (llama q/k only)
        self.row_order: dict[str, np.ndarray] = row_orders(
            self.hf_names, {n: t.shape[0] for n, t in self.tensors.items() if t.shape}, arch,
            self.metadata.get(f"{arch}.attention.head_count"), self.metadata.get(f"{arch}.attention.head_count_kv"),
            "hf")

    def iter_hf_float32(self, name: str, chunk: int = FLOAT32_CHUNK):
        if name in self.row_order:
            return self.iter_rows_float32(name, self.row_order[name], chunk)
        return self.iter_float32(name, chunk)

    def decodable(self, dtype: str) -> bool:
        return dtype in FLOAT_DTYPES or dtype in ggml_quants.DECODERS

    def block_values(self, dtype: str) -> int:
        return GGML_IDS[dtype][1]

    def _decode(self, t: TensorInfo, lo: int, hi: int) -> np.ndarray:
        if t.dtype in FLOAT_DTYPES:
            return super()._decode(t, lo, hi)
        if t.dtype not in ggml_quants.DECODERS:
            raise CheckpointError(f"{t.name}: {t.dtype} dequantization not supported yet")
        _, block, size = GGML_IDS[t.dtype]
        with self._buffer(t, t.start + lo // block * size, t.start + hi // block * size) as buf:
            return ggml_quants.decode(t.dtype, np.frombuffer(buf, dtype=np.uint8)).reshape(-1)

    def to_float32(self, name: str) -> np.ndarray:
        dtype = self.tensors[name].dtype
        if not self.decodable(dtype):
            raise CheckpointError(f"{name}: {dtype} dequantization not supported yet")
        return super().to_float32(name)
