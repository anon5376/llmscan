"""Shared pieces of the merge package: model paths, tensor selection, chunked reads, small writers."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import struct
from contextlib import ExitStack
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from llmscan import atomic, names, ops
from llmscan.checkpoint import open_checkpoint
from llmscan.io import encode
from llmscan.safetensors_io import FLOAT_DTYPES, Checkpoint, CheckpointError

CHUNK = 1 << 20  # elements per streamed block: 8 MiB as float64

SELECT_PARAMS = (
    ops.Param("include", "str", "comma-separated glob patterns of tensor names to act on (default: every float tensor)",
              advanced=True),
    ops.Param("exclude", "str", "comma-separated glob patterns of tensor names to leave alone", advanced=True),
    ops.Param("layers", "str", "layer indices to act on, e.g. '0-3,7' (default: all, and tensors outside the layer stack)",
              advanced=True),
    ops.Param("kinds", "str", "comma-separated matrix kinds to act on, e.g. 'q_proj,down_proj'", advanced=True),
)
WRITE_PARAMS = (
    ops.Param("out", "path", "output checkpoint (a new file, or a new directory for a model directory)"),
    ops.Param("dry_run", "bool", "report what would change without writing", default=False),
)


def resolve(spec: str) -> Path:
    """A local path, or an `org/name` Hugging Face id that is already in the local cache."""
    p = Path(spec).expanduser()
    if p.exists():
        return p
    if spec.count("/") == 1 and not spec.startswith((".", "~")):
        hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        repo = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub")) / ("models--" + spec.replace("/", "--"))
        ref = repo / "refs" / "main"
        if ref.is_file() and (snap := repo / "snapshots" / ref.read_text().strip()).is_dir():
            return snap
    raise ops.OperationError(f"{spec}: no such file or directory (and not a cached Hugging Face id)")


def open_model(spec: str) -> Checkpoint:
    try:
        return open_checkpoint(resolve(spec))
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None


def open_models(stack: ExitStack, specs: Iterable[str]) -> list[Checkpoint]:
    return [stack.enter_context(open_model(s)) for s in specs]


def as_list(value, what: str, kind=str) -> list:
    """A JSON list parameter; a bare string is also accepted as comma-separated values."""
    if value is None:
        return []
    if isinstance(value, str):
        value = [v.strip() for v in value.split(",") if v.strip()]
    if not isinstance(value, (list, tuple)):
        value = [value]
    try:
        return [kind(v) for v in value]
    except (TypeError, ValueError):
        raise ops.OperationError(f"{what}: expected a list of {kind.__name__}") from None


def _layer_set(text: str | None) -> set[int] | None:
    if not text:
        return None
    out: set[int] = set()
    try:
        for part in str(text).split(","):
            lo, _, hi = part.strip().partition("-")
            out.update(range(int(lo), int(hi or lo) + 1))
    except ValueError:
        raise ops.OperationError(f"layers: cannot parse {text!r}; use e.g. '0-3,7'") from None
    return out


class Selector:
    """Which tensors an operation acts on. Non-float tensors are never selected."""

    def __init__(self, p: dict, matrices_only: bool = False, skip_token_matrices: bool = False):
        self.include = as_list(p.get("include"), "include")
        self.exclude = as_list(p.get("exclude"), "exclude")
        self.layers = _layer_set(p.get("layers"))
        self.kinds = set(as_list(p.get("kinds"), "kinds")) or None
        self.matrices_only = matrices_only
        self.skip_token_matrices = skip_token_matrices and not self.include and not self.kinds

    def __call__(self, name: str, info) -> bool:
        if info.dtype not in FLOAT_DTYPES or info.numel == 0:
            return False
        if self.matrices_only and len(info.shape) != 2:
            return False
        kind = names.canonical_kind(names.kind_of(name))
        if self.skip_token_matrices and kind in names.TOKEN_MATRICES:
            return False
        if self.include and not any(fnmatch.fnmatchcase(name, g) for g in self.include):
            return False
        if any(fnmatch.fnmatchcase(name, g) for g in self.exclude):
            return False
        if self.layers is not None and names.layer_of(name) not in self.layers:
            return False
        if self.kinds is not None and kind not in self.kinds and names.kind_of(name) not in self.kinds:
            return False
        return True

    def describe(self) -> dict:
        return {k: (sorted(v) if isinstance(v, set) else v) for k, v in
                (("include", self.include), ("exclude", self.exclude), ("layers", self.layers), ("kinds", self.kinds)) if v}


def comparable(name: str, info, others: Iterable[Checkpoint]) -> str | None:
    """None when every other checkpoint holds `name` as a float tensor of the same shape, else why not."""
    for ck in others:
        t = ck.tensors.get(name)
        if t is None:
            return f"missing from {ck.path}"
        if t.shape != info.shape:
            return f"shape {list(t.shape)} in {ck.path}, {list(info.shape)} in the source"
        if t.dtype not in FLOAT_DTYPES:
            return f"dtype {t.dtype} in {ck.path}"
    return None


def chunks(cks: list[Checkpoint], name: str, chunk: int = CHUNK) -> Iterator[list[np.ndarray]]:
    """Aligned flat float64 blocks of one tensor from several checkpoints."""
    return zip(*(ck.iter_values(name, chunk) for ck in cks), strict=True)


def out_dtype(info) -> type:
    return np.float64 if info.dtype == "F64" else np.float32


def stable_seed(seed: int, *parts: str | int) -> int:
    h = hashlib.sha256(repr((seed, *parts)).encode()).digest()
    return int.from_bytes(h[:8], "little")


def gram_spectrum(d: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Singular values (descending) and singular vectors on the smaller side of matrix `d`.

    Returns (s, vectors, on_columns): `vectors[:, i]` is the i-th right singular vector when
    `on_columns`, else the i-th left one. Uses the float64 Gram matrix on the smaller side,
    accumulated in row blocks, so the extra memory is min(m, n)^2 doubles plus one block.
    Singular values below about 1e-8 of the largest are not resolved by a Gram matrix.
    """
    m, n = d.shape
    on_columns = n <= m
    k = min(m, n)
    g = np.zeros((k, k))
    if on_columns:
        step = max(1, CHUNK // max(1, n))
        for i in range(0, m, step):
            b = d[i:i + step].astype(np.float64, copy=False)
            g += b.T @ b
    else:
        step = max(1, CHUNK // max(1, m))
        for j in range(0, n, step):
            b = d[:, j:j + step].astype(np.float64, copy=False)
            g += b @ b.T
    w, v = np.linalg.eigh(g)
    order = np.argsort(w)[::-1]
    return np.sqrt(np.clip(w[order], 0, None)), v[:, order], on_columns


def spectrum_stats(s: np.ndarray) -> dict:
    """Rank summaries of a singular value spectrum."""
    e = s.astype(np.float64) ** 2
    total = float(e.sum())
    if total <= 0:
        return {"stable_rank": 0.0, "effective_rank": 0.0, "entropy_rank": 0.0, "rank_90": 0, "rank_99": 0}
    c = np.cumsum(e) / total
    p = e[e > 0] / total
    return {
        "stable_rank": total / float(e[0]),  # ||D||_F^2 / ||D||_2^2
        "effective_rank": total ** 2 / float((e ** 2).sum()),  # participation ratio of the energies
        "entropy_rank": float(np.exp(-(p * np.log(p)).sum())),
        "rank_90": int(np.searchsorted(c, 0.90) + 1),
        "rank_99": int(np.searchsorted(c, 0.99) + 1),
    }


def write_safetensors(path: Path, tensors: dict[str, np.ndarray], metadata: dict[str, str] | None = None) -> None:
    """Write a small new F32 safetensors file (adapters, statistics) atomically. Never overwrites."""
    if path.exists() or path.is_symlink():
        raise ops.OperationError(f"{path} already exists; llmscan never overwrites a file")
    header: dict = {"__metadata__": metadata} if metadata else {}
    offset = 0
    for name, a in tensors.items():
        header[name] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [offset, offset + a.size * 4]}
        offset += a.size * 4
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)

    def emit(tmp: Path) -> None:
        with tmp.open("wb") as f:
            f.write(struct.pack("<Q", len(raw)) + raw)
            for a in tensors.values():
                f.write(encode(a, "F32"))
            f.flush()
            os.fsync(f.fileno())

    path.parent.mkdir(parents=True, exist_ok=True)
    atomic.write(path, emit)


def rel(num: float, den: float) -> float:
    return num / den if den > 0 else (0.0 if num == 0 else float("inf"))
