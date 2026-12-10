"""Serialization checks: files that cannot be read as declared, shard indexes that disagree with the
shards, weight files a loader would silently ignore, and unexpected files in the model directory.

Peak memory: one safetensors header (at most 16 MiB) or one GGUF metadata section; hashing reads
1 MiB at a time.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from llmscan.gguf_io import GGUFCheckpoint
from llmscan.integrity.findings import EXACT, HEURISTIC, Finding
from llmscan.safetensors_io import CheckpointError, read_header

MAX_FILES = 20_000
WEIGHT_SUFFIXES = {".safetensors", ".gguf", ".bin", ".pt", ".pth", ".ckpt", ".h5", ".msgpack", ".onnx", ".npz"}
_EXECUTABLE_MAGIC = {b"\x7fELF": "ELF executable or shared library", b"MZ": "Windows executable",
                     b"\xcf\xfa\xed\xfe": "Mach-O executable", b"\xca\xfe\xba\xbe": "Mach-O or Java class file",
                     b"#!": "script with an interpreter line"}
_SCRIPT_SUFFIXES = {".sh", ".bat", ".cmd", ".ps1", ".exe", ".dll", ".so", ".dylib", ".js", ".vbs", ".jar", ".scr"}
_LFS = b"version https://git-lfs.github.com/spec/"


def list_files(root: Path) -> tuple[list[Path], bool]:
    """Regular files under a model directory (not following links out of it), and whether the listing was cut."""
    if root.is_file():
        return [root], False
    out: list[Path] = []
    for directory, subdirs, names in os.walk(root):
        subdirs[:] = sorted(d for d in subdirs if d not in (".git", ".cache", "__pycache__"))
        for name in sorted(names):
            out.append(Path(directory) / name)
            if len(out) >= MAX_FILES:
                return out, True
    return out, False


def sha256(path: Path, job=None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
            if job is not None:
                job.check()
    return digest.hexdigest()


def _unreadable(shown: str, error: Exception) -> Finding:
    return Finding(
        "serialization.unreadable", "high", "A weight file cannot be read as its format declares", shown,
        {"error": str(error)}, 0.9, EXACT,
        ["An interrupted or partial download.", "Disk or transfer corruption.",
         "A file crafted to make loaders read outside the declared tensors; do not load it until it is replaced."])


def weight_files(root: Path, files: list[Path]) -> tuple[list[Finding], dict]:
    """Read every weight container's header on its own, so one bad shard does not hide the others."""
    out: list[Finding] = []
    headers: dict[str, dict] = {}
    for path in files:
        shown = str(path.relative_to(root)) if path != root else path.name
        suffix = path.suffix.lower()
        try:
            with path.open("rb") as f:
                head = f.read(len(_LFS))
        except OSError as e:
            out.append(_unreadable(shown, e))
            continue
        if suffix in WEIGHT_SUFFIXES and head.startswith(_LFS):
            out.append(Finding(
                "serialization.lfs_pointer", "medium", "A weight file is a Git LFS pointer, not the weights", shown,
                {"size": path.stat().st_size}, 0.9, EXACT,
                ["The repository was cloned without git-lfs; the real file was never downloaded."]))
            continue
        if suffix == ".safetensors":
            try:
                headers[shown] = read_header(path)
            except (CheckpointError, OSError, ValueError) as e:
                out.append(_unreadable(shown, e))
        elif suffix == ".gguf":
            try:
                GGUFCheckpoint(path).close()
            except (CheckpointError, OSError, ValueError) as e:
                out.append(_unreadable(shown, e))
    return out, headers


def shard_index(root: Path, headers: dict[str, dict]) -> list[Finding]:
    """Compare *.safetensors.index.json with what the shard files contain."""
    out: list[Finding] = []
    top = {name: h for name, h in headers.items() if "/" not in name and os.sep not in name}
    indexes = sorted(root.glob("*.safetensors.index.json"))
    single = "model.safetensors" in top
    for index in indexes:
        try:
            data = json.loads(index.read_text(encoding="utf-8"))
            weight_map = data["weight_map"]
            if not isinstance(weight_map, dict):
                raise ValueError("weight_map is not an object")
        except (OSError, ValueError, KeyError, TypeError) as e:
            out.append(Finding("serialization.index_unreadable", "high", "The shard index cannot be parsed", index.name,
                               {"error": str(e)}, 0.8, EXACT, ["An interrupted download."]))
            continue
        listed = sorted({str(f) for f in weight_map.values()})
        absent = [f for f in listed if not (root / f).is_file()]
        wrong, missing = [], []
        for tensor, fname in weight_map.items():
            if fname in top and tensor not in top[fname]:
                elsewhere = [n for n, h in top.items() if tensor in h]
                (wrong if elsewhere else missing).append({"tensor": tensor, "index": fname, "found_in": elsewhere})
        indexed = set(weight_map)
        unlisted = sorted(t for f in listed if f in top for t in top[f] if t not in indexed)
        evidence = {k: v for k, v in {
            "shards_missing": absent, "tensors_in_another_shard": wrong[:20], "tensors_missing": missing[:20],
            "tensors_not_in_index": unlisted[:20]}.items() if v}
        if evidence:
            evidence["counts"] = {"shards_missing": len(absent), "tensors_in_another_shard": len(wrong),
                                  "tensors_missing": len(missing), "tensors_not_in_index": len(unlisted)}
            out.append(Finding(
                "serialization.index_mismatch", "high", "The shard index disagrees with the shard files", index.name,
                evidence, 0.8, EXACT,
                ["Shards from two different uploads or revisions mixed in one directory.",
                 "An incomplete download.",
                 "Tensors absent from the index are skipped by some loaders and read by others, so two tools can "
                 "load different models from the same directory."]))
        total = (data.get("metadata") or {}).get("total_size")
        stored = sum(t.nbytes for f in listed if f in top for t in top[f].values())
        if isinstance(total, int) and not absent and total != stored and not evidence:
            out.append(Finding(
                "serialization.index_size", "low", "The shard index records a different total size than the shards hold",
                index.name, {"index_total_size": total, "stored_tensor_bytes": stored}, 0.2, EXACT,
                ["The field counts parameters in memory, where tied tensors are counted once and dtypes may differ."]))
        stray = sorted(n for n in top if n not in listed and n != "model.safetensors"
                       and (n.startswith("model-") or n.startswith("model.")))
        if single:
            out.append(Finding(
                "serialization.shadowed_shards", "medium",
                "The directory holds both model.safetensors and a shard index; loaders read only one of them",
                "model.safetensors",
                {"index": index.name, "shards": listed[:20], "same_tensor_names": sorted(
                    set(top["model.safetensors"])) == sorted(indexed)}, 0.5, EXACT,
                ["Leftover files from converting between single-file and sharded layouts.",
                 "transformers and llmscan read model.safetensors first; other tools may read the shards, so the "
                 "two sets of weights should be compared (compare.scan) before trusting either."]))
        elif stray:
            out.append(Finding(
                "serialization.stray_shard", "medium", "Weight files are present that the shard index does not list",
                ", ".join(stray[:5]), {"files": stray[:20]}, 0.5, EXACT,
                ["Leftover shards from an earlier upload with a different shard count."]))
    return out


def formats(root: Path, files: list[Path]) -> list[Finding]:
    """Several weight formats side by side, executables and links."""
    out: list[Finding] = []
    top_weights = sorted(f.name for f in files if f.parent == root and f.suffix.lower() in WEIGHT_SUFFIXES)
    families = {
        "safetensors": [f for f in top_weights if f.endswith(".safetensors") and f.startswith("model")],
        "pytorch pickle": [f for f in top_weights if f.startswith("pytorch_model") and f.endswith(".bin")],
        "tensorflow": [f for f in top_weights if f.endswith(".h5")], "flax": [f for f in top_weights if f.endswith(".msgpack")],
    }
    present = {k: v for k, v in families.items() if v}
    if len(present) > 1:
        out.append(Finding(
            "serialization.multiple_formats", "low",
            "The same model is stored in several weight formats; which one loads depends on the tool and its options",
            ", ".join(sorted(present)), {k: v[:5] for k, v in present.items()}, 0.1, EXACT,
            ["Publishers keep older formats for compatibility. Only the safetensors and GGUF files were analysed "
             "numerically; another format can hold different weights."]))
    odd = []
    for path in files:
        shown = str(path.relative_to(root)) if path != root else path.name
        if path.is_symlink():
            target = os.path.realpath(path)
            if not target.startswith(os.path.realpath(root) + os.sep) and "/blobs/" not in target.replace(os.sep, "/"):
                odd.append({"file": shown, "what": f"symbolic link to {target}"})
            continue
        try:
            with path.open("rb") as f:
                head = f.read(4)
        except OSError:
            continue
        kind = next((v for k, v in _EXECUTABLE_MAGIC.items() if head.startswith(k)), None)
        if kind and (kind != "script with an interpreter line" or path.suffix != ".py"):
            odd.append({"file": shown, "what": kind})
        elif path.suffix.lower() in _SCRIPT_SUFFIXES:
            odd.append({"file": shown, "what": f"{path.suffix} file"})
    if odd:
        out.append(Finding(
            "files.executable", "medium", "The model directory contains executable files or links leaving it",
            f"{len(odd)} files", {"files": odd[:30], "count": len(odd)}, 0.4, HEURISTIC,
            ["Helper scripts for conversion or serving, and compiled tokenizer libraries, are sometimes published "
             "with a model. Nothing loads them automatically; do not run them unread."]))
    return out
