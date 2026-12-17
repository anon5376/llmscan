"""What the UI needs to know about this computer: memory, disk, folders, and what a run will need."""

from __future__ import annotations

import os
import shutil
import string
import subprocess
import sys
from pathlib import Path

from llmscan import ops

MODEL_SUFFIXES = (".safetensors", ".gguf")
OUTPUT_NAMES = ("out", "output", "out_dir", "output_dir", "dest", "destination", "out_path", "output_path", "save")
MAX_ENTRIES = 2000


def memory() -> dict:
    """Total and available physical memory in bytes (None where the platform does not tell us)."""
    total = available = None
    try:
        if sys.platform.startswith("linux"):
            fields = {}
            with open("/proc/meminfo", encoding="ascii") as f:
                for line in f:
                    key, _, rest = line.partition(":")
                    fields[key] = int(rest.split()[0]) * 1024
            total, available = fields.get("MemTotal"), fields.get("MemAvailable")
        elif sys.platform == "win32":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (n, ctypes.c_ulonglong) for n in ("total", "avail", "tpf", "apf", "tv", "av", "aev")]

            status = Status(length=ctypes.sizeof(Status))
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                total, available = status.total, status.avail
        else:
            total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
            if sys.platform == "darwin":
                out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
                page = int(out.split("page size of")[1].split()[0])
                pages = {k.strip(): int(v.strip().rstrip(".")) for k, _, v in
                         (line.partition(":") for line in out.splitlines()[1:]) if v.strip().rstrip(".").isdigit()}
                available = page * sum(pages.get(k, 0) for k in ("Pages free", "Pages inactive", "Pages purgeable"))
    except Exception:  # noqa: BLE001 - an estimate we cannot make is reported as unknown, never as an error
        pass
    return {"total_bytes": total, "available_bytes": available}


def system() -> dict:
    return {"platform": sys.platform, "cpus": os.cpu_count(), "memory": memory(), "home": str(Path.home()),
            "separator": os.sep}


def tree_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size  # follows links: an HF snapshot is links into blobs
            except OSError:
                pass
    return total


def is_model_dir(path: Path) -> bool:
    try:
        with os.scandir(path) as it:
            for i, entry in enumerate(it):
                if entry.name.lower().endswith(MODEL_SUFFIXES):
                    return True
                if i > 500:
                    break
    except OSError:
        pass
    return False


def hf_models() -> list[dict]:
    """Models already in the local Hugging Face cache (nothing is downloaded)."""
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    hub = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub"))
    found = []
    try:
        repos = sorted(p for p in hub.iterdir() if p.name.startswith("models--"))
    except OSError:
        return found
    for repo in repos:
        try:
            snap = repo / "snapshots" / (repo / "refs" / "main").read_text().strip()
        except OSError:
            continue
        if snap.is_dir() and is_model_dir(snap):
            found.append({"name": repo.name[len("models--"):].replace("--", "/"), "path": str(snap)})
    return found


def places() -> list[dict]:
    out = [{"name": "Home", "path": str(Path.home())}]
    cwd = Path.cwd()
    if cwd != Path.home():
        out.append({"name": "Current folder", "path": str(cwd)})
    if sys.platform == "win32":
        out += [{"name": f"{d}:", "path": f"{d}:\\"} for d in string.ascii_uppercase if Path(f"{d}:\\").exists()]
    else:
        out.append({"name": "Computer", "path": "/"})
        if sys.platform == "darwin" and Path("/Volumes").is_dir():
            out.append({"name": "Volumes", "path": "/Volumes"})
    return out


def list_dir(path: str | None) -> dict:
    """One folder's entries for the in-page file chooser: names, sizes and which entries hold weights."""
    folder = Path(path).expanduser() if path else Path.home()
    if folder.is_file():
        folder = folder.parent
    try:
        folder = folder.resolve(strict=True)
        with os.scandir(folder) as it:
            raw = [e for e in it if not e.name.startswith(".")]
    except OSError as e:
        raise ops.OperationError(f"{folder}: {e.strerror or e}") from None
    entries = []
    for entry in raw:
        try:
            is_dir = entry.is_dir()
            item = {"name": entry.name, "path": str(folder / entry.name), "dir": is_dir}
            if is_dir:
                item["model"] = is_model_dir(Path(entry.path))
            else:
                item["bytes"] = entry.stat().st_size
                item["model"] = entry.name.lower().endswith(MODEL_SUFFIXES)
            entries.append(item)
        except OSError:
            continue
    entries.sort(key=lambda e: (not e["dir"], e["name"].lower()))
    return {"path": str(folder), "parent": None if folder.parent == folder else str(folder.parent),
            "model": is_model_dir(folder), "entries": entries[:MAX_ENTRIES], "truncated": len(entries) > MAX_ENTRIES}


def fmt_bytes(n: float | None) -> str:
    if n is None:
        return "unknown"
    for unit in ("bytes", "KB", "MB", "GB", "TB"):
        if n < 1000 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "bytes" or n >= 100 else f"{n:.1f} {unit}"
        n /= 1000
    return ""


def _existing_parent(path: Path) -> Path | None:
    for d in (path, *path.parents):
        if d.exists():
            return d
    return None


def estimate(op: ops.Operation, params: dict) -> dict:
    """What a run reads, what it would write, and whether this computer has room: before it starts.

    Generic, from the parameters alone: sizes of existing `path` inputs, free space where an
    output would go, the largest tensor of the first readable checkpoint, and physical memory.
    It never loads weights (checkpoint headers only), so it is cheap enough to call on every edit.
    """
    inputs, outputs, lines, warnings = [], [], [], []
    largest_tensor = None
    for p in op.params:
        value = params.get(p.name)
        if p.type != "path" or not isinstance(value, str) or not value.strip():
            continue
        path = Path(value).expanduser()
        if path.exists() and p.name not in OUTPUT_NAMES:
            item = {"param": p.name, "path": str(path), "bytes": tree_bytes(path)}
            if largest_tensor is None and (path.is_dir() and is_model_dir(path) or path.suffix.lower() in MODEL_SUFFIXES):
                try:
                    from llmscan.checkpoint import open_checkpoint
                    with open_checkpoint(path) as ckpt:
                        infos = list(ckpt.tensors.values())
                        item["tensors"] = len(infos)
                        item["weights_bytes"] = sum(t.nbytes for t in infos)
                        largest_tensor = max((t.nbytes for t in infos), default=0)
                except Exception:  # noqa: BLE001 - unreadable here means the operation will say why
                    pass
            inputs.append(item)
        elif op.writes:
            parent = _existing_parent(path.absolute())
            free = shutil.disk_usage(parent).free if parent else None
            outputs.append({"param": p.name, "path": str(path), "exists": path.exists(), "free_bytes": free})
    mem = memory()
    read = sum(i["bytes"] for i in inputs)
    if inputs:
        lines.append(f"Reads {fmt_bytes(read)} from disk.")
    biggest = max((i["bytes"] for i in inputs), default=0)
    if op.writes:
        if outputs:
            free = min((o["free_bytes"] for o in outputs if o["free_bytes"] is not None), default=None)
            if biggest:
                lines.append(f"Applying writes a new copy of about {fmt_bytes(biggest)}; "
                             f"{fmt_bytes(free)} is free there. The original is not changed.")
                if free is not None and free < biggest * 1.05:
                    warnings.append(f"Not enough free disk space for the result: about {fmt_bytes(biggest)} needed, "
                                    f"{fmt_bytes(free)} free.")
            for o in outputs:
                if o["exists"]:
                    warnings.append(f"{o['path']} already exists. Choose a new name; llmscan does not overwrite models.")
        elif biggest:
            lines.append(f"Applying writes a new copy of about {fmt_bytes(biggest)}. The original is not changed.")
    runs_model = any(r in ("torch", "transformers") for r in op.requires)
    weights = max((i.get("weights_bytes", i["bytes"]) for i in inputs), default=0)
    if runs_model and weights:
        lines.append(f"Runs the model, so it loads about {fmt_bytes(weights)} of weights into memory "
                     f"({fmt_bytes(mem['available_bytes'])} of {fmt_bytes(mem['total_bytes'])} available).")
        if mem["available_bytes"] is not None and weights > mem["available_bytes"]:
            warnings.append("This model is larger than the memory currently available; the run may be very slow or fail.")
    elif largest_tensor:
        lines.append(f"Works one tensor at a time; the largest is {fmt_bytes(largest_tensor)} on disk and can need several "
                     f"times that while it is worked on ({fmt_bytes(mem['available_bytes'])} of memory available).")
        if mem["available_bytes"] is not None and largest_tensor * 8 > mem["available_bytes"]:
            warnings.append("The largest tensor is close to the memory currently available.")
    return {"inputs": inputs, "outputs": outputs, "memory": mem, "largest_tensor_bytes": largest_tensor,
            "lines": lines, "warnings": warnings}
