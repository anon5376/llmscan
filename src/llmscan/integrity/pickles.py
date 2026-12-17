"""Static inspection of pickle files. Nothing is ever unpickled.

A pickle is a program: loading one can call any importable function. The scan walks the opcode
stream with `pickletools`, lists every global the pickle would import, and sorts those into what
ordinary weight files need, what can run commands, and the rest. Peak memory: one opcode argument
(the weight data in a PyTorch archive is stored outside the pickle stream and is not read).
"""

from __future__ import annotations

import io
import pickletools
import zipfile
from pathlib import Path

from llmscan.integrity.findings import EXACT, HEURISTIC, Finding

SUFFIXES = {".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt", ".joblib", ".dat", ".p"}
MAX_PICKLE_BYTES = 256 << 20  # opcode stream scanned per pickle; weights live outside it
MAX_MEMBERS = 10_000

# Module prefixes that tensor checkpoints legitimately import.
_SAFE_MODULES = ("torch", "collections", "numpy", "_codecs", "copyreg", "transformers", "tokenizers", "argparse",
                 "pytorch_lightning", "lightning", "omegaconf", "typing", "datetime", "pathlib", "enum", "fractions")
_SAFE_BUILTINS = {"set", "frozenset", "dict", "list", "tuple", "int", "float", "bool", "str", "bytes", "bytearray",
                  "complex", "slice", "range", "object", "getattr_static", "print", "len"}
# Globals that execute code, start processes, touch the network or the file system, or reach those indirectly.
_DANGEROUS_MODULES = ("os", "posix", "nt", "subprocess", "sys", "socket", "shutil", "runpy", "importlib", "pickle",
                      "_pickle", "marshal", "ctypes", "webbrowser", "requests", "urllib", "http", "ftplib", "pty",
                      "commands", "code", "codeop", "pip", "asyncio", "multiprocessing", "threading", "tempfile",
                      "operator", "functools", "types", "zipfile", "tarfile", "glob", "io", "builtins", "__builtin__",
                      "pydoc", "timeit", "trace", "pdb", "bdb", "smtplib", "telnetlib", "ssl", "platform", "signal")
_DANGEROUS_NAMES = {("torch", "load"), ("torch.serialization", "load"), ("torch.hub", "load"),
                    ("torch.hub", "load_state_dict_from_url"), ("numpy", "load"), ("numpy.testing._private.utils", "runstring"),
                    ("torch.storage", "_load_from_bytes"), ("torch._utils", "_load_from_bytes")}


def _classify(module: str, name: str) -> str:
    root = module.split(".")[0]
    if (module, name) in _DANGEROUS_NAMES:
        return "dangerous"
    if root in ("builtins", "__builtin__"):
        return "safe" if name in _SAFE_BUILTINS else "dangerous"
    if root in _DANGEROUS_MODULES:
        return "dangerous"
    return "safe" if root in _SAFE_MODULES else "unknown"


def _globals(stream) -> tuple[list[tuple[str, str]], int, str | None]:
    """(module, name) of every import in the consecutive pickles at the start of `stream`,
    the number of pickles read, and the parse error that ended reading (None at a clean end)."""
    found: list[tuple[str, str]] = []
    pickles, error = 0, None
    while True:
        strings: list[object] = []  # values recently pushed, to resolve STACK_GLOBAL
        memo: dict[int, object] = {}
        start = stream.tell()
        try:
            ops = 0
            for op, arg, pos in pickletools.genops(stream):
                ops += 1
                if pos is not None and pos - start > MAX_PICKLE_BYTES:
                    return found, pickles, f"stopped after {MAX_PICKLE_BYTES} bytes of opcodes"
                name = op.name
                if name in ("GLOBAL", "INST"):
                    module, _, attr = str(arg).partition(" ")
                    found.append((module, attr))
                    strings.append(None)
                elif name == "STACK_GLOBAL":
                    module, attr = (strings[-2:] + [None, None])[:2] if len(strings) >= 2 else (None, None)
                    found.append((str(module) if isinstance(module, str) else "?",
                                  str(attr) if isinstance(attr, str) else "?"))
                    strings.append(None)
                elif name in ("SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "STRING", "BINSTRING",
                              "SHORT_BINSTRING"):
                    strings.append(arg)
                elif name == "MEMOIZE":
                    memo[len(memo)] = strings[-1] if strings else None
                elif name in ("BINPUT", "LONG_BINPUT", "PUT"):
                    memo[int(arg)] = strings[-1] if strings else None
                elif name in ("BINGET", "LONG_BINGET", "GET"):
                    strings.append(memo.get(int(arg)))
                del strings[:-8]
            if ops == 0:
                break
            pickles += 1
        except Exception as e:  # pickletools raises ValueError and others on a malformed stream
            if pickles == 0 or found and stream.tell() - start > 2:
                error = f"{type(e).__name__}: {e}"
            break
        if not stream.read(1):
            break
        stream.seek(-1, io.SEEK_CUR)
    return found, pickles, error


def _looks_like_pickle(head: bytes) -> bool:
    return len(head) >= 2 and head[0] == 0x80 and 1 <= head[1] <= 5


def scan_file(path: Path, shown: str) -> tuple[list[Finding], dict | None]:
    """Findings for one file plus a summary of what it imports, or (.., None) if it is not a pickle."""
    streams: list[tuple[str, object]] = []
    findings: list[Finding] = []
    archive = None
    try:
        with path.open("rb") as f:
            head = f.read(4)
        if head[:2] == b"PK":
            archive = zipfile.ZipFile(path)
            members = [m for m in archive.infolist() if m.filename.endswith((".pkl", ".pickle"))][:MAX_MEMBERS]
            streams = [(f"{shown}:{m.filename}", m) for m in members]
        elif _looks_like_pickle(head):
            streams = [(shown, None)]
        else:
            return [], None
    except (OSError, zipfile.BadZipFile) as e:
        return [Finding("pickle.unreadable", "medium", "A weight archive could not be opened for inspection", shown,
                        {"error": str(e)}, 0.6, HEURISTIC,
                        ["An interrupted download leaves a truncated archive."])], None
    imports: dict[tuple[str, str], str] = {}
    try:
        for label, member in streams:
            with (archive.open(member) if member is not None else path.open("rb")) as raw:
                stream = io.BufferedReader(raw) if member is not None else raw
                if member is not None:  # zip members are not seekable backwards; read the small pickle whole
                    stream = io.BytesIO(raw.read(MAX_PICKLE_BYTES))
                found, count, error = _globals(stream)
            for g in found:
                imports[g] = _classify(*g)
            if error:
                findings.append(Finding(
                    "pickle.malformed", "medium", "The pickle stream stops with a parse error before its end", label,
                    {"error": error, "pickles_read": count}, 0.5, HEURISTIC,
                    ["A truncated download.", "A pickle protocol newer than this Python's pickletools understands."]))
    finally:
        if archive is not None:
            archive.close()
    by_class = {c: sorted(f"{m}.{n}" for (m, n), k in imports.items() if k == c) for c in ("dangerous", "unknown", "safe")}
    if by_class["dangerous"]:
        findings.append(Finding(
            "pickle.dangerous_import", "high",
            "Loading this pickle imports functions that can run commands, read or write files, or open network connections",
            shown, {"imports": by_class["dangerous"]}, 0.95, EXACT,
            ["A training checkpoint that pickled a whole Python object (optimizer hooks, a partial function) rather than "
             "a state dict can reference such modules without malicious intent; read what the import is used for before loading."]))
    if by_class["unknown"]:
        findings.append(Finding(
            "pickle.unknown_import", "medium",
            "Loading this pickle imports code outside the libraries weight files normally need", shown,
            {"imports": by_class["unknown"][:50], "count": len(by_class["unknown"])}, 0.4, HEURISTIC,
            ["Checkpoints saved with torch.save(model) instead of a state dict import the model's own classes.",
             "Third-party training frameworks pickle their own configuration objects."]))
    if not by_class["dangerous"] and not by_class["unknown"]:
        findings.append(Finding(
            "pickle.present", "info",
            "A pickle-format weight file is present; it imports only standard tensor-rebuilding functions", shown,
            {"imports": by_class["safe"][:50]}, 0.02, HEURISTIC,
            ["Older PyTorch checkpoints are pickles by design. This static scan lists imports; it does not prove "
             "the file is harmless. Prefer the safetensors copy or torch.load(weights_only=True)."]))
    return findings, {"file": shown, "pickles": len(streams), **{k: len(v) for k, v in by_class.items()}}


def scan(root: Path, files: list[Path]) -> tuple[list[Finding], list[dict]]:
    findings, summaries = [], []
    for path in files:
        if path.suffix.lower() in SUFFIXES or path.suffix == "":
            got, summary = scan_file(path, str(path.relative_to(root)) if root in path.parents else path.name)
            if summary is not None or got:
                findings += got
            if summary is not None:
                summaries.append(summary)
    return findings, summaries
