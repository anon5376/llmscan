"""Static inspection of the Python code a checkpoint asks loaders to run (`auto_map`, `trust_remote_code`).

The code is parsed, never imported. Peak memory: one source file and its syntax tree.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from llmscan.integrity.findings import EXACT, HEURISTIC, Finding

MAX_SOURCE_BYTES = 8 << 20
CONFIG_FILES = ("config.json", "tokenizer_config.json", "preprocessor_config.json", "processor_config.json",
                "generation_config.json", "feature_extractor_config.json", "image_processor_config.json")

_EXEC_CALLS = {"exec", "eval", "compile", "__import__"}
_PROCESS_MODULES = {"subprocess", "pty", "commands"}
_PROCESS_ATTRS = {("os", a) for a in ("system", "popen", "execv", "execve", "execvp", "execl", "execlp", "spawnl",
                                      "spawnv", "spawnlp", "spawnvp", "startfile", "fork")}
_NETWORK_MODULES = {"socket", "requests", "urllib", "urllib2", "urllib3", "http", "httpx", "aiohttp", "ftplib",
                    "smtplib", "telnetlib", "paramiko", "websocket", "websockets"}
_LOADER_MODULES = {"pickle", "cPickle", "_pickle", "marshal", "dill", "cloudpickle", "ctypes", "cffi"}
_ENCODED = re.compile(r"^[A-Za-z0-9+/=\s]{400,}$|^(?:\\x[0-9a-fA-F]{2}){100,}$|^[0-9a-fA-F]{600,}$")


def auto_map_entries(root: Path) -> list[dict]:
    """Every `auto_map` target in the config files beside the weights."""
    entries = []
    for fname in CONFIG_FILES:
        try:
            cfg = json.loads((root / fname).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        auto_map = cfg.get("auto_map") if isinstance(cfg, dict) else None
        if not isinstance(auto_map, dict):
            continue
        for auto_class, target in auto_map.items():
            for ref in (target if isinstance(target, (list, tuple)) else [target]):
                if not isinstance(ref, str):
                    continue
                repo, _, local = ref.rpartition("--")
                entries.append({"file": fname, "auto_class": auto_class, "target": ref, "repo": repo or None,
                                "module": local.rpartition(".")[0], "class": local.rpartition(".")[2]})
    return entries


def _dotted(node: ast.AST) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def scan_source(source: str) -> dict[str, list[dict]]:
    """Constructs worth reading in one source file, grouped by category, each with its line."""
    tree = ast.parse(source)
    lines = source.splitlines()
    hits: dict[str, list[dict]] = {"execute": [], "process": [], "network": [], "loader": [], "encoded": [], "install": []}
    aliases: dict[str, str] = {}  # local name -> imported module or module.attr

    def add(category: str, node: ast.AST, what: str) -> None:
        line = getattr(node, "lineno", 0)
        hits[category].append({"line": line, "what": what, "code": lines[line - 1].strip()[:200] if 0 < line <= len(lines) else ""})

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                aliases[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
                root = a.name.split(".")[0]
                if root in _PROCESS_MODULES:
                    add("process", node, f"import {a.name}")
                elif root in _NETWORK_MODULES:
                    add("network", node, f"import {a.name}")
                elif root in _LOADER_MODULES:
                    add("loader", node, f"import {a.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            for a in node.names:
                aliases[a.asname or a.name] = f"{node.module}.{a.name}"
            if root in _PROCESS_MODULES:
                add("process", node, f"from {node.module} import ...")
            elif root in _NETWORK_MODULES:
                add("network", node, f"from {node.module} import ...")
            elif root in _LOADER_MODULES:
                add("loader", node, f"from {node.module} import ...")
        elif isinstance(node, ast.Call):
            name = _dotted(node.func)
            head, _, rest = name.partition(".")
            resolved = (aliases.get(head, head) + ("." + rest if rest else "")) if name else ""
            base = resolved.rpartition(".")
            literal_args = all(isinstance(a, ast.Constant) for a in node.args)
            if name in _EXEC_CALLS or resolved in {f"builtins.{c}" for c in _EXEC_CALLS}:
                if not (name == "compile" and literal_args) and not (name in ("eval", "exec") and literal_args and node.args):
                    add("execute", node, f"{name}() on a value built at run time")
                elif name in ("eval", "exec"):
                    add("execute", node, f"{name}() on a literal string")
            elif (base[0], base[2]) in _PROCESS_ATTRS:
                add("process", node, f"{resolved}()")
            elif resolved.split(".")[0] in _PROCESS_MODULES:
                add("process", node, f"{resolved}()")
                text = " ".join(str(c.value) for c in ast.walk(node) if isinstance(c, ast.Constant) and isinstance(c.value, str))
                if re.search(r"\bpip3?\b.*\binstall\b|\bcurl\b|\bwget\b", text):
                    add("install", node, "runs a package install or download command")
            elif resolved in ("importlib.import_module", "runpy.run_path", "runpy.run_module") and not literal_args:
                add("execute", node, f"{resolved}() with a module name built at run time")
            elif resolved in ("torch.load", "pickle.load", "pickle.loads", "marshal.loads", "torch.hub.load"):
                add("loader", node, f"{resolved}()")
        elif isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            text = node.value if isinstance(node.value, str) else node.value.decode("latin-1")
            if len(text) >= 400 and _ENCODED.match(text):
                add("encoded", node, f"{len(text)}-character encoded literal")
    return {k: v for k, v in hits.items() if v}


_CATEGORY = {
    "execute": ("code.dynamic_execution", "high", 0.6,
                "Custom model code executes Python built at run time (exec, eval, compile or a computed import)",
                ["Some libraries generate functions from templates with exec; read the string being executed."]),
    "encoded": ("code.encoded_payload", "high", 0.5, "Custom model code contains a long encoded literal",
                ["Embedded binary assets (a small lookup table, a test vector) are sometimes stored base64-encoded."]),
    "install": ("code.install_command", "high", 0.6, "Custom model code runs a package install or download command",
                ["Convenience code that installs a missing dependency; it still runs arbitrary network code at load time."]),
    "process": ("code.process_spawn", "medium", 0.3, "Custom model code can start other processes",
                ["Build helpers that compile an optional C++/CUDA kernel call a compiler through subprocess."]),
    "network": ("code.network_access", "medium", 0.25, "Custom model code imports networking libraries",
                ["Multimodal models download images from URLs given in the prompt; tokenizers fetch vocabulary files."]),
    "loader": ("code.unsafe_loader", "low", 0.15,
               "Custom model code loads pickled or native code (pickle, torch.load, ctypes)",
               ["Loading auxiliary weights with torch.load is common; it is only as safe as the file it reads."]),
}


def scan(root: Path, files: list[Path]) -> tuple[list[Finding], dict]:
    findings: list[Finding] = []
    entries = auto_map_entries(root)
    sources = [f for f in files if f.suffix == ".py"]
    summary = {"auto_map": entries, "python_files": [str(f.relative_to(root)) for f in sources]}
    remote = sorted({e["repo"] for e in entries if e["repo"]})
    if remote:
        findings.append(Finding(
            "code.remote_repository", "medium",
            "Loading with trust_remote_code runs code from a different repository than the weights", "auto_map",
            {"repositories": remote, "targets": [e["target"] for e in entries if e["repo"]]}, 0.3, HEURISTIC,
            ["Model families share one implementation repository (for example an organisation's common model code). "
             "That code is not part of this download, can change after you inspect it, and was not scanned here."]))
    if entries:
        local = sorted({e["module"] for e in entries if not e["repo"]})
        missing = [m for m in local if not (root / (m.replace(".", "/") + ".py")).is_file()]
        findings.append(Finding(
            "code.auto_map", "low" if not missing else "medium",
            "The configuration asks loaders to run custom Python code (requires trust_remote_code=True)", "auto_map",
            {"targets": sorted({e["target"] for e in entries}), "modules_missing_from_download": missing}, 0.1, EXACT,
            ["Architectures not yet in the transformers library ship their implementation this way. "
             "The code runs with your privileges; the findings below list what it does that deserves reading."]))
    for path in sources:
        shown = str(path.relative_to(root))
        try:
            if path.stat().st_size > MAX_SOURCE_BYTES:
                raise ValueError(f"larger than {MAX_SOURCE_BYTES} bytes")
            hits = scan_source(path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError, SyntaxError, RecursionError) as e:
            findings.append(Finding(
                "code.unparseable", "medium", "A Python file beside the weights could not be parsed for inspection", shown,
                {"error": f"{type(e).__name__}: {e}"}, 0.3, HEURISTIC,
                ["Code written for a different Python version.", "A template file with a .py suffix."]))
            continue
        referenced = any(e["module"].replace(".", "/") + ".py" == shown for e in entries if not e["repo"])
        for category, items in hits.items():
            check, severity, confidence, title, alternatives = _CATEGORY[category]
            findings.append(Finding(check, severity, title, shown,
                                    {"occurrences": items[:20], "count": len(items), "named_in_auto_map": referenced},
                                    confidence, HEURISTIC, alternatives))
    return findings, summary
