r"""Build the llmscan Windows application: a standalone folder and a portable zip per variant.

    python packaging\windows\build.py                 # the "core" variant
    python packaging\windows\build.py --variant full  # core + CPU Torch and Transformers
    python packaging\windows\build.py --variant all

Everything is written under `build/windows/` and `dist/windows/` (both ignored by git):

    build/windows/venv-<variant>/                      the build environment (pinned requirements-<variant>.txt)
    dist/windows/llmscan-<variant>/                    the standalone folder: llmscan.exe, llmscan-app.exe, _internal/
    dist/windows/llmscan-<version>-windows-x64-<variant>.zip   the same folder, zipped
    dist/windows/sizes-<variant>.json                  measured sizes

Needs Windows x64, Python 3.11+ and network access to PyPI (and download.pytorch.org for `full`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import venv
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BUILD = REPO / "build" / "windows"
DIST = REPO / "dist" / "windows"
VARIANTS = ("core", "full")
ZIP_TIME = (2020, 1, 1, 0, 0, 0)  # fixed timestamp, so the same folder gives the same zip


MODEL_SMOKE = """
import torch
from transformers import LlamaConfig, LlamaForCausalLM
config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                     num_attention_heads=2, num_key_value_heads=2)
logits = LlamaForCausalLM(config)(torch.tensor([[1, 2, 3]])).logits
assert tuple(logits.shape) == (1, 3, 32), logits.shape
"""


def run(command: list, **options) -> None:
    print("+", " ".join(str(c) for c in command), flush=True)
    subprocess.run([str(c) for c in command], check=True, **options)


def version() -> str:
    for line in (REPO / "src" / "llmscan" / "__init__.py").read_text(encoding="utf-8").splitlines():
        if line.startswith("__version__"):
            return line.split("=")[1].strip().strip("\"'")
    raise SystemExit("cannot read llmscan's version")


def folder_bytes(folder: Path) -> tuple[int, int]:
    files = [p for p in folder.rglob("*") if p.is_file()]
    return sum(p.stat().st_size for p in files), len(files)


def make_zip(folder: Path, target: Path) -> None:
    tmp = target.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(p for p in folder.rglob("*") if p.is_file()):
            info = zipfile.ZipInfo(f"{folder.name}/{path.relative_to(folder).as_posix()}", ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            with path.open("rb") as src, z.open(info, "w", force_zip64=True) as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
    os.replace(tmp, target)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def smoke_test(folder: Path, variant: str) -> None:
    """The frozen executable must run the CLI, list operations and find the web UI."""
    exe = folder / "llmscan.exe"
    run([exe, "--help"], stdout=subprocess.DEVNULL)
    out = subprocess.run([str(exe), "ops", "--json"], check=True, capture_output=True, text=True).stdout
    names = {op["name"] for op in json.loads(out)["operations"]}
    if "inspect.summary" not in names:
        raise SystemExit("smoke test: the frozen build lists no inspect.summary operation")
    code = ("import importlib.util as u, sys; from llmscan.app.server import web_root; web_root(); "
            "sys.exit(0 if (u.find_spec('torch') is not None) == (sys.argv[1] == 'full') else 9)")
    run([exe, "-c", code, variant])
    if variant == "full":  # build a tiny random model and run it: Torch, its DLLs and Transformers' data files load
        run([exe, "-c", MODEL_SMOKE])
    print(f"smoke test passed: {len(names)} operations", flush=True)


def build(variant: str, clean: bool) -> dict:
    env_dir = BUILD / f"venv-{variant}"
    if clean and env_dir.exists():
        shutil.rmtree(env_dir)
    python = env_dir / "Scripts" / "python.exe"
    if not python.exists():
        venv.EnvBuilder(with_pip=True).create(env_dir)
    run([python, "-m", "pip", "install", "--disable-pip-version-check", "-q", "-r", HERE / f"requirements-{variant}.txt"])
    # A wheel install (not editable) so `web/` is inside the package at llmscan/app/web.
    run([python, "-m", "pip", "install", "--disable-pip-version-check", "-q", "--no-deps", "--force-reinstall", REPO])
    if variant == "full":
        # Torch links against the Visual C++ runtime; PyInstaller copies those DLLs from this machine.
        if subprocess.run([str(python), "-c", "import torch"], capture_output=True).returncode:
            raise SystemExit("torch cannot be imported in the build environment: install the Microsoft Visual C++ "
                             "Redistributable (x64, 14.40 or newer) and run the build again")
    folder = DIST / f"llmscan-{variant}"
    if folder.exists():
        shutil.rmtree(folder)
    env = dict(os.environ, LLMSCAN_VARIANT=variant, PYTHONHASHSEED="1", SOURCE_DATE_EPOCH="1577836800")
    run([python, "-m", "PyInstaller", "--noconfirm", "--clean", "--log-level", "WARN", "--distpath", DIST,
         "--workpath", BUILD / f"work-{variant}", HERE / "llmscan.spec"], env=env, cwd=REPO)
    shutil.copy2(REPO / "LICENSE", folder / "LICENSE.txt")
    shutil.copy2(HERE / "README-portable.txt", folder / "README.txt")
    smoke_test(folder, variant)
    archive = DIST / f"llmscan-{version()}-windows-x64-{variant}.zip"
    make_zip(folder, archive)
    size, files = folder_bytes(folder)
    report = {"variant": variant, "version": version(), "python": sys.version.split()[0],
              "folder": str(folder.relative_to(REPO)), "folder_bytes": size, "folder_files": files,
              "zip": str(archive.relative_to(REPO)), "zip_bytes": archive.stat().st_size, "zip_sha256": sha256(archive)}
    (DIST / f"sizes-{variant}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{variant}: folder {size / 2**20:.1f} MiB in {files} files; zip {archive.stat().st_size / 2**20:.1f} MiB "
          f"({archive})", flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variant", choices=(*VARIANTS, "all"), default="core")
    ap.add_argument("--clean", action="store_true", help="recreate the build environment")
    args = ap.parse_args(argv)
    if sys.platform != "win32":
        raise SystemExit("this script builds the Windows application and must run on Windows")
    if sys.version_info < (3, 11):
        raise SystemExit("Python 3.11 or newer is required")
    for variant in VARIANTS if args.variant == "all" else (args.variant,):
        build(variant, args.clean)
    return 0


if __name__ == "__main__":
    sys.exit(main())
