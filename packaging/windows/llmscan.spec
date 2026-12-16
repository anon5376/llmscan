# PyInstaller spec for the llmscan Windows build. Run through build.py, which sets the variant:
#   LLMSCAN_VARIANT=core   NumPy + matplotlib + pywebview (no Torch; Neuron Lab, steering and eval are listed as "needs torch")
#   LLMSCAN_VARIANT=full   core + CPU Torch, Transformers, safetensors
import os

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

variant = os.environ.get("LLMSCAN_VARIANT", "core")
here = os.path.abspath(SPECPATH)

# Operation modules are imported by name (ops.MODULES), so every llmscan submodule is a hidden import.
hiddenimports = collect_submodules("llmscan")
# The web UI (llmscan/app/web, put there by the wheel), eval datasets and lab examples.
datas = collect_data_files("llmscan") + copy_metadata("llmscan")
if not any(dest.replace("\\", "/").startswith("llmscan/app/web") for _, dest in datas):
    raise SystemExit("llmscan/app/web is missing: install llmscan as a wheel (pip install .), not editable")

excludes = ["tkinter", "_tkinter", "pytest", "IPython", "notebook", "PyQt5", "PyQt6", "PySide2", "PySide6",
            "matplotlib.backends.backend_qt", "matplotlib.backends.backend_tkagg", "playwright"]
if variant == "core":
    excludes += ["torch", "transformers", "safetensors", "tokenizers", "huggingface_hub"]

a = Analysis(
    [os.path.join(here, "llmscan_entry.py")],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)


def exe(name, console):
    return EXE(pyz, a.scripts, [], exclude_binaries=True, name=name, console=console, upx=False,
               version=os.path.join(here, "version_info.txt"))


COLLECT(exe("llmscan", True), exe("llmscan-app", False), a.binaries, a.datas, upx=False, name=f"llmscan-{variant}")
