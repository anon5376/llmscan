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

binaries = []
if variant == "full":
    # transformers loads `kernels`, which reads a JSON file beside its modules when a model is loaded.
    datas += collect_data_files("kernels")
    # Torch needs Visual C++ runtime DLLs that PyInstaller does not pick up by itself (vcruntime140_threads.dll);
    # take them from this machine so the build runs where the redistributable is not installed.
    system32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
    for name in ("vcruntime140_threads.dll", "msvcp140_1.dll", "msvcp140_2.dll", "msvcp140_codecvt_ids.dll",
                 "concrt140.dll", "vcomp140.dll"):
        if not os.path.exists(os.path.join(system32, name)):
            raise SystemExit(f"{name} is missing: install the Microsoft Visual C++ Redistributable (x64)")
        binaries.append((os.path.join(system32, name), "."))

a = Analysis(
    [os.path.join(here, "llmscan_entry.py")],
    pathex=[],
    binaries=binaries,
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
