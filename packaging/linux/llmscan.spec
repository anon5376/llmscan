# PyInstaller spec for the Linux build of llmscan. Run through build.sh, which sets the environment below.
#   LLMSCAN_VARIANT   core | full   (full also bundles torch, transformers and safetensors)
#   LLMSCAN_WINDOW    qt | none     (qt bundles pywebview with Qt WebEngine for the native window)
import os

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

variant = os.environ.get("LLMSCAN_VARIANT", "core")
window = os.environ.get("LLMSCAN_WINDOW", "qt")

# Operation modules are imported by name from the registry, and the web UI and evaluation data are package data.
hiddenimports = collect_submodules("llmscan")
datas = collect_data_files("llmscan")
excludes = ["tkinter", "IPython", "pytest", "matplotlib.backends.backend_qt5agg", "matplotlib.backends.backend_qtagg",
            "matplotlib.backends.backend_tkagg", "matplotlib.backends.backend_gtk3agg", "matplotlib.backends.backend_gtk4agg",
            "matplotlib.backends.backend_webagg", "matplotlib.backends.backend_wxagg"]

if window == "qt":
    hiddenimports += ["webview.platforms.qt", "qtpy", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineCore",
                      "PySide6.QtWebChannel", "PySide6.QtNetwork", "PySide6.QtPrintSupport"]
    datas += collect_data_files("webview")
    runtime_hooks = ["rthook_window.py"]
else:
    runtime_hooks = []
    excludes += ["webview", "PySide6", "shiboken6", "qtpy"]

if variant == "full":
    from importlib import metadata

    hiddenimports += ["torch", "transformers", "safetensors", "safetensors.torch"]
    # Transformers and its dependencies check each other's versions through importlib.metadata.
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if name and not name.lower().startswith(("pyinstaller", "pip", "setuptools", "llmscan")):
            try:
                datas += copy_metadata(name)
            except Exception:
                pass
    for package in ("kernels", "tokenizers", "huggingface_hub"):  # JSON and other files read at import time
        datas += collect_data_files(package)
else:
    excludes += ["torch", "transformers", "safetensors", "tokenizers", "huggingface_hub"]

a = Analysis(["entry.py"], pathex=[], binaries=[], datas=datas, hiddenimports=hiddenimports, hookspath=[],
             runtime_hooks=runtime_hooks, excludes=excludes, noarchive=False)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="llmscan", debug=False, strip=False, upx=False, console=True)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="llmscan")
