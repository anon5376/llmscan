# PyInstaller spec for the llmscan macOS application. Run through build.sh, which sets:
#   LLMSCAN_VARIANT  "lite" (NumPy, matplotlib, pywebview) or "full" (adds torch, transformers, safetensors)
#   LLMSCAN_VERSION  the version written into Info.plist
import importlib.util
import os
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules, copy_metadata

HERE = Path(SPECPATH)
VARIANT = os.environ.get("LLMSCAN_VARIANT", "lite")
VERSION = os.environ.get("LLMSCAN_VERSION", "0.0.0")
NAME = "llmscan" if VARIANT == "lite" else "llmscan-full"

datas = collect_data_files("llmscan")  # the installed wheel: includes web/ at llmscan/app/web
binaries = []
hiddenimports = collect_submodules("llmscan")  # operation modules are imported by name
excludes = ["tkinter", "pytest", "IPython", "playwright"]

if VARIANT == "full":
    # `kernels` (a transformers dependency) reads a JSON file beside its modules at import time;
    # without its data files every model load fails in the bundle.
    for package in ("torch", "transformers", "tokenizers", "safetensors", "huggingface_hub", "kernels"):
        if importlib.util.find_spec(package) is None:
            continue
        d, b, h = collect_all(package)
        datas += d
        binaries += b
        hiddenimports += h
    for package in ("torch", "transformers", "tokenizers", "safetensors", "huggingface_hub", "numpy", "regex",
                    "requests", "packaging", "filelock", "pyyaml", "tqdm"):
        try:
            datas += copy_metadata(package)  # transformers checks installed versions at import time
        except Exception:
            pass
else:
    excludes += ["torch", "transformers", "safetensors", "tokenizers", "huggingface_hub"]

a = Analysis([str(HERE / "llmscan_entry.py")], pathex=[], binaries=binaries, datas=datas,
             hiddenimports=hiddenimports, excludes=excludes, noarchive=False)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="llmscan", console=False, upx=False,
          target_arch=None, codesign_identity=None, entitlements_file=None)
coll = COLLECT(exe, a.binaries, a.datas, upx=False, name=NAME)
app = BUNDLE(coll, name=f"{NAME}.app", icon=None, bundle_identifier="io.github.llmscan.app", version=VERSION,
             info_plist={
                 "CFBundleDisplayName": "llmscan",
                 "CFBundleShortVersionString": VERSION,
                 "NSHighResolutionCapable": True,
                 "LSApplicationCategoryType": "public.app-category.developer-tools",
                 "NSAppTransportSecurity": {"NSAllowsLocalNetworking": True},  # the window loads http://127.0.0.1
             })
