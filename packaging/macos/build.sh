#!/bin/bash
# Build the llmscan macOS application and a .dmg that contains it.
#
#   packaging/macos/build.sh            # "lite": NumPy core, no Torch
#   packaging/macos/build.sh full       # adds torch, transformers and safetensors (Neuron Lab, steering, eval)
#   packaging/macos/build.sh lite full  # both
#
# PYTHON=/path/to/python3.11+ chooses the interpreter (default: python3.12, python3.11, python3 on PATH).
# The build runs in its own virtual environment under build/macos/ and writes to dist/macos/.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
[ "$(uname -s)" = "Darwin" ] || { echo "build.sh: this script builds on macOS only" >&2; exit 1; }

if [ -z "${PYTHON:-}" ]; then
    for candidate in python3.12 python3.13 python3.11 python3; do
        if command -v "$candidate" >/dev/null && "$candidate" -c 'import sys; sys.exit(not (3, 11) <= sys.version_info[:2])'; then
            PYTHON="$candidate"; break
        fi
    done
fi
[ -n "${PYTHON:-}" ] || { echo "build.sh: Python 3.11 or newer was not found; set PYTHON=" >&2; exit 1; }

[ $# -gt 0 ] || set -- lite
BUILD="$REPO/build/macos"
DIST="$REPO/dist/macos"
VERSION="$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$REPO/src/llmscan/__init__.py")"
ARCH="$(uname -m)"
mkdir -p "$BUILD" "$DIST"

for VARIANT in "$@"; do
    case "$VARIANT" in
        lite) EXTRAS="app"; NAME="llmscan" ;;
        full) EXTRAS="app,runtime"; NAME="llmscan-full" ;;
        *) echo "build.sh: unknown variant '$VARIANT' (lite or full)" >&2; exit 1 ;;
    esac
    VENV="$BUILD/venv-$VARIANT"
    echo "== $VARIANT: environment ($("$PYTHON" --version), $VENV)"
    [ -x "$VENV/bin/python" ] || "$PYTHON" -m venv "$VENV"
    "$VENV/bin/python" -m pip install --quiet --upgrade pip
    "$VENV/bin/python" -m pip install --quiet -r "$HERE/requirements-build.txt" "$REPO[$EXTRAS]"
    "$VENV/bin/python" -m pip install --quiet --force-reinstall --no-deps "$REPO"  # always this checkout's code
    "$VENV/bin/python" -m pip freeze --exclude llmscan > "$DIST/$NAME-$VERSION-$ARCH.requirements.txt"

    echo "== $VARIANT: PyInstaller"
    rm -rf "$DIST/$NAME" "$DIST/$NAME.app"
    (cd "$HERE" && LLMSCAN_VARIANT="$VARIANT" LLMSCAN_VERSION="$VERSION" "$VENV/bin/python" -m PyInstaller \
        --noconfirm --clean --log-level WARN --workpath "$BUILD/work-$VARIANT" --distpath "$DIST" llmscan.spec)
    rm -rf "$DIST/$NAME"  # the unbundled folder PyInstaller leaves next to the .app

    APP="$DIST/$NAME.app"
    echo "== $VARIANT: ad-hoc signature"
    codesign --force --deep --sign - "$APP"
    codesign --verify --deep --strict "$APP"

    echo "== $VARIANT: smoke test of the bundled executable"
    "$APP/Contents/MacOS/llmscan" ops >/dev/null
    if [ "$VARIANT" = full ]; then  # the runtime must load and run a model, not merely be present
        "$APP/Contents/MacOS/llmscan" -c '
import torch
from transformers import LlamaConfig, LlamaForCausalLM
model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                     num_attention_heads=2, num_key_value_heads=2))
assert model(torch.zeros(1, 3, dtype=torch.long)).logits.shape == (1, 3, 32)' 2>/dev/null \
            || { echo "build.sh: the bundled Torch runtime cannot run a model" >&2; exit 1; }
    fi
    [ -f "$APP/Contents/Resources/llmscan/app/web/desktop.html" ] || { echo "build.sh: the UI is missing from the bundle" >&2; exit 1; }

    DMG="$DIST/$NAME-$VERSION-macos-$ARCH.dmg"
    echo "== $VARIANT: $DMG"
    STAGE="$BUILD/dmg-$VARIANT"
    rm -rf "$STAGE" "$DMG"
    mkdir -p "$STAGE"
    cp -R "$APP" "$STAGE/"
    ln -s /Applications "$STAGE/Applications"
    hdiutil create -quiet -volname "llmscan" -srcfolder "$STAGE" -fs HFS+ -format UDZO -imagekey zlib-level=9 "$DMG"
    rm -rf "$STAGE"
    hdiutil verify -quiet "$DMG"

    echo "$VARIANT: $(du -sh "$APP" | cut -f1) $APP"
    echo "$VARIANT: $(du -h "$DMG" | cut -f1) $DMG"
    shasum -a 256 "$DMG"
done
