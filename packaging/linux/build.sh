#!/usr/bin/env bash
# Build the Linux packages of llmscan: an AppImage and a .deb per variant, into packaging/linux/dist/.
#
#   packaging/linux/build.sh                 # core and full
#   packaging/linux/build.sh core            # NumPy only: every weight operation, no Torch
#   packaging/linux/build.sh full            # core + CPU Torch, Transformers, safetensors (Neuron Lab, steering, eval)
#
# Environment:
#   PYTHON=/path/to/python3.11+   interpreter to build with (must have a shared libpython); default python3.11
#   LLMSCAN_WINDOW=qt|none        bundle the Qt WebEngine window (default qt); none = browser only, much smaller
#   LLMSCAN_FORMATS="appimage deb tar"   what to produce (default: appimage deb)
#
# Needs: bash, curl, dpkg-deb, file, sha256sum, and network access to PyPI, download.pytorch.org (full)
# and github.com (appimagetool and the AppImage runtime, pinned by SHA-256 below). See docs/packaging/linux.md.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BUILD="$HERE/build"
DIST="$HERE/dist"
PYTHON="${PYTHON:-python3.11}"
WINDOW="${LLMSCAN_WINDOW:-qt}"
FORMATS="${LLMSCAN_FORMATS:-appimage deb}"
ARCH="$(uname -m)"
[ "$ARCH" = x86_64 ] || { echo "build.sh: only x86_64 is supported (this is $ARCH)" >&2; exit 1; }
DEB_ARCH=amd64

APPIMAGETOOL_URL="https://github.com/AppImage/appimagetool/releases/download/1.9.1/appimagetool-x86_64.AppImage"
APPIMAGETOOL_SHA256="ed4ce84f0d9caff66f50bcca6ff6f35aae54ce8135408b3fa33abfc3cb384eb0"
# The runtime is published only under a moving "continuous" tag. A different SHA-256 stops the build:
# check the new runtime and update the hash here.
RUNTIME_URL="https://github.com/AppImage/type2-runtime/releases/download/continuous/runtime-x86_64"
RUNTIME_SHA256="617aa77314d57c8b8e4fae9c3f0b35af7b30d5529cb69e98f64f92510ed98a46"

VARIANTS=("$@")
[ ${#VARIANTS[@]} -gt 0 ] || VARIANTS=(core full)
for v in "${VARIANTS[@]}"; do
    case "$v" in core|full) ;; *) echo "build.sh: unknown variant '$v' (core or full)" >&2; exit 2;; esac
done
case "$WINDOW" in qt|none) ;; *) echo "build.sh: LLMSCAN_WINDOW must be qt or none" >&2; exit 2;; esac

"$PYTHON" - <<'PY' || { echo "build.sh: $PYTHON must be Python 3.11+ built with a shared library (set PYTHON=...)" >&2; exit 1; }
import sys, sysconfig
sys.exit(0 if sys.version_info >= (3, 11) and sysconfig.get_config_var("Py_ENABLE_SHARED") else 1)
PY

VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' "$ROOT/pyproject.toml")"
export SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-$(git -C "$ROOT" log -1 --format=%ct 2>/dev/null || date +%s)}"
mkdir -p "$BUILD" "$DIST"

fetch() {  # fetch URL SHA256 DEST
    if [ ! -f "$3" ] || ! echo "$2  $3" | sha256sum -c --status; then
        curl -fsSL --retry 3 -o "$3.part" "$1"
        echo "$2  $3.part" | sha256sum -c --status || {
            echo "build.sh: $1 has SHA-256 $(sha256sum "$3.part" | cut -d' ' -f1), expected $2" >&2; exit 1; }
        mv "$3.part" "$3"
    fi
}

build_variant() {
    local variant="$1" name="llmscan" suffix=""
    [ "$variant" = full ] && name="llmscan-full"
    [ "$WINDOW" = none ] && suffix="-nowindow"
    local venv="$BUILD/venv-$variant" bundle="$BUILD/dist-$variant$suffix/llmscan"
    local stem="$name$suffix-$VERSION"

    echo "== $variant: build environment"
    rm -rf "$venv"
    "$PYTHON" -m venv "$venv"
    "$venv/bin/pip" -q install --upgrade pip
    local reqs=(-r "$HERE/requirements-core.txt" -c "$HERE/constraints.txt")
    [ "$variant" = full ] && reqs+=(-r "$HERE/requirements-full.txt")
    "$venv/bin/pip" -q install "${reqs[@]}" "$ROOT"
    "$venv/bin/pip" freeze --exclude llmscan > "$BUILD/freeze-$variant.txt"

    echo "== $variant: PyInstaller"
    rm -rf "$bundle" "$BUILD/work-$variant$suffix"
    (cd "$HERE" && LLMSCAN_VARIANT="$variant" LLMSCAN_WINDOW="$WINDOW" "$venv/bin/pyinstaller" --noconfirm --log-level WARN \
        --distpath "$BUILD/dist-$variant$suffix" --workpath "$BUILD/work-$variant$suffix" llmscan.spec)
    cp "$ROOT/LICENSE" "$bundle/LICENSE"
    cp "$BUILD/freeze-$variant.txt" "$bundle/bundled-packages.txt"
    [ "$("$bundle/llmscan" version)" = "$VERSION" ] || { echo "build.sh: the bundle does not run" >&2; exit 1; }
    find "$bundle" -exec touch -h -d "@$SOURCE_DATE_EPOCH" {} +

    for format in $FORMATS; do
        case "$format" in
            appimage) make_appimage "$bundle" "$DIST/$stem-$ARCH.AppImage" ;;
            deb) make_deb "$bundle" "$name" "$DIST/${name}${suffix}_${VERSION}_${DEB_ARCH}.deb" ;;
            tar) tar -C "$(dirname "$bundle")" --sort=name --owner=0 --group=0 --numeric-owner --mtime="@$SOURCE_DATE_EPOCH" \
                     --transform "s,^llmscan,$stem," -czf "$DIST/$stem-$ARCH.tar.gz" llmscan ;;
            *) echo "build.sh: unknown format '$format'" >&2; exit 2 ;;
        esac
    done
}

make_appimage() {  # BUNDLE OUT
    local appdir="$BUILD/AppDir" tool="$BUILD/appimagetool-x86_64.AppImage" runtime="$BUILD/runtime-x86_64"
    echo "== AppImage: $(basename "$2")"
    fetch "$APPIMAGETOOL_URL" "$APPIMAGETOOL_SHA256" "$tool"
    fetch "$RUNTIME_URL" "$RUNTIME_SHA256" "$runtime"
    chmod +x "$tool"
    rm -rf "$appdir"
    mkdir -p "$appdir/usr/lib" "$appdir/usr/share/applications" "$appdir/usr/share/icons/hicolor/scalable/apps"
    cp -a "$1" "$appdir/usr/lib/llmscan"
    install -m 755 "$HERE/AppRun" "$appdir/AppRun"
    install -m 644 "$HERE/llmscan.desktop" "$appdir/llmscan.desktop"
    install -m 644 "$HERE/llmscan.desktop" "$appdir/usr/share/applications/llmscan.desktop"
    install -m 644 "$HERE/llmscan.svg" "$appdir/llmscan.svg"
    install -m 644 "$HERE/llmscan.svg" "$appdir/usr/share/icons/hicolor/scalable/apps/llmscan.svg"
    ln -s llmscan.svg "$appdir/.DirIcon"
    rm -f "$2"
    # --appimage-extract-and-run: appimagetool is itself an AppImage; this builds without FUSE.
    ARCH=x86_64 "$tool" --appimage-extract-and-run --no-appstream --runtime-file "$runtime" "$appdir" "$2" >"$BUILD/appimagetool.log" 2>&1 \
        || { tail -20 "$BUILD/appimagetool.log" >&2; exit 1; }
    chmod +x "$2"
    rm -rf "$appdir"
}

make_deb() {  # BUNDLE PACKAGE OUT
    local root="$BUILD/deb" other=llmscan-full
    [ "$2" = llmscan-full ] && other=llmscan
    echo "== deb: $(basename "$3")"
    rm -rf "$root"
    mkdir -p "$root/DEBIAN" "$root/opt" "$root/usr/bin" "$root/usr/share/applications" \
             "$root/usr/share/icons/hicolor/scalable/apps" "$root/usr/share/doc/$2"
    cp -a "$1" "$root/opt/llmscan"
    ln -s /opt/llmscan/llmscan "$root/usr/bin/llmscan"
    install -m 644 "$HERE/llmscan.desktop" "$root/usr/share/applications/llmscan.desktop"
    install -m 644 "$HERE/llmscan.svg" "$root/usr/share/icons/hicolor/scalable/apps/llmscan.svg"
    install -m 644 "$ROOT/LICENSE" "$root/usr/share/doc/$2/copyright"
    local depends="libc6 (>= $(glibc_floor "$1"))"
    [ "$WINDOW" = qt ] && depends="$depends, $(cat "$HERE/deb-depends-qt.txt" | grep -v '^#' | paste -sd, | sed 's/,/, /g')"
    cat > "$root/DEBIAN/control" <<CONTROL
Package: $2
Version: $VERSION
Architecture: $DEB_ARCH
Maintainer: llmscan contributors <noreply@llmscan.invalid>
Installed-Size: $(du -sk "$root" | cut -f1)
Depends: $depends
Conflicts: $other
Replaces: $other
Section: science
Priority: optional
Homepage: https://github.com/anon5376/llmscan
Description: Inspect, edit and evaluate open-weight language models locally
 llmscan desktop app and command line ($( [ "$2" = llmscan-full ] && echo "with the CPU Torch runtime" || echo "core, without Torch")).
 Runs on this computer only: a loopback server with a per-launch token.
CONTROL
    find "$root" -exec touch -h -d "@$SOURCE_DATE_EPOCH" {} +
    rm -f "$3"
    dpkg-deb --root-owner-group -Zxz --build "$root" "$3" >/dev/null
    rm -rf "$root"
}

glibc_floor() {  # the newest GLIBC_x.y symbol version any bundled binary needs
    find "$1" -type f \( -name '*.so*' -o -name llmscan -o -name QtWebEngineProcess \) -print0 \
        | xargs -0 -r objdump -T 2>/dev/null | grep -o 'GLIBC_[0-9]\+\.[0-9]\+' | sort -u -t_ -k2 -V | tail -1 | cut -d_ -f2
}

for v in "${VARIANTS[@]}"; do build_variant "$v"; done

echo "== artifacts"
(cd "$DIST" && rm -f SHA256SUMS && sha256sum -- * > "$BUILD/SHA256SUMS" && mv "$BUILD/SHA256SUMS" SHA256SUMS \
    && stat -c '%s bytes  %n' -- *.AppImage *.deb *.tar.gz 2>/dev/null)
