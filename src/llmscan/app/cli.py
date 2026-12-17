"""`llmscan app`: start the local server and show the UI in a window (or the browser)."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import webbrowser

from llmscan import ops
from llmscan.app.frozen import system_library_path
from llmscan.app.server import AppServer


WEBVIEW2_CLIENTS = ("{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}", "{2CD8A007-E189-409D-A2C8-9AF4EF3C72AA}",
                    "{0D50BFEC-CD6A-4F9A-964C-C7416E3ACB10}", "{65C35B14-6C1D-4122-AC46-7148CC9D6497}")


def webview2_installed() -> bool:
    """Whether a Microsoft Edge WebView2 runtime (stable, beta, dev or canary) is registered on this Windows machine."""
    try:
        import winreg
    except ImportError:
        return False
    roots = ((winreg.HKEY_CURRENT_USER, "SOFTWARE"), (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node"),
             (winreg.HKEY_LOCAL_MACHINE, "SOFTWARE"))
    for hive, base in roots:
        for client in WEBVIEW2_CLIENTS:
            try:
                with winreg.OpenKey(hive, rf"{base}\Microsoft\EdgeUpdate\Clients\{client}") as key:
                    version = str(winreg.QueryValueEx(key, "pv")[0])
            except OSError:
                continue
            if version and version != "0.0.0.0":
                return True
    return False


def has_display() -> bool:
    """False on Linux/BSD without an X or Wayland session, where a GUI toolkit aborts the process instead of raising."""
    if sys.platform in ("win32", "darwin"):
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def open_browser(url: str) -> bool:
    with system_library_path():
        return webbrowser.open(url)


_GL_PROBE = """
import sys
try:
    from PySide6.QtGui import QGuiApplication, QOpenGLContext
except ImportError:
    sys.exit(0)
app = QGuiApplication([])
sys.exit(0 if QOpenGLContext().create() else 3)
"""


def use_software_rendering() -> bool:
    """Make the Qt window draw without OpenGL when OpenGL cannot start on this display.

    Qt aborts the whole process when GLX has no usable configuration (seen with Mesa 25 on a
    software-only X server), which no `except` can turn into the browser fallback. So the same
    first step is tried in a child process, and when that one dies Qt is told not to use OpenGL.
    """
    if not sys.platform.startswith("linux") or "QT_XCB_GL_INTEGRATION" in os.environ:
        return False
    try:
        ok = subprocess.run([sys.executable, "-c", _GL_PROBE], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        ok = False
    if ok:
        return False
    os.environ["QT_XCB_GL_INTEGRATION"] = "none"
    os.environ.setdefault("QT_QUICK_BACKEND", "software")
    print("llmscan: OpenGL is not usable on this display; drawing the window in software", file=sys.stderr)
    return True


def _native_window(server: AppServer, debug: bool) -> bool:
    """Show the UI with pywebview and block until the window closes. False if that is not possible."""
    if sys.platform == "win32" and not webview2_installed():
        # Without WebView2, pywebview silently uses the Internet Explorer engine, which cannot run the page.
        print("llmscan: the Microsoft Edge WebView2 Runtime is not installed; using the browser instead", file=sys.stderr)
        return False
    if not has_display():
        return False
    try:
        import webview
    except ImportError:
        return False
    use_software_rendering()
    window = webview.create_window("llmscan", server.url, width=1180, height=820, min_size=(760, 560))
    kinds = getattr(webview, "FileDialog", None)
    codes = {"file": getattr(kinds, "OPEN", None) if kinds else getattr(webview, "OPEN_DIALOG", None),
             "folder": getattr(kinds, "FOLDER", None) if kinds else getattr(webview, "FOLDER_DIALOG", None),
             "save": getattr(kinds, "SAVE", None) if kinds else getattr(webview, "SAVE_DIALOG", None)}

    def dialog(kind: str, start: str | None) -> str | None:
        picked = window.create_file_dialog(codes[kind], directory=start or "")
        if not picked:
            return None
        return str(picked if isinstance(picked, str) else picked[0])

    server.dialog = dialog
    try:
        webview.start(debug=debug)
    except Exception as e:  # noqa: BLE001 - no GUI toolkit, no display: fall back to the browser
        server.dialog = None
        print(f"llmscan: no native window ({e}); using the browser instead", file=sys.stderr)
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="llmscan app", description="Open the llmscan desktop app. Everything runs on this computer.")
    ap.add_argument("--browser", action="store_true", help="use the default web browser instead of a native window")
    ap.add_argument("--no-open", action="store_true", help="only start the server and print its address")
    ap.add_argument("--port", type=int, default=0, help="port on 127.0.0.1 (default: any free port)")
    ap.add_argument("--test-ops", action="store_true", help=argparse.SUPPRESS)  # registers llmscan.app.testing_ops
    ap.add_argument("--debug", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.test_ops:
        ops.MODULES.append("llmscan.app.testing_ops")
    try:
        server = AppServer(port=args.port)
    except (OSError, FileNotFoundError) as e:
        print(f"llmscan: cannot start the app: {e}", file=sys.stderr)
        return 1
    with server:
        if not args.browser and not args.no_open and _native_window(server, args.debug):
            return 0
        server.allow_quit = True
        print(f"llmscan app is running at {server.url}\nPress Ctrl+C to stop.", flush=True)
        if not args.no_open:
            open_browser(server.url)
        try:
            server.quit.wait()
        except KeyboardInterrupt:
            pass
    return 0
