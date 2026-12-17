"""The local HTTP server: static UI plus a small JSON API over the operation registry.

Security model (the server runs on a personal machine, next to a browser that visits the web):
- binds 127.0.0.1 only;
- every `/api/` request must carry the per-launch token in `X-LLMScan-Token` (a custom header, so
  a foreign page cannot send it without a CORS preflight, which is never granted);
- `Host` must be this server's own loopback address (defeats DNS rebinding), and `Origin`, when
  present, must be this server (defeats cross-site requests);
- static files come only from the `web/` directory, by an allow-list of file types.
"""

from __future__ import annotations

import hmac
import json
import posixpath
import secrets
import socketserver
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from llmscan import __version__, ops
from llmscan.app import system
from llmscan.app.jobs import Jobs, cache_dir, clean, missing_requirements

MAX_BODY = 1 << 20
INDEX = "desktop.html"
TYPES = {".html": "text/html; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
         ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".csv": "text/csv; charset=utf-8", ".txt": "text/plain; charset=utf-8",
         ".json": "application/json", ".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon"}
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; "
       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")

# The ten things the app offers, in order, and the registry groups each one shows.
ACTIONS = [
    {"id": "inspect", "label": "Inspect", "groups": ["inspect"], "hint": "See what a model file contains."},
    {"id": "compare", "label": "Compare", "groups": ["compare"], "hint": "Find how two models differ."},
    {"id": "integrity", "label": "Integrity", "groups": ["integrity"], "hint": "Look for signs of tampering."},
    {"id": "watermark", "label": "Watermark evidence", "groups": ["watermark"],
     "hint": "Look for identifying information in the weights."},
    {"id": "modify", "label": "Modify", "groups": ["modify", "patch", "history"], "hint": "Change weights and undo changes."},
    {"id": "neurons", "label": "Neurons", "groups": ["lab"], "hint": "Watch what happens inside the model."},
    {"id": "steering", "label": "Steering", "groups": ["steer"], "hint": "Push the model's behaviour in a direction."},
    {"id": "merge", "label": "Merge", "groups": ["merge", "compress"], "hint": "Combine, prune or compress models."},
    {"id": "evaluate", "label": "Evaluate", "groups": ["eval"], "hint": "Measure what a model can do."},
    {"id": "export", "label": "Export", "groups": ["export", "convert"], "hint": "Save the model in another format."},
]


def web_root() -> Path:
    """The UI's directory: bundled inside the package (wheel, PyInstaller) or `web/` of a source checkout."""
    try:
        bundled = Path(str(resources.files("llmscan.app") / "web"))
        if (bundled / INDEX).is_file():
            return bundled
    except (ModuleNotFoundError, TypeError):
        pass
    checkout = Path(__file__).resolve().parents[3] / "web"
    if (checkout / INDEX).is_file():
        return checkout
    raise FileNotFoundError("the llmscan app's web files are missing from this installation")


class LoopbackHTTPServer(ThreadingHTTPServer):
    """A loopback server that never asks the resolver for its own name.

    `HTTPServer.server_bind` calls `socket.getfqdn`, a reverse DNS lookup. In a macOS application
    bundle that lookup goes to mDNS, raises the "find devices on local networks" prompt and blocks
    the app until it is answered; nothing here needs the name.
    """

    daemon_threads = True

    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class AppServer:
    def __init__(self, port: int = 0, root: Path | None = None, workroot: Path | None = None):
        self.root = (root or web_root()).resolve()
        self.token = secrets.token_urlsafe(32)
        self.jobs = Jobs(workroot if workroot is not None else cache_dir() / "jobs")
        self.dialog = None  # set by the window: fn(kind, start) -> path | None
        self.allow_quit = False
        self.quit = threading.Event()
        self._httpd = LoopbackHTTPServer(("127.0.0.1", port), _handler(self))
        self.port = self._httpd.server_address[1]
        self.hosts = {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}
        self.origins = {f"http://{h}" for h in self.hosts}
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    @property
    def url(self) -> str:
        """The address to open. The token rides in the fragment, which browsers never send to any server."""
        return f"{self.base_url}#token={self.token}"

    def start(self) -> "AppServer":
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="llmscan-app", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self.jobs.cancel_all()
        self._httpd.shutdown()
        self._httpd.server_close()

    def __enter__(self) -> "AppServer":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    # ------------------------------------------------------------------ API

    def state(self) -> dict:
        operations = []
        for op in ops.all_operations():
            d = clean(op.describe())
            d["missing"] = missing_requirements(op)
            operations.append(d)
        return {"version": __version__, "actions": ACTIONS, "operations": operations,
                "unavailable": ops.unavailable(), "system": system.system(),
                "native_dialog": self.dialog is not None, "can_quit": self.allow_quit}

    def api(self, method: str, path: str, query: dict, body: dict) -> dict:
        parts = [p for p in path.split("/") if p][1:]  # after "api"
        if method == "GET" and parts == ["state"]:
            return self.state()
        if method == "GET" and parts == ["fs"]:
            listing = system.list_dir(query.get("path") or None)
            if not query.get("path"):
                listing["places"], listing["cached_models"] = system.places(), system.hf_models()
            return listing
        if method == "POST" and parts == ["estimate"]:
            return system.estimate(ops.get(_text(body, "operation")), _dict(body, "params"))
        if method == "POST" and parts == ["jobs"]:
            return self.jobs.start(_text(body, "operation"), _dict(body, "params")).describe()
        if len(parts) >= 2 and parts[0] == "jobs":
            if method == "GET" and len(parts) == 2:
                run = self.jobs.get(parts[1])
            elif method == "POST" and parts[2:] == ["cancel"]:
                run = self.jobs.cancel(parts[1])
            else:
                raise ApiError(404, "no such endpoint")
            if run is None:
                raise ApiError(404, "this job is no longer known; it may have finished long ago")
            return run.describe()
        if method == "POST" and parts == ["dialog"]:
            if self.dialog is None:
                raise ApiError(404, "no native file dialog in this mode")
            kind = _text(body, "kind")
            if kind not in ("file", "folder", "save"):
                raise ApiError(400, "kind must be file, folder or save")
            return {"path": self.dialog(kind, body.get("start") if isinstance(body.get("start"), str) else None)}
        if method == "POST" and parts == ["quit"] and self.allow_quit:
            self.quit.set()
            return {"quit": True}
        raise ApiError(404, "no such endpoint")


def _text(body: dict, key: str) -> str:
    if not isinstance(body.get(key), str):
        raise ApiError(400, f"{key} must be a string")
    return body[key]


def _dict(body: dict, key: str) -> dict:
    value = body.get(key, {})
    if not isinstance(value, dict):
        raise ApiError(400, f"{key} must be an object")
    return value


def _handler(app: AppServer):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "llmscan"
        sys_version = ""

        def log_message(self, *args) -> None:  # a desktop app does not log requests
            pass

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", CSP)
            if status >= 400:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, status: int, value) -> None:
            self._send(status, json.dumps(value, allow_nan=False).encode(), "application/json")

        def _error(self, status: int, message: str) -> None:
            self._json(status, {"error": message})

        def _trusted(self) -> bool:
            if self.headers.get("Host", "") not in app.hosts:
                self._error(403, "request refused: unexpected Host")
                return False
            origin = self.headers.get("Origin")
            if origin is not None and origin not in app.origins:
                self._error(403, "request refused: foreign Origin")
                return False
            return True

        def _handle(self) -> None:
            if not self._trusted():
                return
            url = urlsplit(self.path)
            path = unquote(url.path)
            if path == "/api" or path.startswith("/api/"):
                self._api(path, url.query)
            elif self.command in ("GET", "HEAD"):
                self._static(path)
            else:
                self._error(405, "method not allowed")

        do_GET = do_HEAD = do_POST = do_PUT = do_DELETE = do_OPTIONS = do_PATCH = _handle

        def _api(self, path: str, query: str) -> None:
            token = self.headers.get("X-LLMScan-Token", "")
            if not hmac.compare_digest(token.encode("utf-8", "replace"), app.token.encode()):
                return self._error(401, "missing or wrong token: open the app from its own window")
            if self.command not in ("GET", "POST"):
                return self._error(405, "method not allowed")
            body: dict = {}
            if self.command == "POST":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    return self._error(400, "bad Content-Length")
                if length < 0 or length > MAX_BODY:
                    return self._error(413, "request too large")
                if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
                    return self._error(415, "send JSON")
                try:
                    body = json.loads(self.rfile.read(length) or b"{}")
                except ValueError:
                    return self._error(400, "the request is not valid JSON")
                if not isinstance(body, dict):
                    return self._error(400, "the request must be a JSON object")
            try:
                result = app.api(self.command, path, {k: v[-1] for k, v in parse_qs(query).items()}, body)
            except ApiError as e:
                return self._error(e.status, str(e))
            except ops.OperationError as e:
                return self._error(400, str(e))
            except Exception as e:  # noqa: BLE001 - the UI shows this; the server keeps running
                return self._error(500, f"{type(e).__name__}: {e}")
            self._json(200, result)

        def _static(self, path: str) -> None:
            rel = posixpath.normpath(path).lstrip("/")
            if rel in ("", "."):
                rel = INDEX
            segments = rel.split("/")
            if "\\" in rel or "\0" in rel or ":" in rel or any(s.startswith(".") or not s for s in segments):
                return self._error(404, "not found")
            target = app.root.joinpath(*segments)
            try:
                resolved = target.resolve(strict=True)
                resolved.relative_to(app.root)  # a link out of web/ is refused
            except (OSError, ValueError):
                return self._error(404, "not found")
            content_type = TYPES.get(resolved.suffix.lower())
            if content_type is None or not resolved.is_file():
                return self._error(404, "not found")
            self._send(HTTPStatus.OK, resolved.read_bytes(), content_type)

    return Handler
