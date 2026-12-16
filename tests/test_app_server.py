"""The desktop app's local server (llmscan.app): loopback, token, Host/Origin, static files, jobs, estimates."""
import contextlib
import http.client
import io
import json
import os
import sys
import tempfile
import time
import unittest
from unittest import mock
from urllib.parse import quote
from pathlib import Path

import numpy as np

from helpers import tiny_llama, write_safetensors
from llmscan import ops
from llmscan.app import AppServer, system, web_root
from llmscan.app.jobs import clean
from llmscan.checkpoint import open_checkpoint

TEST_OPS = "llmscan.app.testing_ops"


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._modules = list(ops.MODULES)
        if TEST_OPS not in ops.MODULES:
            ops.MODULES.append(TEST_OPS)
        ops.load_all()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.model = cls.dir / "tiny.safetensors"
        write_safetensors(cls.model, tiny_llama(np.random.default_rng(0)))
        cls.app = AppServer(workroot=cls.dir / "work").start()

    @classmethod
    def tearDownClass(cls):
        cls.app.stop()
        cls.tmp.cleanup()
        ops.MODULES[:] = cls._modules

    def request(self, method, path, body=None, token=True, headers=None, host=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.app.port, timeout=30)
        h = {"Host": host or f"127.0.0.1:{self.app.port}"}
        if token:
            h["X-LLMScan-Token"] = self.app.token if token is True else token
        data = None
        if body is not None:
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            h["Content-Type"] = "application/json"
        h.update(headers or {})
        conn.putrequest(method, path, skip_host=True)
        for k, v in h.items():
            conn.putheader(k, v)
        if data is not None:
            conn.putheader("Content-Length", str(len(data)))
        conn.endheaders(data)
        r = conn.getresponse()
        raw = r.read()
        conn.close()
        return r, raw

    def call(self, method, path, body=None, **kw):
        r, raw = self.request(method, path, body, **kw)
        return r.status, json.loads(raw)

    def finish(self, job, timeout=30):
        end = time.time() + timeout
        while job["state"] in ("queued", "running"):
            self.assertLess(time.time(), end, "job did not finish")
            time.sleep(0.02)
            _, job = self.call("GET", f"/api/jobs/{job['id']}")
        return job


class Security(Base):
    def test_binds_loopback_only(self):
        self.assertEqual(self.app._httpd.server_address[0], "127.0.0.1")

    def test_token_is_per_launch_and_never_in_a_served_page(self):
        other = AppServer(workroot=self.dir / "w2")
        try:
            self.assertNotEqual(other.token, self.app.token)
            self.assertGreaterEqual(len(self.app.token), 32)
        finally:
            other._httpd.server_close()
        self.assertIn("#token=", self.app.url)
        for path in ("/", "/desktop/main.mjs", "/desktop/api.mjs"):
            r, raw = self.request("GET", path, token=False)
            self.assertEqual(r.status, 200, path)
            self.assertNotIn(self.app.token.encode(), raw)

    def test_api_needs_the_token(self):
        self.assertEqual(self.call("GET", "/api/state", token=False)[0], 401)
        self.assertEqual(self.call("GET", "/api/state", token="wrong")[0], 401)
        self.assertEqual(self.call("GET", f"/api/state?token={self.app.token}", token=False)[0], 401)
        self.assertEqual(self.call("POST", "/api/jobs", {"operation": "test.slow"}, token=False)[0], 401)
        self.assertEqual(self.call("GET", "/api/state")[0], 200)

    def test_unexpected_host_is_refused(self):
        for host in ("evil.example", f"evil.example:{self.app.port}", "127.0.0.1", f"127.0.0.1.evil.example:{self.app.port}"):
            self.assertEqual(self.call("GET", "/api/state", host=host)[0], 403, host)
            self.assertEqual(self.request("GET", "/", token=False, host=host)[0].status, 403, host)
        self.assertEqual(self.call("GET", "/api/state", host=f"localhost:{self.app.port}")[0], 200)

    def test_foreign_origin_is_refused(self):
        for origin in ("http://evil.example", "null", f"https://127.0.0.1:{self.app.port}", "http://127.0.0.1:1"):
            self.assertEqual(self.call("GET", "/api/state", headers={"Origin": origin})[0], 403, origin)
            self.assertEqual(self.call("POST", "/api/jobs", {"operation": "test.slow"}, headers={"Origin": origin})[0], 403)
        self.assertEqual(self.call("GET", "/api/state", headers={"Origin": f"http://127.0.0.1:{self.app.port}"})[0], 200)

    def test_posts_must_be_json(self):
        # a cross-site form can only send "simple" content types, so anything else is refused before it is read
        for kind in ("text/plain", "application/x-www-form-urlencoded", "multipart/form-data"):
            status, _ = self.call("POST", "/api/jobs", b'{"operation": "test.slow"}', headers={"Content-Type": kind})
            self.assertEqual(status, 415, kind)

    def test_no_cors_headers(self):
        r, _ = self.request("GET", "/api/state")
        self.assertIsNone(r.getheader("Access-Control-Allow-Origin"))
        self.assertIn("default-src 'none'", r.getheader("Content-Security-Policy"))
        self.assertEqual(r.getheader("X-Content-Type-Options"), "nosniff")

    def test_static_files_stay_inside_web(self):
        secret = self.dir / "secret.txt"
        secret.write_text("secret")
        for path in ("/../pyproject.toml", "/..%2Fpyproject.toml", "/%2e%2e/pyproject.toml", "/desktop/../../pyproject.toml",
                     "/..\\pyproject.toml", "//etc/passwd", "/.git/config", "/desktop/%00", "/" + quote(str(secret)), "/C:/Windows/win.ini",
                     "/desktop", "/nope.html", "/demo/../../README.md"):
            r, raw = self.request("GET", path, token=False)
            self.assertEqual(r.status, 404, path)
            self.assertNotIn(b"secret", raw)

    @unittest.skipIf(os.name == "nt", "symlinks need privileges on Windows")
    def test_symlink_out_of_web_is_refused(self):
        root = self.dir / "web"
        root.mkdir()
        (root / "desktop.html").write_text("<p>ok</p>")
        (self.dir / "outside.txt").write_text("secret")
        (root / "link.txt").symlink_to(self.dir / "outside.txt")
        with AppServer(root=root, workroot=self.dir / "w3") as app:
            conn = http.client.HTTPConnection("127.0.0.1", app.port)
            conn.request("GET", "/link.txt")
            self.assertEqual(conn.getresponse().status, 404)
            conn.close()

    def test_only_get_and_post(self):
        for method in ("PUT", "DELETE", "PATCH", "OPTIONS"):
            self.assertIn(self.request(method, "/api/state")[0].status, (405, 501), method)

    def test_bad_bodies(self):
        self.assertEqual(self.call("POST", "/api/jobs", b"{not json")[0], 400)
        self.assertEqual(self.call("POST", "/api/jobs", b"[1]")[0], 400)
        self.assertEqual(self.call("POST", "/api/jobs", {"operation": 3})[0], 400)
        self.assertEqual(self.call("POST", "/api/jobs", {"operation": "no.such"})[0], 400)
        status, body = self.call("POST", "/api/jobs", {"operation": "test.slow", "params": {"seconds": "soon"}})
        self.assertEqual(status, 400)
        self.assertIn("seconds", body["error"])
        self.assertEqual(self.call("POST", "/api/quit", {})[0], 404)  # only the window that owns the process may stop it

    def test_web_root_holds_the_app_and_the_report_reader(self):
        root = web_root()
        for name in ("desktop.html", "index.html", "desktop/main.mjs", "report.mjs"):
            self.assertTrue((root / name).is_file(), name)
        self.assertEqual(self.request("GET", "/index.html", token=False)[0].status, 200)


class Api(Base):
    def test_state_lists_actions_and_operations(self):
        status, state = self.call("GET", "/api/state")
        self.assertEqual(status, 200)
        self.assertEqual([a["label"] for a in state["actions"]],
                         ["Inspect", "Compare", "Integrity", "Watermark evidence", "Modify", "Neurons", "Steering",
                          "Merge", "Evaluate", "Export"])
        by_name = {op["name"]: op for op in state["operations"]}
        self.assertEqual(by_name["inspect.summary"], {**clean(ops.get("inspect.summary").describe()), "missing": []})
        self.assertTrue(by_name["test.scale"]["writes"])
        self.assertGreater(state["system"]["memory"]["total_bytes"], 0)

    def test_inspect_summary_job(self):
        status, job = self.call("POST", "/api/jobs", {"operation": "inspect.summary", "params": {"model": str(self.model)}})
        self.assertEqual(status, 200)
        job = self.finish(job)
        self.assertEqual(job["state"], "done")
        self.assertEqual(job["result"], clean(ops.run("inspect.summary", {"model": str(self.model)})))
        self.assertEqual(job["fraction"], 1.0)

    def test_progress_and_cancel(self):
        _, job = self.call("POST", "/api/jobs", {"operation": "test.slow", "params": {"seconds": 30, "steps": 600}})
        end = time.time() + 10
        while not job["fraction"]:
            self.assertLess(time.time(), end)
            time.sleep(0.05)
            _, job = self.call("GET", f"/api/jobs/{job['id']}")
        self.assertEqual(job["state"], "running")
        self.assertIn("step", job["message"])
        while job["eta_seconds"] is None:  # no estimate until a second has passed: early ones are noise
            self.assertLess(time.time(), end)
            time.sleep(0.1)
            _, job = self.call("GET", f"/api/jobs/{job['id']}")
        self.assertGreater(job["eta_seconds"], 5)
        status, job = self.call("POST", f"/api/jobs/{job['id']}/cancel", {})
        self.assertEqual(status, 200)
        self.assertTrue(job["cancel_requested"])
        job = self.finish(job, timeout=5)
        self.assertEqual(job["state"], "cancelled")
        self.assertIsNone(job["result"])

    def test_failures_are_readable(self):
        kinds = {}
        for how in ("input", "crash", "memory"):
            _, job = self.call("POST", "/api/jobs", {"operation": "test.fail", "params": {"how": how}})
            job = self.finish(job)
            self.assertEqual(job["state"], "failed")
            kinds[how] = job["error"]
        self.assertEqual(kinds["input"]["kind"], "input")
        self.assertIn("test failure", kinds["input"]["message"])
        self.assertEqual(kinds["memory"]["kind"], "memory")
        self.assertEqual(kinds["crash"]["kind"], "internal")
        self.assertIn("RuntimeError", kinds["crash"]["detail"])
        self.assertNotIn("Traceback", kinds["crash"]["message"])

    def test_missing_model_is_an_input_error(self):
        _, job = self.call("POST", "/api/jobs", {"operation": "inspect.summary", "params": {"model": str(self.dir / "nope")}})
        job = self.finish(job)
        self.assertEqual((job["state"], job["error"]["kind"]), ("failed", "input"))

    def test_preview_then_apply_writes_a_new_model(self):
        out = self.dir / "scaled.safetensors"
        params = {"model": str(self.model), "out": str(out), "match": "lm_head", "factor": 0.5}
        before = self.model.read_bytes()
        _, job = self.call("POST", "/api/jobs", {"operation": "test.scale", "params": {**params, "dry_run": True}})
        preview = self.finish(job)
        self.assertEqual(preview["state"], "done", preview)
        self.assertEqual(preview["result"]["changed"], ["lm_head.weight"])
        self.assertFalse(out.exists())
        _, job = self.call("POST", "/api/jobs", {"operation": "test.scale", "params": params})
        applied = self.finish(job)
        self.assertEqual(applied["state"], "done", applied)
        self.assertEqual(self.model.read_bytes(), before)
        with open_checkpoint(self.model) as a, open_checkpoint(out) as b:
            np.testing.assert_array_equal(b.to_float64("lm_head.weight"), a.to_float64("lm_head.weight") * 0.5)
            np.testing.assert_array_equal(b.to_float64("model.norm.weight"), a.to_float64("model.norm.weight"))

    def test_nan_becomes_null(self):
        _, job = self.call("POST", "/api/jobs", {"operation": "test.views", "params": {}})
        job = self.finish(job)
        self.assertIsNone(job["result"]["not_a_number"])
        self.assertEqual(job["result"]["activations"]["view"], "heatmap")

    def test_unknown_job(self):
        self.assertEqual(self.call("GET", "/api/jobs/nope")[0], 404)
        self.assertEqual(self.call("POST", "/api/jobs/nope/cancel", {})[0], 404)

    def test_estimate(self):
        out = self.dir / "est.safetensors"
        status, e = self.call("POST", "/api/estimate", {"operation": "test.scale", "params": {"model": str(self.model), "out": str(out)}})
        self.assertEqual(status, 200)
        self.assertEqual(e["inputs"][0]["bytes"], self.model.stat().st_size)
        self.assertGreater(e["outputs"][0]["free_bytes"], 0)
        self.assertEqual(e["largest_tensor_bytes"], 32 * 8 * 2)
        self.assertTrue(e["lines"])
        status, e = self.call("POST", "/api/estimate", {"operation": "test.scale", "params": {"model": str(self.model), "out": str(self.model)}})
        self.assertTrue(any("already exists" in w for w in e["warnings"]), e)

    def test_fs_listing(self):
        (self.dir / "folder").mkdir(exist_ok=True)
        status, listing = self.call("GET", f"/api/fs?path={quote(str(self.dir), safe='')}")
        self.assertEqual(status, 200)
        names = {e["name"]: e for e in listing["entries"]}
        self.assertTrue(names["tiny.safetensors"]["model"])
        self.assertTrue(names["folder"]["dir"])
        status, home = self.call("GET", "/api/fs")
        self.assertIn("places", home)
        self.assertEqual(self.call("GET", f"/api/fs?path={quote(str(self.dir / 'missing'), safe='')}")[0], 400)


class Units(unittest.TestCase):
    def test_clean(self):
        self.assertEqual(clean({"a": float("nan"), "b": [float("inf"), np.float32(1.5), np.int64(2)], "c": Path("x"), 1: (1, 2)}),
                         {"a": None, "b": [None, 1.5, 2], "c": "x", "1": [1, 2]})
        self.assertEqual(clean(np.arange(3)), [0, 1, 2])

    def test_memory(self):
        m = system.memory()
        self.assertGreater(m["total_bytes"], 0)

    def test_cli_dispatch(self):
        from llmscan.cli import main
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as stop:
            main(["app", "--help"])
        self.assertEqual(stop.exception.code, 0)
        self.assertIn("--browser", out.getvalue())

    def test_windows_without_webview2_uses_the_browser(self):
        """pywebview would fall back to the Internet Explorer engine, which shows a blank page."""
        from llmscan.app import cli

        fake = type(sys)("webview")
        fake.create_window = mock.Mock(side_effect=AssertionError("no window may be created"))
        server = mock.Mock()
        with (mock.patch.object(cli.sys, "platform", "win32"),
              mock.patch.object(cli, "webview2_installed", return_value=False),
              mock.patch.dict(sys.modules, {"webview": fake}), contextlib.redirect_stderr(io.StringIO()) as err):
            self.assertFalse(cli._native_window(server, False))
        self.assertIn("WebView2", err.getvalue())
        fake.create_window.assert_not_called()

    def test_windows_with_webview2_opens_a_window(self):
        from llmscan.app import cli

        fake = type(sys)("webview")
        fake.create_window = mock.Mock()
        fake.start = mock.Mock()
        server = mock.Mock(url="http://127.0.0.1:1/#token=t")
        with (mock.patch.object(cli.sys, "platform", "win32"),
              mock.patch.object(cli, "webview2_installed", return_value=True),
              mock.patch.dict(sys.modules, {"webview": fake})):
            self.assertTrue(cli._native_window(server, False))
        fake.create_window.assert_called_once()
        fake.start.assert_called_once()

    def test_webview2_lookup_never_raises(self):
        from llmscan.app import cli

        self.assertIsInstance(cli.webview2_installed(), bool)


if __name__ == "__main__":
    unittest.main()
