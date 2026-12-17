"""The packaged build's entry point: app by default, the CLI, and Python-style re-entry."""

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from llmscan.app import cli, frozen

SRC = str(Path(__file__).resolve().parents[1] / "src")


def entry(*args: str, cwd: str | None = None) -> subprocess.CompletedProcess:
    code = "import sys; from llmscan.app.frozen import main; sys.exit(main())"
    env = {**os.environ, "PYTHONPATH": SRC}
    return subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True, timeout=120, env=env, cwd=cwd)


class Reentry(unittest.TestCase):
    def test_python_command_lines_are_recognised(self):
        parse = frozen.python_reentry
        self.assertEqual(parse(["-m", "llmscan.eval.probe", "m", "cpu"]), ("module", "llmscan.eval.probe", ["m", "cpu"]))
        self.assertEqual(parse(["-I", "-S", "-B", "program.py"]), ("file", "program.py", []))
        self.assertEqual(parse(["-I", "-S", "-B", "-c", "pass"]), ("code", "pass", []))
        self.assertEqual(parse(["-X", "utf8", "-c", "pass", "a"]), ("code", "pass", ["a"]))

    def test_cli_command_lines_are_not(self):
        for argv in ([], ["app"], ["jobs", "worker", "/tmp/j"], ["--base", "a", "--suspect", "b"], ["-k", "8", "--base", "a"],
                     ["program.py"], ["inspect", "summary", "-m"], ["--help"], ["-m"], ["-I"]):
            self.assertIsNone(frozen.python_reentry(argv), argv)

    def test_module_code_and_file_run_as_main(self):
        out = entry("-m", "llmscan", "version")
        self.assertEqual((out.returncode, out.stdout.strip()), (0, __import__("llmscan").__version__), out.stderr)
        out = entry("-I", "-S", "-B", "-c", "import sys; print(__name__, sys.argv[1:]); sys.exit(7)", "x")
        self.assertEqual((out.returncode, out.stdout.strip()), (7, "__main__ ['x']"), out.stderr)
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "program.py").write_text("import sys\nprint(__name__, sys.argv)\nraise SystemExit('boom')\n")
            out = entry("-I", "-S", "-B", "program.py", cwd=tmp)
        self.assertEqual((out.returncode, out.stdout.strip(), out.stderr.strip()), (1, "__main__ ['program.py']", "boom"))

    def test_a_program_starts_without_pending_exit_handlers(self):
        code = ("import atexit, sys; atexit.register(print, 'handler'); "
                "from llmscan.app.frozen import main; sys.exit(main())")
        run = lambda *args: subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True,
                                           timeout=120, env={**os.environ, "PYTHONPATH": SRC}).stdout.split()
        self.assertEqual(run("-I", "-c", "print('program')"), ["handler", "program"])
        self.assertEqual(run("-m", "llmscan", "version")[-1], "handler")  # a module of this application keeps them

    def test_an_error_in_the_program_is_a_failure(self):
        out = entry("-c", "raise ValueError('no')")
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("ValueError: no", out.stderr)


class Dispatch(unittest.TestCase):
    def test_no_arguments_opens_the_app_and_arguments_reach_the_cli(self):
        with mock.patch("llmscan.cli.main", return_value=0) as cli_main:
            self.assertEqual(frozen.main([]), 0)
            self.assertEqual(frozen.main(["jobs", "worker", "/tmp/j"]), 0)
        self.assertEqual([c.args[0] for c in cli_main.call_args_list], [["app"], ["jobs", "worker", "/tmp/j"]])

    def test_cli_through_the_entry_point(self):
        out = entry("version")
        self.assertEqual((out.returncode, out.stdout.strip()), (0, __import__("llmscan").__version__), out.stderr)
        self.assertIn("--browser", entry("app", "--help").stdout)

    def test_a_frozen_worker_reenters_the_executable(self):
        from llmscan import jobs

        with mock.patch.object(sys, "frozen", True, create=True):
            self.assertEqual(jobs.worker_command(Path("/tmp/j")), [sys.executable, "jobs", "worker", str(Path("/tmp/j"))])

    def test_a_worker_started_from_an_appimage_is_started_from_the_image_file(self):
        from llmscan import jobs

        with tempfile.TemporaryDirectory() as tmp:
            image, mount = Path(tmp, "llmscan.AppImage"), Path(tmp, "mount")
            image.write_bytes(b"")
            inside = str(mount / "usr" / "lib" / "llmscan" / "llmscan")
            env = {"APPIMAGE": str(image), "APPDIR": str(mount)}
            with mock.patch.object(sys, "frozen", True, create=True), mock.patch.dict(os.environ, env):
                with mock.patch.object(sys, "executable", inside):
                    self.assertEqual(jobs.worker_command(Path("/tmp/j"))[0], str(image))
                    image.unlink()  # the image was deleted while running: the mounted copy is all there is
                    self.assertEqual(jobs.worker_command(Path("/tmp/j"))[0], inside)
                    image.write_bytes(b"")
                # an executable that is not inside the mount (APPIMAGE inherited from a parent AppImage) is used as is
                self.assertEqual(jobs.worker_command(Path("/tmp/j"))[0], sys.executable)


class LibraryPath(unittest.TestCase):
    def inside(self, env: dict, frozen_build: bool = True) -> tuple[str | None, str | None]:
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(sys, "frozen", frozen_build, create=True):
            with frozen.system_library_path():
                seen = os.environ.get("LD_LIBRARY_PATH")
            return seen, os.environ.get("LD_LIBRARY_PATH")

    def test_children_get_the_users_library_path(self):
        self.assertEqual(self.inside({"LD_LIBRARY_PATH": "/bundle", "LD_LIBRARY_PATH_ORIG": "/opt/lib"}), ("/opt/lib", "/bundle"))
        self.assertEqual(self.inside({"LD_LIBRARY_PATH": "/bundle"}), (None, "/bundle"))

    def test_unchanged_when_not_frozen_or_unset(self):
        self.assertEqual(self.inside({"LD_LIBRARY_PATH": "/mine"}, frozen_build=False), ("/mine", "/mine"))
        self.assertEqual(self.inside({}), (None, None))

    def test_the_browser_is_opened_with_it(self):
        seen = []
        env = {"LD_LIBRARY_PATH": "/bundle", "LD_LIBRARY_PATH_ORIG": "/opt/lib"}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(sys, "frozen", True, create=True), \
                mock.patch("webbrowser.open", side_effect=lambda url: seen.append((url, os.environ["LD_LIBRARY_PATH"])) or True):
            self.assertTrue(cli.open_browser("http://127.0.0.1:1/"))
        self.assertEqual(seen, [("http://127.0.0.1:1/", "/opt/lib")])


class Window(unittest.TestCase):
    @unittest.skipIf(sys.platform in ("win32", "darwin"), "X11/Wayland only")
    def test_no_display_means_no_window_attempt(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(cli.has_display())
            with mock.patch.dict(sys.modules, {"webview": mock.Mock(side_effect=AssertionError)}):
                self.assertFalse(cli._native_window(mock.Mock(), False))
        with mock.patch.dict(os.environ, {"WAYLAND_DISPLAY": "wayland-0"}, clear=True):
            self.assertTrue(cli.has_display())

    def test_a_window_that_cannot_start_falls_back(self):
        webview = mock.Mock()
        webview.start.side_effect = RuntimeError("no toolkit")
        server = mock.Mock()
        err = io.StringIO()
        with mock.patch.dict(sys.modules, {"webview": webview}), mock.patch.object(cli, "has_display", return_value=True), \
                mock.patch.object(cli, "use_software_rendering"), contextlib.redirect_stderr(err):
            self.assertFalse(cli._native_window(server, False))
        self.assertIsNone(server.dialog)
        self.assertIn("using the browser instead", err.getvalue())

    @unittest.skipUnless(sys.platform.startswith("linux"), "Qt on X11/Wayland only")
    def test_opengl_that_kills_the_process_turns_software_rendering_on(self):
        def probe(code):
            return mock.patch.object(cli.subprocess, "run", return_value=mock.Mock(returncode=code))

        with mock.patch.dict(os.environ, {}, clear=True), contextlib.redirect_stderr(io.StringIO()):
            with probe(0) as run:
                self.assertFalse(cli.use_software_rendering())
                self.assertEqual(run.call_args.args[0][:2], [sys.executable, "-c"])
                self.assertNotIn("QT_XCB_GL_INTEGRATION", os.environ)
            with probe(-6):  # SIGABRT from Qt
                self.assertTrue(cli.use_software_rendering())
                self.assertEqual((os.environ["QT_XCB_GL_INTEGRATION"], os.environ["QT_QUICK_BACKEND"]), ("none", "software"))
        with mock.patch.dict(os.environ, {"QT_XCB_GL_INTEGRATION": "xcb_egl"}, clear=True), probe(-6) as run:
            self.assertFalse(cli.use_software_rendering())  # the user's choice stands
            run.assert_not_called()

    def test_the_opengl_probe_runs_without_qt(self):
        with mock.patch.dict(sys.modules, {"PySide6": None, "PySide6.QtGui": None}):
            with self.assertRaises(SystemExit) as exit_:
                exec(cli._GL_PROBE, {})
        self.assertEqual(exit_.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
