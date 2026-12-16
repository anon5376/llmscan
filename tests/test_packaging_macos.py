"""What the frozen macOS application relies on: no resolver call at startup, seeing that a worker has exited, and the entry point's dispatch."""
import contextlib
import importlib.util
import io
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from llmscan import jobs
from llmscan.app import AppServer

ENTRY = Path(__file__).resolve().parents[1] / "packaging" / "macos" / "llmscan_entry.py"


def load_entry():
    spec = importlib.util.spec_from_file_location("llmscan_entry", ENTRY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Startup(unittest.TestCase):
    def test_server_never_asks_the_resolver(self):
        # a reverse lookup of 127.0.0.1 raises the macOS local-network prompt in an app bundle and blocks startup
        def refuse(*args, **kwargs):
            raise AssertionError("the app server asked the resolver for a name")

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(socket, "getfqdn", refuse), \
                mock.patch.object(socket, "gethostbyaddr", refuse):
            app = AppServer(workroot=Path(tmp))
            try:
                self.assertEqual(app._httpd.server_address[0], "127.0.0.1")
                self.assertEqual(app._httpd.server_name, "127.0.0.1")
                self.assertEqual(app._httpd.server_port, app.port)
            finally:
                app._httpd.server_close()


@unittest.skipUnless(ENTRY.is_file(), "macOS packaging is not in this checkout")
class Entry(unittest.TestCase):
    def setUp(self):
        self.entry = load_entry()
        self.argv = list(sys.argv)

    def tearDown(self):
        sys.argv[:] = self.argv

    def run_main(self, *args):
        sys.argv = ["llmscan", *args]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = self.entry.main()
        return code, out.getvalue()

    def test_no_arguments_opens_the_app(self):
        for args in ((), ("-psn_0_12345",)):
            with mock.patch("llmscan.app.cli.main", return_value=0) as app_main:
                self.assertEqual(self.run_main(*args)[0], 0)
            app_main.assert_called_once_with([])

    def test_arguments_reach_the_full_cli(self):
        code, out = self.run_main("version")
        self.assertEqual(code, 0)
        self.assertTrue(out.strip())
        with mock.patch("llmscan.cli.main", return_value=7) as cli_main:
            self.assertEqual(self.run_main("jobs", "worker", "/some/dir")[0], 7)
        cli_main.assert_called_once_with(["jobs", "worker", "/some/dir"])

    def test_runs_what_llmscan_starts_with_sys_executable(self):
        code, out = self.run_main("-c", "import sys; print(sys.argv)", "a")
        self.assertEqual((code, out.strip()), (0, "['-c', 'a']"))
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "program.py"
            script.write_text("import sys\nprint(__name__, sys.argv[1:])\n", encoding="utf-8")
            code, out = self.run_main("-I", "-S", "-B", str(script), "x")
            self.assertEqual((code, out.strip()), (0, "__main__ ['x']"))
        with self.assertRaises(SystemExit) as exit_, contextlib.redirect_stdout(io.StringIO()) as out:
            sys.argv = ["llmscan", "-m", "llmscan", "version"]
            self.entry.main()  # llmscan/__main__.py ends in sys.exit
        self.assertEqual(exit_.exception.code, 0)
        self.assertTrue(out.getvalue().strip())

    def test_a_command_is_not_mistaken_for_python(self):
        self.assertIsNone(self.entry.as_python(["run", "inspect.summary", "model=x.py"]))
        self.assertIsNone(self.entry.as_python(["missing-script.py"]))


@unittest.skipIf(os.name == "nt", "POSIX process states")
class WorkerLiveness(unittest.TestCase):
    def test_an_exited_child_nobody_waited_for_is_not_alive(self):
        child = subprocess.Popen([sys.executable, "-c", "pass"])
        self.addCleanup(child.wait)
        self.assertTrue(jobs.pid_alive(os.getpid()))
        self.assertTrue(jobs.pid_alive(1))  # another user's process: no permission is not absence
        deadline = time.time() + 30
        while jobs.pid_alive(child.pid) and time.time() < deadline:  # a zombie until child.wait()
            time.sleep(0.02)
        self.assertFalse(jobs.pid_alive(child.pid))


if __name__ == "__main__":
    unittest.main()
