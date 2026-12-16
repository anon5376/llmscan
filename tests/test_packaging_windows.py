"""The frozen Windows entry point (`packaging/windows/llmscan_entry.py`), run from source."""

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ENTRY = Path(__file__).resolve().parents[1] / "packaging" / "windows" / "llmscan_entry.py"


def load():
    spec = importlib.util.spec_from_file_location("llmscan_entry", ENTRY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(ENTRY.is_file(), "packaging/windows is not in this checkout")
class Entry(unittest.TestCase):
    def setUp(self):
        self.entry = load()

    def run_entry(self, *args, cwd=None):
        """Run the entry script the way the frozen executable is run; return (exit code, stdout)."""
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p), PYTHONIOENCODING="utf-8")
        proc = subprocess.run([sys.executable, str(ENTRY), *args], capture_output=True, text=True, env=env,
                              encoding="utf-8", timeout=120, cwd=cwd)
        return proc.returncode, proc.stdout.strip()

    def test_llmscan_commands_are_not_python_commands(self):
        for args in ([], ["app"], ["jobs", "worker", "DIR"], ["--base", "a", "--suspect", "b", "-k", "4", "-j", "2"],
                     ["run", "inspect.summary", "model=m"], ["notes.py"], ["-h"]):
            self.assertIsNone(self.entry.python_command(args), args)

    def test_code_module_and_script_forms(self):
        self.assertEqual(self.run_entry("-c", "import sys; print(sys.argv[1:]); sys.exit(7)", "a", "b"), (7, "['a', 'b']"))
        self.assertEqual(self.run_entry("-I", "-S", "-B", "-c", "print('isolated')"), (0, "isolated"))
        code, out = self.run_entry("-m", "llmscan", "version")
        self.assertEqual(code, 0)
        self.assertTrue(out[:1].isdigit(), out)
        with tempfile.TemporaryDirectory() as d:
            Path(d, "program.py").write_text("import sys; print(__name__, len(sys.argv)); raise SystemExit(5)", encoding="utf-8")
            self.assertEqual(self.run_entry("-I", "-S", "-B", "program.py", cwd=d), (5, "__main__ 1"))

    def test_cli_dispatch_and_worker_reentry(self):
        code, out = self.run_entry("version")
        self.assertEqual(code, 0)
        self.assertTrue(out[:1].isdigit(), out)
        code, out = self.run_entry("jobs", "worker", "--help")
        self.assertEqual(code, 0)
        self.assertIn("job", out)

    def test_app_executable_opens_the_app_without_arguments(self):
        self.assertTrue(self.entry.is_app_executable(os.path.join("x", "llmscan-app.exe")))
        self.assertTrue(self.entry.is_app_executable("LLMScan-App.EXE"))
        self.assertFalse(self.entry.is_app_executable(os.path.join("x", "llmscan.exe")))
        seen = []
        with mock.patch("llmscan.cli.main", side_effect=lambda args: seen.append(args) or 0):
            self.assertEqual(self.entry.main([], executable="llmscan-app.exe"), 0)
            self.assertEqual(self.entry.main([], executable="llmscan.exe"), 0)
            self.assertEqual(self.entry.main(["version"], executable="llmscan-app.exe"), 0)
        self.assertEqual(seen, [["app"], [], ["version"]])

    def test_missing_streams_are_replaced(self):
        with mock.patch.object(sys, "stdout", None), mock.patch.object(sys, "stderr", None), mock.patch.object(sys, "stdin", None):
            self.entry.fix_streams()
            print("goes nowhere")
            print("goes nowhere", file=sys.stderr)
            self.assertEqual(sys.stdin.read(), "")
            for stream in (sys.stdout, sys.stderr, sys.stdin):
                stream.close()


if __name__ == "__main__":
    unittest.main()
