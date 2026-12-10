"""The desktop app's pure UI helpers (web/desktop/logic.mjs), run under Node when it is installed."""
import subprocess
import unittest

from test_web_report import NODE, ROOT, node_major


@unittest.skipUnless(node_major() >= 20, "needs Node 20 or newer")
class DesktopLogic(unittest.TestCase):
    def test_logic(self):
        done = subprocess.run([NODE, "--test", str(ROOT / "tests" / "web" / "app_desktop.test.mjs")],
                              capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)


if __name__ == "__main__":
    unittest.main()
