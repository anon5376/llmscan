"""The desktop app in a real browser (Playwright + Chromium) against the real server.

Skipped unless Playwright is installed (`pip install playwright && playwright install chromium`).
LLMSCAN_APP_MODEL=<model folder> runs the flow on a real model (LLMSCAN_APP_MATCH picks the tensors to edit); LLMSCAN_APP_SHOTS=<dir> keeps screenshots.
"""
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import tiny_llama, write_safetensors
from llmscan import ops
from llmscan.app import AppServer
from llmscan.checkpoint import open_checkpoint

try:
    from playwright.sync_api import sync_playwright
except ImportError:  # pragma: no cover
    sync_playwright = None

TEST_OPS = "llmscan.app.testing_ops"
SHOTS = os.environ.get("LLMSCAN_APP_SHOTS")
MATCH = os.environ.get("LLMSCAN_APP_MATCH", "lm_head")  # which tensors the edit test scales


@unittest.skipIf(sync_playwright is None, "needs Playwright")
class Browser(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._modules = list(ops.MODULES)
        if TEST_OPS not in ops.MODULES:
            ops.MODULES.append(TEST_OPS)
        ops.load_all()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name).resolve()
        real = os.environ.get("LLMSCAN_APP_MODEL")
        if real:
            cls.model = Path(real).resolve()
        else:
            cls.model = cls.dir / "tiny"
            cls.model.mkdir()
            write_safetensors(cls.model / "model.safetensors", tiny_llama(np.random.default_rng(0)))
        cls.app = AppServer(workroot=cls.dir / "work").start()
        cls.pw = sync_playwright().start()
        try:
            cls.browser = cls.pw.chromium.launch()
        except Exception as e:  # browser binary not installed
            cls.pw.stop()
            cls.app.stop()
            cls.tmp.cleanup()
            raise unittest.SkipTest(f"Chromium is not available: {e}")
        if SHOTS:
            Path(SHOTS).mkdir(parents=True, exist_ok=True)

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.pw.stop()
        cls.app.stop()
        cls.tmp.cleanup()
        ops.MODULES[:] = cls._modules

    def setUp(self):
        self.page = self.browser.new_page(viewport={"width": 1180, "height": 820})
        self.problems = []
        self.requests = []
        self.page.on("pageerror", lambda e: self.problems.append(str(e)))
        self.page.on("console", lambda m: m.type == "error" and self.problems.append(m.text))
        self.page.on("request", lambda r: self.requests.append(r.url))
        self.page.goto(self.app.url)
        self.page.wait_for_selector(".welcome")

    def tearDown(self):
        self.page.close()
        self.assertEqual(self.problems, [])
        for url in self.requests:  # nothing leaves the machine, and the token never rides in a URL
            self.assertTrue(url.startswith(self.app.base_url), url)
            self.assertNotIn(self.app.token, url)

    def shot(self, name, show=None):
        if SHOTS:
            if show:  # the outcome box alone: it sits below the fold of the form
                self.page.locator(show).screenshot(path=str(Path(SHOTS) / f"{name}.png"))
                return
            self.page.screenshot(path=str(Path(SHOTS) / f"{name}.png"))

    def open_model(self):
        p = self.page
        p.click("text=Open a model…")
        p.wait_for_selector(".chooser .entry")
        p.fill(".chooser .where input", str(self.model.parent))
        p.keyboard.press("Enter")
        p.wait_for_selector(f'[data-name="{self.model.name}"]')
        self.shot("02-choose-model")
        p.click(f'[data-name="{self.model.name}"]')
        p.wait_for_selector('[data-name="model.safetensors"]')
        p.click("text=Choose this folder")
        p.wait_for_selector("#model >> text=tensors")

    def pick(self, action, op=None):
        self.page.click(f'#actions [data-action="{action}"]')
        if op:
            self.page.check(f'input[name="op"][value="{op}"]')

    def test_token_leaves_the_address_bar(self):
        self.assertNotIn("token", self.page.url)
        self.assertEqual(self.page.url, self.app.base_url)

    def test_ten_actions_and_start_page(self):
        labels = [t.strip() for t in self.page.locator("#actions [data-action]").all_inner_texts()]
        self.assertEqual(labels[:10], ["Inspect", "Compare", "Integrity", "Watermark evidence", "Modify", "Neurons",
                                       "Steering", "Merge", "Evaluate", "Export"])
        self.shot("01-start")
        self.pick("compare")  # no operation registered for it yet: say so instead of showing an empty form
        self.page.wait_for_selector("text=Nothing is installed for this yet.")

    def test_open_inspect(self):
        self.open_model()
        expected = ops.run("inspect.summary", {"model": str(self.model)})
        header = self.page.inner_text("#model")
        self.assertIn(f"{expected['tensors']} tensors", header)
        self.shot("03-model-open")
        self.pick("inspect")
        self.assertEqual(self.page.input_value('[data-param="model"]'), str(self.model))
        self.page.click('[data-run="run"]')
        self.page.wait_for_selector('[data-state="done"]')
        text = self.page.inner_text('[data-state="done"]')
        self.assertIn(f"{expected['parameters']:,}", text)
        self.assertIn(f"{expected['bytes']:,}", text)
        self.shot("04-inspect-result")

    def test_advanced_settings_are_hidden_until_asked(self):
        self.open_model()
        self.pick("more", "test.slow")
        steps = self.page.locator('[data-param="steps"]')
        self.assertFalse(steps.is_visible())
        self.page.click("summary:has-text('Advanced settings')")
        self.assertTrue(steps.is_visible())

    def test_progress_and_cancel(self):
        self.pick("more", "test.slow")
        self.page.fill('[data-param="seconds"]', "60")
        self.page.click('[data-run="run"]')
        self.page.wait_for_selector(".progress-text >> text=/step \\d+ of 30/")
        self.page.wait_for_selector(".progress-text >> text=/about .* left/")
        self.assertGreater(float(self.page.get_attribute(".progress progress", "value")), 0)
        self.assertTrue(self.page.is_disabled('[data-run="run"]'))
        self.shot("05-progress")
        self.page.click("[data-cancel]")
        self.page.wait_for_selector('[data-state="cancelled"]')
        self.assertTrue(self.page.is_enabled('[data-run="run"]'))
        self.shot("06-cancelled")

    def test_errors_are_readable(self):
        self.pick("more", "test.fail")
        self.page.click('[data-run="run"]')
        self.page.wait_for_selector('[data-state="failed"]')
        self.assertIn("this input cannot be used", self.page.inner_text('[data-state="failed"]'))
        self.shot("07-input-error")
        self.page.select_option('[data-param="how"]', "crash")
        self.page.click('[data-run="run"]')
        self.page.wait_for_selector("text=Something went wrong inside llmscan")
        self.assertFalse(self.page.locator(".trace pre").is_visible())  # the traceback is there, but folded away
        self.shot("08-internal-error")
        self.page.select_option('[data-param="how"]', "memory")
        self.page.click('[data-run="run"]')
        self.page.wait_for_selector('[data-state="failed"] >> text=/memory/i')

    def test_field_validation(self):
        self.pick("more", "test.slow")
        self.page.fill('[data-param="seconds"]', "9999")
        self.page.click('[data-run="run"]')
        self.page.wait_for_selector('[data-field="seconds"] .error >> text=Must be at most 600.')
        self.assertEqual(self.page.locator(".progress").count(), 0)

    def test_preview_apply_and_open_result(self):
        self.open_model()
        self.pick("more", "test.scale")
        out = self.dir / "scaled-out"
        self.assertTrue(self.page.input_value('[data-param="out"]').endswith(f"{self.model.name}-scale"))
        self.page.fill('[data-param="out"]', str(out))
        self.page.fill('[data-param="match"]', MATCH)
        self.assertTrue(self.page.is_disabled('[data-run="apply"]'))  # nothing is written before a preview
        self.page.wait_for_selector(".estimate >> text=/Reads .* from disk/")
        self.shot("09-modify-form")
        self.page.click('[data-run="preview"]')
        self.page.wait_for_selector('[data-state="preview"]', timeout=120000)
        with open_checkpoint(self.model) as a:
            names = [n for n in a.tensors if MATCH in n]
            other = next(n for n in a.tensors if MATCH not in n)
        self.assertTrue(names, f"no tensor name contains {MATCH!r}")
        preview = self.page.inner_text('[data-state="preview"]')
        self.assertIn(f"Tensors changed ({len(names)})", preview)
        self.assertIn(names[0], preview)
        self.assertFalse(out.exists())
        self.shot("10-preview", '[data-state="preview"]')
        self.page.fill('[data-param="factor"]', "0.25")  # changed settings need a new preview
        self.assertTrue(self.page.is_disabled('[data-run="apply"]'))
        self.page.fill('[data-param="factor"]', "0.5")
        self.assertTrue(self.page.is_enabled('[data-run="apply"]'))
        self.page.click('[data-run="apply"]')
        self.page.wait_for_selector('[data-state="done"]', timeout=600000)
        self.assertIn(str(out), self.page.inner_text('[data-state="done"] .saved'))
        self.shot("11-applied", '[data-state="done"]')
        with open_checkpoint(self.model) as a, open_checkpoint(out) as b:
            self.assertEqual(list(a.tensors), list(b.tensors))
            for name in names:  # exact: halving only lowers the exponent, in bf16 as in f32
                np.testing.assert_array_equal(b.to_float64(name), a.to_float64(name) * 0.5)
            np.testing.assert_array_equal(b.to_float64(other), a.to_float64(other))
        self.page.click("[data-open-result]")
        self.page.wait_for_selector(f"#model >> text={out.name}")
        self.shot("12-result-opened")
        shutil.rmtree(out, ignore_errors=True)

    def test_specialised_views(self):
        self.pick("more", "test.views")
        self.page.click('[data-run="run"]')
        self.page.wait_for_selector('[data-state="done"]')
        box = self.page.locator('[data-state="done"]')
        self.assertEqual(box.locator("canvas").count(), 2)  # the activation heatmap and one attention map
        self.assertEqual(box.locator(".attention select option").count(), 2)
        text = box.inner_text()
        for expected in ("Activation by layer and neuron", "The capital of France is", "Lyon, I think.",
                         "model.layers.0.mlp.down_proj.weight", "Not enough evidence to say", "ordinary fine-tuning", "evidence, not proof"):
            self.assertIn(expected, text)
        self.assertNotIn("clean", text.lower())
        self.page.set_viewport_size({"width": 1180, "height": 2600})
        self.shot("13-views")


if __name__ == "__main__":
    unittest.main()
