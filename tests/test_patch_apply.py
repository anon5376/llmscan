import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import test_patch_support  # noqa: F401  (keeps the history out of the home directory)
from helpers import write_safetensors
from llmscan import patch
from llmscan.checkpoint import open_checkpoint


class ApplyEdit(unittest.TestCase):
    def test_dry_run_then_apply(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "m.safetensors"
            write_safetensors(src, {"a": ("F32", np.ones((2, 2), np.float32)), "b": ("F32", np.zeros(3, np.float32))})
            before = src.read_bytes()
            edit = lambda n, t, c: c.to_float32(n) * 3 if n == "a" else None
            dry = patch.apply_edit(src, None, edit, {"op": "scale"}, dry_run=True)
            self.assertEqual((dry["changed"], dry["max_abs_change"]), (["a"], {"a": 2.0}))
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ["m.safetensors"])
            res = patch.apply_edit(src, Path(d) / "o.safetensors", edit, {"op": "scale"})
            m = json.loads(Path(res["manifest"]).read_text())
            self.assertEqual(m["changed"], ["a"])
            self.assertEqual(m["source_sha256"]["m.safetensors"], patch.sha256(src))
            self.assertEqual(m["output_sha256"]["o.safetensors"], patch.sha256(Path(d) / "o.safetensors"))
            self.assertEqual(src.read_bytes(), before)
            with open_checkpoint(Path(d) / "o.safetensors") as ck:
                np.testing.assert_array_equal(ck.to_float32("a"), np.full((2, 2), 3, np.float32))


if __name__ == "__main__":
    unittest.main()
