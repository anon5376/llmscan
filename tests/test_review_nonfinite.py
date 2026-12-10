"""Review F4: a checkpoint constant such as GPT-NeoX's masked_bias = -inf must survive a merge and not poison its result."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import tiny_llama, write_safetensors
from llmscan import ops
from llmscan.checkpoint import open_checkpoint

MASK = "model.layers.0.self_attn.masked_bias"


class NonFiniteConstants(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        rng = np.random.default_rng(0)
        base = tiny_llama(rng)
        self.paths = {}
        for name in ("base", "a", "b"):
            t = {n: ("F32", v + (0 if name == "base" else rng.integers(-4, 5, size=v.shape).astype(np.float32) / 16))
                 for n, (_, v) in base.items()}
            t[MASK] = ("F16", np.full((1,), -np.inf, np.float16))
            self.paths[name] = self.d / f"{name}.safetensors"
            write_safetensors(self.paths[name], t)

    def test_every_merge_keeps_the_constant_and_returns_json(self):
        a, b, base = (str(self.paths[k]) for k in ("a", "b", "base"))
        cases = {"linear": {"models": [a, b]}, "slerp": {"models": [a, b], "t": 0.3},
                 "task_arithmetic": {"models": [a, b], "base": base}, "ties": {"models": [a, b], "base": base},
                 "dare": {"models": [a, b], "base": base}, "breadcrumbs": {"models": [a, b], "base": base}}
        for method, params in cases.items():
            out = self.d / f"{method}.safetensors"
            r = ops.run("merge." + method, {**params, "out": str(out)})
            json.dumps(r, allow_nan=False)
            self.assertNotIn(MASK, r["changed"], method)
            self.assertEqual(r["summary"]["non_finite_after"], 0, method)
            with open_checkpoint(out) as ck:
                self.assertEqual(ck.to_float32(MASK).tolist(), [-np.inf], method)
                self.assertTrue(all(np.isfinite(ck.to_float32(n)).all() for n in ck.tensors if n != MASK), method)

    def test_diff_reports_no_difference_for_the_constant(self):
        r = ops.run("merge.diff", {"model": str(self.paths["a"]), "base": str(self.paths["base"])})
        json.dumps(r, allow_nan=False)
        row = next(t for t in r["tensors"] if t["name"] == MASK)
        self.assertEqual((row["delta_norm"], row["max_abs"], row["changed_fraction"]), (0.0, 0.0, 0.0))
        self.assertGreater(r["total_rel_norm"], 0)

    def test_diff_counts_a_value_that_is_non_finite_on_one_side(self):
        t = {MASK: ("F16", np.zeros((1,), np.float16)), "w": ("F32", np.ones((2, 2), np.float32))}
        write_safetensors(self.d / "m.safetensors", t)
        t[MASK] = ("F16", np.full((1,), -np.inf, np.float16))
        write_safetensors(self.d / "n.safetensors", t)
        r = ops.run("merge.diff", {"model": str(self.d / "m.safetensors"), "base": str(self.d / "n.safetensors")})
        json.dumps(r, allow_nan=False)
        self.assertEqual(next(t for t in r["tensors"] if t["name"] == MASK)["non_finite_differences"], 1)


if __name__ == "__main__":
    unittest.main()
