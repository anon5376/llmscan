"""Baseline watermarking schemes on a small synthetic Llama-shaped checkpoint (plumbing only;
the measurements on real models are in docs/research/11-baseline-scheme-reproductions.md)."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import write_safetensors
from llmscan import ops
from llmscan.checkpoint import open_checkpoint
from llmscan.watermark import schemes
from llmscan.watermark.schemes import _common


def model(path: Path, dtype: str = "F32", layers: int = 3, d: int = 32, ff: int = 128, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    t = {}
    for i in range(layers):
        p = f"model.layers.{i}."
        for n, shape in (("mlp.gate_proj", (ff, d)), ("mlp.up_proj", (ff, d)), ("mlp.down_proj", (d, ff)),
                         ("self_attn.q_proj", (d, d))):
            w = (rng.standard_normal(shape) * 0.1).astype(np.float32)
            t[p + n + ".weight"] = (dtype, _common.stored(w, dtype) if dtype != "F32" else w)
    path.mkdir()
    write_safetensors(path / "model.safetensors", t)
    return path


class Baselines(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def roundtrip(self, scheme, dtype="F32", **opt):
        src = model(self.d / f"src-{dtype}", dtype)
        before = (src / "model.safetensors").read_bytes()
        out = self.d / f"out-{scheme}-{dtype}"
        dry = schemes.embed(scheme, src, None, "k", dry_run=True, **opt)
        self.assertTrue(dry["dry_run"])
        self.assertFalse(out.exists())
        res = schemes.embed(scheme, src, out, "k", **opt)
        self.assertEqual((src / "model.safetensors").read_bytes(), before)
        manifest = Path(res["manifest"]).read_text()
        self.assertNotIn('"k"', manifest)
        self.assertEqual(json.loads(manifest)["recipe"]["key_id"], _common.key_id("k"))
        vopt = {k: v for k, v in opt.items() if k in ("message", "bits", "width", "quant_bits")}
        if scheme in ("emmark", "invariants"):
            vopt["reference"] = str(src)
        good = schemes.verify(scheme, out, "k", **vopt)
        self.assertEqual(good["matched"], good["total"])
        self.assertEqual(good["evidence"]["verdict"], "watermark-evidence")
        self.assertLess(good["p_value"], 1e-6)
        for path, key in ((out, "other"), (src, "k")):
            bad = schemes.verify(scheme, path, key, **vopt)
            self.assertEqual(bad["evidence"]["verdict"], "no-evidence", (scheme, str(path), key))
            self.assertGreater(bad["p_value"], 1e-4)
        json.dumps(good)
        with self.assertRaises(Exception):
            schemes.embed(scheme, src, out, "k", **opt)  # never overwrites
        return src, out, vopt

    def test_uchida(self):
        for dtype in ("F32", "BF16", "F16"):
            self.roundtrip("uchida", dtype, message="alice", bits=64)

    def test_uchida_message_is_part_of_the_payload(self):
        _, out, _ = self.roundtrip("uchida", message="alice", bits=64)
        self.assertEqual(schemes.verify("uchida", out, "k", message="bob", bits=64)["evidence"]["verdict"], "no-evidence")

    def test_greedy_residuals(self):
        for dtype in ("F32", "BF16"):
            self.roundtrip("greedy_residuals", dtype, bits=32, width=31)

    def test_emmark(self):
        self.roundtrip("emmark", bits=40)

    def test_invariants_keeps_values_and_survives_nothing_but_permutation(self):
        src, out, vopt = self.roundtrip("invariants")
        with open_checkpoint(src) as a, open_checkpoint(out) as b:
            n = "model.layers.0.mlp.down_proj.weight"
            np.testing.assert_array_equal(np.sort(a.to_float32(n), axis=1), np.sort(b.to_float32(n), axis=1))
        schemes.attack(out, self.d / "perm", "permute", seed=3)
        v = schemes.verify("invariants", self.d / "perm", "k", **vopt)
        self.assertEqual(v["evidence"]["verdict"], "no-evidence")

    def test_attacks(self):
        src = model(self.d / "a")
        other = model(self.d / "b", seed=1)
        n = "model.layers.1.mlp.up_proj.weight"
        schemes.attack(src, self.d / "p", "prune", 0.5)
        schemes.attack(src, self.d / "q", "quantize", 4)
        schemes.attack(src, self.d / "m", "merge", 0.25, other=str(other))
        schemes.attack(src, self.d / "n", "noise", 0.1)
        with open_checkpoint(src) as a, open_checkpoint(other) as b, open_checkpoint(self.d / "p") as p, \
                open_checkpoint(self.d / "q") as q, open_checkpoint(self.d / "m") as m, open_checkpoint(self.d / "n") as nz:
            w = a.to_float32(n)
            self.assertAlmostEqual(float((p.to_float32(n) == 0).mean()), 0.5, places=2)
            self.assertLessEqual(max(len(np.unique(r)) for r in q.to_float32(n)), 15)
            np.testing.assert_allclose(m.to_float32(n), 0.75 * w + 0.25 * b.to_float32(n), atol=1e-6)
            self.assertAlmostEqual(float((nz.to_float32(n) - w).std() / w.std()), 0.1, places=2)
        with self.assertRaises(ops.OperationError):
            schemes.attack(src, self.d / "x", "merge", 0.5)

    def test_payload_and_pvalue(self):
        a = _common.payload_bits("k", "m", 512)
        np.testing.assert_array_equal(a, _common.payload_bits("k", "m", 512))
        self.assertGreater((a != _common.payload_bits("k2", "m", 512)).mean(), 0.4)
        self.assertAlmostEqual(_common.binom_tail(0, 10), 1.0)
        self.assertAlmostEqual(_common.binom_tail(10, 10), 2 ** -10)
        self.assertAlmostEqual(_common.binom_tail(6, 10), 386 / 1024)
        self.assertAlmostEqual(_common.binom_log10_tail(63000, 63000, 0.01), -126000, places=3)

    def test_operations(self):
        src = model(self.d / "s")
        names = {o.name for o in ops.all_operations()}
        if names:
            self.assertTrue({"watermark.scheme_embed", "watermark.scheme_verify", "watermark.scheme_attack"} <= names)
        r = ops.run("watermark.scheme_embed", {"scheme": "uchida", "model": str(src), "out": str(self.d / "o"),
                                              "key": "k", "message": "m", "options": {"bits": 64}})
        self.assertEqual(r["bits"], 64)
        v = ops.run("watermark.scheme_verify", {"scheme": "uchida", "model": str(self.d / "o"), "key": "k",
                                               "message": "m", "options": {"bits": 64}})
        self.assertEqual(v["matched"], 64)
        with self.assertRaises(ops.OperationError):
            ops.run("watermark.scheme_embed", {"scheme": "uchida", "model": str(src), "out": str(self.d / "o2"),
                                              "key": "k", "options": {"nonsense": 1}})


if __name__ == "__main__":
    unittest.main()
