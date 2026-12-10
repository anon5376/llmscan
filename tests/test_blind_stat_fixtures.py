"""Blind statistical watermark analysis on a small synthetic checkpoint.

These tests check the code paths (embedding, owner verification, detector verdicts, sanitizer
bookkeeping). They are not evidence about real models; that is in docs/research/32-36.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from helpers import write_safetensors  # noqa: E402

from llmscan import ops  # noqa: E402
from llmscan.checkpoint import open_checkpoint  # noqa: E402
from llmscan.watermark import Evidence  # noqa: E402
from llmscan.watermark.blind_stat import fixtures, sanitize  # noqa: E402
from llmscan.watermark.blind_stat.bits import pair_test, tensor_bits  # noqa: E402
from llmscan.watermark.blind_stat.detect import detect  # noqa: E402

LAYERS, D, FF = 8, 256, 1536


def bf16(a: np.ndarray) -> np.ndarray:
    """Round float32 to bfloat16 (nearest, ties to even), returned as float32."""
    u = np.ascontiguousarray(a, "<f4").view("<u4").astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return (u.astype("<u4") << 16).view("<f4")


def make_model(path: Path, dtype: str = "BF16", seed: int = 0) -> None:
    g = np.random.default_rng(seed)
    t = {}
    for i in range(LAYERS):
        for name, shape in (("mlp.gate_proj", (FF, D)), ("mlp.up_proj", (FF, D)), ("mlp.down_proj", (D, FF))):
            w = (g.standard_normal(shape) * 0.05).astype(np.float32)
            t[f"model.layers.{i}.{name}.weight"] = (dtype, bf16(w) if dtype == "BF16" else w)
    write_safetensors(path, t)


class BlindStatCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.clean = self.tmp / "clean.safetensors"
        make_model(self.clean)

    def tearDown(self):
        self._tmp.cleanup()

    def embed(self, family: str, **kw) -> tuple[Path, dict]:
        out = self.tmp / f"{family}.safetensors"
        r = fixtures.embed(str(self.clean), str(out), family, "k1", **kw)
        return out, r["secret"]


class FixtureTests(BlindStatCase):
    def test_every_family_verifies_with_its_key_only(self):
        strength = {"lsb_replace": 0, "lsb_match": 0, "lsb_repeat": 0, "qim": 0.05, "dqim": 0.05, "spread": 0.05,
                    "spread_gauss": 0.05, "projection": 0.5, "lowrank": 0.05, "order": 0}
        self.assertEqual(set(strength), set(fixtures.FAMILIES))
        for family in fixtures.FAMILIES:
            with self.subTest(family=family):
                out, secret = self.embed(family, strength=strength[family])
                self.assertTrue(fixtures.verify(str(out), secret)["detected"])
                self.assertFalse(fixtures.verify(str(self.clean), secret)["detected"])
                self.assertFalse(fixtures.verify(str(out), dict(secret, key="other"))["detected"])

    def test_embed_never_touches_the_input(self):
        before = self.clean.read_bytes()
        self.embed("lsb_replace")
        self.assertEqual(self.clean.read_bytes(), before)
        with self.assertRaises(ops.OperationError):
            fixtures.embed(str(self.clean), str(self.clean), "lsb_replace", "k1")

    def test_lsb_match_moves_codes_by_at_most_one(self):
        out, secret = self.embed("lsb_match")
        name = secret["targets"][0]
        with open_checkpoint(str(self.clean)) as a, open_checkpoint(str(out)) as b:
            d = fixtures.read_codes(a, name).astype(np.int64) - fixtures.read_codes(b, name).astype(np.int64)
        self.assertLessEqual(int(np.abs(d).max()), 1)
        self.assertGreater(float((d != 0).mean()), 0.4)


    def test_order_mark_changes_no_value_and_is_invisible(self):
        out, secret = self.embed("order")
        name = "model.layers.2.mlp.up_proj.weight"
        with open_checkpoint(str(self.clean)) as a, open_checkpoint(str(out)) as b:
            self.assertTrue(np.array_equal(np.sort(fixtures.read_codes(a, name)), np.sort(fixtures.read_codes(b, name))))
        self.assertNotEqual(detect(str(out), spectral=False)[0].verdict, "watermark-evidence")
        again = self.tmp / "reperm.safetensors"
        sanitize.sanitize(str(out), str(again), permute=True, low_bits=0)
        self.assertFalse(fixtures.verify(str(again), secret)["detected"])


class PairTestTests(unittest.TestCase):
    def counts(self, seed: int = 0, n: int = 16_000_000) -> np.ndarray:
        w = bf16((np.random.default_rng(seed).standard_normal(n) * 0.05).astype(np.float32))
        return np.bincount(w.view("<u4") >> 16, minlength=1 << 16)

    def test_clean_gaussian_is_near_zero_and_replacement_is_near_one(self):
        c = self.counts()
        clean = pair_test(c, "BF16")
        self.assertGreater(clean.power, 8)
        self.assertLess(abs(clean.z_rate), 4)
        mixed = c.reshape(-1, 2).sum(1).repeat(2) / 2.0  # every low bit replaced by a fair coin
        full = pair_test(mixed, "BF16")
        self.assertGreater(full.z_rate, 8)
        self.assertAlmostEqual(full.rate, 1.0, delta=0.25)


class DetectTests(BlindStatCase):
    def test_clean_bf16_is_not_flagged(self):
        ev, _ = detect(str(self.clean), spectral=False)
        self.assertIsInstance(ev, Evidence)
        self.assertNotEqual(ev.verdict, "watermark-evidence")

    def test_lsb_replacement_is_flagged(self):
        out, _ = self.embed("lsb_replace")
        ev, a = detect(str(out), spectral=False)
        self.assertEqual(ev.verdict, "watermark-evidence")
        self.assertGreater(a["pooled_rate"], 0.6)

    def test_repeating_identifier_is_flagged_and_localized(self):
        out, secret = self.embed("lsb_repeat", count=2, pattern="down_proj")
        ev, _ = detect(str(out), spectral=False)
        self.assertEqual(ev.verdict, "watermark-evidence")
        self.assertEqual(set(secret["targets"]) - set(ev.localization), set())

    def test_lsb_matching_is_missed(self):
        # Negative result kept as a test: +-1 embedding leaves the pair statistic untouched.
        out, _ = self.embed("lsb_match")
        ev, _ = detect(str(out), spectral=False)
        self.assertNotEqual(ev.verdict, "watermark-evidence")

    def test_float32_weights_are_insufficient(self):
        p = self.tmp / "f32.safetensors"
        make_model(p, "F32")
        ev, a = detect(str(p), spectral=False)
        self.assertEqual(ev.verdict, "insufficient-evidence")
        self.assertEqual(a["tested"], 0)

    def test_post_rounding_edit_is_insufficient_not_evidence(self):
        p = self.tmp / "mixed.safetensors"
        g = np.random.default_rng(1)
        t = {}
        for i in range(LAYERS):
            w = bf16((g.standard_normal((FF, D)) * 0.05).astype(np.float32))
            if i == 3:
                w = (w + g.standard_normal(w.shape).astype(np.float32) * 1e-4).astype(np.float32)
            t[f"model.layers.{i}.mlp.up_proj.weight"] = ("F32", w)
        write_safetensors(p, t)
        ev, a = detect(str(p), spectral=False)
        self.assertEqual(ev.verdict, "insufficient-evidence")
        self.assertTrue(a["grid_split"])
        self.assertIn("model.layers.3.mlp.up_proj.weight", ev.localization)

    def test_half_precision_grid_states(self):
        from llmscan.watermark.blind_stat.detect import analyse
        from llmscan.watermark.blind_stat.scan import scan

        g = np.random.default_rng(3)
        native = {f"model.layers.{i}.mlp.up_proj.weight": ("F16", (g.standard_normal((FF, D)) * 0.05).astype(np.float16))
                  for i in range(LAYERS)}
        coarse = {n: ("F16", bf16(w.astype(np.float32)).astype(np.float16)) for n, (_, w) in native.items()}
        for tensors, want in ((native, "native"), (coarse, "coarse")):
            p = self.tmp / f"{want}.safetensors"
            write_safetensors(p, tensors)
            with open_checkpoint(str(p)) as c:
                a = analyse(scan(c, spectral=False))
            self.assertEqual(a["grid"][want], LAYERS)
            self.assertEqual(a["anomaly"]["grid"], {})

    def test_operation_returns_json_evidence(self):
        ops.load_all()
        r = ops.run("watermark.blind_stat_detect", {"model": str(self.clean), "details": True})
        json.dumps(r)
        self.assertIn(r["verdict"], ("no-evidence", "insufficient-evidence"))
        self.assertTrue(ops.get("watermark.blind_stat_detect").experimental)

    def test_cancel(self):
        job = ops.Job()
        job.cancel()
        with self.assertRaises(ops.Cancelled):
            detect(str(self.clean), job, spectral=False)

    def test_tensor_bits_grid_fractions(self):
        with open_checkpoint(str(self.clean)) as c:
            b = tensor_bits(c, "model.layers.0.mlp.up_proj.weight")
        self.assertEqual(b.code, "BF16")
        self.assertEqual(b.numel, FF * D)


class SanitizeTests(BlindStatCase):
    def test_permutation_keeps_the_function_and_breaks_positions(self):
        marked, secret = self.embed("lsb_replace")
        out = self.tmp / "perm.safetensors"
        r = sanitize.sanitize(str(marked), str(out), permute=True, low_bits=0)
        self.assertEqual(r["permuted_blocks"], LAYERS)
        x = np.random.default_rng(2).standard_normal(D).astype(np.float32)
        with open_checkpoint(str(marked)) as a, open_checkpoint(str(out)) as b:
            def mlp(c):
                p = "model.layers.0.mlp."
                h = np.tanh(c.to_float32(p + "gate_proj.weight") @ x) * (c.to_float32(p + "up_proj.weight") @ x)
                return c.to_float32(p + "down_proj.weight") @ h
            np.testing.assert_allclose(mlp(a), mlp(b), rtol=1e-4, atol=1e-6)
        self.assertFalse(fixtures.verify(str(out), secret)["detected"])
        # The owner, holding the unmarked weights, undoes the reordering.
        self.assertTrue(fixtures.verify(str(out), secret, reference=str(self.clean))["detected"])

    def test_low_bits_remove_lsb_mark_and_refuse_overwrite(self):
        marked, secret = self.embed("lsb_replace")
        out = self.tmp / "low.safetensors"
        sanitize.sanitize(str(marked), str(out), permute=False, low_bits=1)
        self.assertFalse(fixtures.verify(str(out), secret)["detected"])
        with self.assertRaises(ops.OperationError):
            sanitize.sanitize(str(marked), str(marked), permute=False, low_bits=1)

    def test_dry_run_writes_nothing(self):
        out = self.tmp / "dry.safetensors"
        sanitize.sanitize(str(self.clean), str(out), dry_run=True)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
