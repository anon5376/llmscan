import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import write_safetensors
from llmscan import ops
from llmscan.checkpoint import open_checkpoint
from llmscan.watermark.theory import channels, checks


def bf16(x):
    """Round float32 to the nearest bf16-exact float32 (ties to even)."""
    u = np.ascontiguousarray(x, dtype="<f4").view("<u4").astype(np.uint64)
    return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16).astype("<u4").view("<f4")


def swiglu(rng, layers=6, d=192, ff=576, vocab=600):
    w = lambda *s: ("BF16", bf16(rng.standard_normal(s).astype(np.float32) * 0.05))
    t = {"model.embed_tokens.weight": w(vocab, d)}
    for i in range(layers):
        p = f"model.layers.{i}."
        t.update({p + "self_attn.q_proj.weight": w(d, d), p + "self_attn.o_proj.weight": w(d, d),
                  p + "mlp.gate_proj.weight": w(ff, d), p + "mlp.up_proj.weight": w(ff, d), p + "mlp.down_proj.weight": w(d, ff)})
    return t


class Channels(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.rng = np.random.default_rng(0)

    def survey(self, tensors):
        path = self.root / f"m{len(list(self.root.iterdir()))}.safetensors"
        write_safetensors(path, tensors)
        with open_checkpoint(path) as ck:
            return channels.survey(ck, min_elements=10_000)

    def gauss(self, n=40_000):
        return bf16(self.rng.standard_normal(n).astype(np.float32))

    def test_cast_gaussian_is_uniform_and_never_no_evidence(self):
        r = self.survey({f"w{i}": ("BF16", self.gauss()) for i in range(8)})
        self.assertEqual(r["channels"], {"uniform": 8, "deterministic": 0, "structured": 0})
        self.assertEqual(r["evidence"]["verdict"], "insufficient-evidence")
        self.assertEqual(r["undetectable_capacity_bits"], sum(t["nonzero"] for t in r["tensors"]))

    def test_encrypted_lsb_payload_is_invisible(self):
        def marked():
            u = (self.gauss().view("<u4") & ~np.uint32(1 << 16)) | (self.rng.integers(0, 2, 40_000).astype(np.uint32) << 16)
            return u.view("<f4")
        r = self.survey({f"w{i}": ("BF16", marked()) for i in range(8)})
        self.assertEqual(r["channels"]["uniform"], 8)
        self.assertEqual(r["evidence"]["verdict"], "insufficient-evidence")

    def test_plaintext_lsb_payload_in_a_minority_is_evidence_and_localized(self):
        text = np.unpackbits(np.frombuffer(b"user-0001 " * 500, np.uint8)).astype(np.uint32)
        t = {f"w{i}": ("BF16", self.gauss()) for i in range(12)}
        for i in range(4):
            u = (self.gauss().view("<u4") & ~np.uint32(1 << 16)) | (text << 16)
            t[f"w{i}"] = ("BF16", u.view("<f4"))
        r = self.survey(t)
        self.assertEqual(r["evidence"]["verdict"], "watermark-evidence")
        self.assertEqual(set(r["evidence"]["localization"]), {"w0", "w1", "w2", "w3"})

    def test_bias_shared_by_every_tensor_is_not_evidence(self):
        def biased():
            u = self.gauss().view("<u4")
            return (u & ~(np.uint32(self.rng.random(40_000) < 0.2) << 16)).view("<f4")
        r = self.survey({f"w{i}": ("BF16", biased()) for i in range(8)})
        self.assertEqual(r["channels"]["structured"], 8)
        self.assertEqual(r["evidence"]["verdict"], "insufficient-evidence")

    def test_upcast_f32_is_deterministic_and_partial_use_is_structured(self):
        x = self.gauss()
        y = x.copy()
        y[:50] = np.nextafter(y[:50], np.float32(9))
        r = self.survey({"up": ("F32", x), "used": ("F32", y)})
        by = {t["name"]: t for t in r["tensors"]}
        self.assertEqual(by["up"]["channel"], "deterministic")
        self.assertEqual(by["used"]["channel"], "structured")
        self.assertEqual(by["used"]["elements_using_low16"], 50)
        self.assertEqual(r["evidence"]["verdict"], "watermark-evidence")  # a plain upcast cannot do this
        self.assertEqual(set(r["evidence"]["localization"]), {"used"})

    def test_off_grid_values_anywhere_break_a_codebook(self):
        grid = self.rng.normal(0, 0.02, 16).astype(np.float32)
        x = grid[self.rng.integers(0, 16, 400_000)]
        y = x.copy()
        y[300_000:300_300] = self.rng.normal(0, 0.02, 300).astype(np.float32)  # far from the start of any chunk
        r = self.survey({"grid": ("F32", x), "marked": ("F32", y)})
        by = {t["name"]: t for t in r["tensors"]}
        self.assertEqual(by["grid"]["channel"], "deterministic")
        self.assertEqual(by["grid"]["few_distinct_values"], 16)
        self.assertEqual(by["marked"]["few_distinct_values"], 316)

    def test_signed_zeros_are_counted(self):
        x = self.gauss()
        x[:7] = 0.0
        x[7:10] = -0.0
        t = self.survey({"w": ("BF16", x)})["tensors"][0]
        self.assertEqual((t["positive_zeros"], t["negative_zeros"]), (7, 3))

    def test_f16_upcast_has_13_spare_bits_and_is_deterministic(self):
        x = self.rng.normal(0, 0.02, 40_000).astype(np.float16).astype(np.float32)
        y = x.copy()
        y[:50] = np.nextafter(y[:50], np.float32(9))
        r = self.survey({"up": ("F32", x), "used": ("F32", y)})
        by = {t["name"]: t for t in r["tensors"]}
        self.assertEqual(by["up"]["channel"], "deterministic")
        self.assertEqual(by["up"]["upcast_from"], "F16")
        self.assertLess(by["up"]["fraction_low16_zero"], 0.5)
        self.assertEqual(by["used"]["channel"], "structured")
        self.assertEqual(by["used"]["elements_using_low13"], 50)

    def test_small_tensors_are_skipped(self):
        r = self.survey({"b": ("BF16", self.gauss(100))})
        self.assertEqual(r["tensors"][0]["channel"], "too-small")
        self.assertEqual(r["large_tensors"], 0)


class Operations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        cls.path = Path(cls.dir.name) / "model.safetensors"
        write_safetensors(cls.path, swiglu(np.random.default_rng(1)))
        cls.before = cls.path.read_bytes()

    def test_registered_and_experimental(self):
        for name in ("bounds", "channels", "checks", "leak", "symmetries"):
            self.assertTrue(ops.get(f"watermark.theory_{name}").experimental, name)

    def test_bounds_operation(self):
        r = ops.run("watermark.theory_bounds", {"parameters": 1e8, "amplitude": 0.005, "noise": 1.0, "step": 0.1, "kl_per_token": 1e-6})
        json.dumps(r, allow_nan=False)
        self.assertEqual(set(r) >= {"detection", "noise_removal", "requantization", "distillation"}, True)

    def test_channels_operation(self):
        r = ops.run("watermark.theory_channels", {"model": str(self.path)})
        json.dumps(r, allow_nan=False)
        self.assertEqual(r["evidence"]["verdict"], "insufficient-evidence")

    def test_checks_operation_runs_on_a_synthetic_model_and_writes_nothing(self):
        r = ops.run("watermark.theory_checks", {"model": str(self.path), "sample": 3})
        json.dumps(r, allow_nan=False)
        self.assertEqual(set(r["summary"]), {"P2-synthetic", "P2-real", "P3-decoding", "P4", "P5", "P6", "P7", "P8", "P9", "P11"})
        self.assertTrue(r["summary"]["P2-synthetic"])
        self.assertTrue(r["summary"]["P3-decoding"])
        self.assertEqual(self.path.read_bytes(), self.before)
        self.assertEqual(sorted(p.name for p in self.path.parent.iterdir()), ["model.safetensors"])

    def test_alignment_recovers_a_scrambled_layer(self):
        with open_checkpoint(self.path) as ck:
            r = checks.alignment(ck, seed=3)
        self.assertEqual(r["fraction_neurons_matched"], 1.0)
        self.assertEqual(r["bit_agreement_after_alignment"], 1.0)

    def test_checks_refuse_a_model_without_large_matrices(self):
        tiny = self.path.parent.parent / "tiny.safetensors"
        self.addCleanup(tiny.unlink)
        write_safetensors(tiny, swiglu(np.random.default_rng(0), 1, 8, 16, 32))
        with self.assertRaises(ops.OperationError):
            ops.run("watermark.theory_checks", {"model": str(tiny)})

    def test_missing_model_is_an_operation_error(self):
        with self.assertRaises(ops.OperationError):
            ops.run("watermark.theory_channels", {"model": str(self.path) + ".missing"})


if __name__ == "__main__":
    unittest.main()
