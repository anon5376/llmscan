import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import write_safetensors
from llmscan import ops
from llmscan.checkpoint import open_checkpoint
from llmscan.watermark.blind_removal import evidence, remove


class BlindRemoval(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source = self.root / "input"
        self.source.mkdir()
        self.rng = np.random.default_rng(42)
        self.cfg = {"model_type": "llama", "hidden_size": 8, "intermediate_size": 12,
                    "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
                    "hidden_act": "silu"}
        p = "model.layers.0."
        self.a = {p + "mlp." + name + ".weight": self.rng.normal(size=shape)
                  for name, shape in (("gate_proj", (12, 8)), ("up_proj", (12, 8)), ("down_proj", (8, 12)))}
        for name, shape in (("gate_proj", 12), ("up_proj", 12), ("down_proj", 8)):
            self.a[p + "mlp." + name + ".bias"] = self.rng.normal(size=shape)
        for name in ("v_proj", "o_proj"):
            self.a[p + "self_attn." + name + ".weight"] = self.rng.normal(size=(4 if name == "v_proj" else 8, 8))
            self.a[p + "self_attn." + name + ".bias"] = self.rng.normal(size=4 if name == "v_proj" else 8)
        self.a["untouched"] = np.array([1., 2.])
        self.save()

    def tearDown(self):
        self.tmp.cleanup()

    def save(self, dtype="F64"):
        (self.source / "config.json").write_text(json.dumps(self.cfg))
        write_safetensors(self.source / "model.safetensors", {n: (dtype, a) for n, a in self.a.items()})

    def apply(self, **params):
        out = self.root / "output"
        result = remove(self.source, out, **params)
        with open_checkpoint(out) as c:
            arrays = {n: c.to_float64(n).copy() for n in c.tensors}
        return result, arrays

    def mlp(self, a, x):
        p = "model.layers.0.mlp."
        g = a[p + "gate_proj.weight"] @ x + a[p + "gate_proj.bias"]
        u = a[p + "up_proj.weight"] @ x + a[p + "up_proj.bias"]
        return a[p + "down_proj.weight"] @ (g / (1 + np.exp(-g)) * u) + a[p + "down_proj.bias"]

    def test_permutation_preserves_gated_function_bias_and_source(self):
        before = (self.source / "model.safetensors").read_bytes()
        result, edited = self.apply(method="permute", seed=5)
        x = self.rng.normal(size=8)
        np.testing.assert_allclose(self.mlp(self.a, x), self.mlp(edited, x), rtol=1e-12, atol=1e-12)
        self.assertEqual(before, (self.source / "model.safetensors").read_bytes())
        np.testing.assert_array_equal(edited["untouched"], self.a["untouched"])
        self.assertEqual(result["evidence"]["verdict"], "insufficient-evidence")
        self.assertTrue(Path(result["manifest"]).exists())
        name = "model.layers.0.mlp.up_proj.weight"
        np.testing.assert_allclose(np.sort(np.linalg.norm(self.a[name], axis=1)),
                                   np.sort(np.linalg.norm(edited[name], axis=1)), rtol=0, atol=0)

    def test_scale_preserves_gated_function_and_signs(self):
        _, edited = self.apply(method="scale", seed=9)
        x = self.rng.normal(size=8)
        np.testing.assert_allclose(self.mlp(self.a, x), self.mlp(edited, x), rtol=1e-12, atol=1e-12)
        name = "model.layers.0.mlp.up_proj.weight"
        np.testing.assert_array_equal(np.sign(self.a[name]), np.sign(edited[name]))

    def test_rotation_preserves_gqa_attention_including_bias(self):
        _, edited = self.apply(method="rotate", seed=5)
        p = "model.layers.0.self_attn."
        inputs = self.rng.normal(size=(8, 3))
        attention = self.rng.uniform(size=(4, 3))
        attention /= attention.sum(axis=1, keepdims=True)
        def output(a):
            v = (a[p + "v_proj.weight"] @ inputs + a[p + "v_proj.bias"][:, None]).reshape(2, 2, 3)
            heads = np.array([v[h // 2] @ attention[h] for h in range(4)]).reshape(8)
            return a[p + "o_proj.weight"] @ heads + a[p + "o_proj.bias"]
        np.testing.assert_allclose(output(self.a), output(edited), rtol=1e-12, atol=1e-12)

    def residual_fixture(self, tied=False):
        p = "model.layers.0."
        self.cfg["tie_word_embeddings"] = tied
        self.a = {"model.embed_tokens.weight": self.rng.normal(size=(5, 8)),
                  "lm_head.weight": self.rng.normal(size=(5, 8)),
                  "model.norm.weight": self.rng.uniform(.5, 2, size=8),
                  p + "input_layernorm.weight": self.rng.uniform(.5, 2, size=8),
                  p + "post_attention_layernorm.weight": self.rng.uniform(.5, 2, size=8),
                  p + "self_attn.o_proj.weight": self.rng.normal(size=(8, 8)),
                  p + "mlp.down_proj.weight": self.rng.normal(size=(8, 12)),
                  p + "mlp.down_proj.bias": self.rng.normal(size=8)}
        for part in ("q_proj", "k_proj", "v_proj"):
            self.a[p + f"self_attn.{part}.weight"] = self.rng.normal(size=(8, 8))
        for part in ("gate_proj", "up_proj"):
            self.a[p + f"mlp.{part}.weight"] = self.rng.normal(size=(12, 8))
        self.save()

    def test_residual_rotation_preserves_logits(self):
        self.residual_fixture()
        result, edited = self.apply(method="residual", seed=3)
        p = "model.layers.0."

        def logits(a, token):
            norm = lambda h, g: h / np.sqrt(np.mean(h * h)) * a[g]
            h = a["model.embed_tokens.weight"][token]
            x = norm(h, p + "input_layernorm.weight")
            q, k, v = (a[p + f"self_attn.{n}_proj.weight"] @ x for n in "qkv")
            h = h + a[p + "self_attn.o_proj.weight"] @ (np.tanh(q @ k) * v)
            x = norm(h, p + "post_attention_layernorm.weight")
            g, u = a[p + "mlp.gate_proj.weight"] @ x, a[p + "mlp.up_proj.weight"] @ x
            h = h + a[p + "mlp.down_proj.weight"] @ (g / (1 + np.exp(-g)) * u) + a[p + "mlp.down_proj.bias"]
            return a["lm_head.weight"] @ norm(h, "model.norm.weight")

        for token in range(5):
            np.testing.assert_allclose(logits(self.a, token), logits(edited, token), rtol=1e-10, atol=1e-10)
        name = p + "mlp.up_proj.weight"
        self.assertLess(abs(np.corrcoef(self.a[name].ravel(), edited[name].ravel())[0, 1]), 0.6)
        self.assertEqual(len(result["tensors"]) if "tensors" in result else 14, 14)

    def test_residual_rotation_rejects_tied_and_layernorm(self):
        self.residual_fixture(tied=True)
        del self.a["lm_head.weight"]
        self.save()
        with self.assertRaisesRegex(ops.OperationError, "untied"):
            remove(self.source, self.root / "o1", method="residual")
        self.cfg.update(tie_word_embeddings=False, model_type="gpt_neox")
        self.a["lm_head.weight"] = self.rng.normal(size=(5, 8))
        self.save()
        with self.assertRaisesRegex(ops.OperationError, "RMSNorm"):
            remove(self.source, self.root / "o2", method="residual")
        self.assertFalse((self.root / "o1").exists() or (self.root / "o2").exists())

    def test_dry_run_no_files(self):
        result = remove(self.source, method="permute", dry_run=True)
        self.assertTrue(result["dry_run"])
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["input"])

    def test_refuse_overwrite(self):
        with self.assertRaises(ops.OperationError):
            remove(self.source, self.source)

    def test_missing_tensor_rejected(self):
        del self.a["model.layers.0.mlp.gate_proj.weight"]
        self.save()
        with self.assertRaises(ops.OperationError):
            self.apply()
        self.assertFalse((self.root / "output").exists())

    def test_incompatible_configuration_rejected(self):
        self.cfg["model_type"] = "custom"
        self.save()
        with self.assertRaises(ops.OperationError):
            self.apply()

    def test_scale_gelu_rejected(self):
        self.cfg["model_type"] = "gpt_neox"
        self.save()
        with self.assertRaises(ops.OperationError):
            self.apply(method="scale")

    def test_invalid_head_groups_rejected(self):
        self.cfg["num_key_value_heads"] = 3
        self.save()
        with self.assertRaises(ops.OperationError):
            self.apply(method="rotate")

    def test_budget_rejected_before_output(self):
        with self.assertRaises(ops.OperationError):
            self.apply(method="noise", max_tensor_mib=0.0001)

    def test_noise_reproducible_across_exports(self):
        result, first = self.apply(method="noise", seed=10, strength=0.2)
        out2 = self.root / "output2"
        remove(self.source, out2, method="noise", seed=10, strength=0.2)
        with open_checkpoint(out2) as c:
            for n in first:
                np.testing.assert_array_equal(first[n], c.to_float64(n))
        self.assertTrue(result["experimental"])

    def test_repair_restores_row_norm(self):
        _, edited = self.apply(method="noise", strength=0.2, repair=True)
        for n in self.a:
            if self.a[n].ndim == 2:
                np.testing.assert_allclose(np.linalg.norm(self.a[n], axis=1),
                                           np.linalg.norm(edited[n], axis=1), rtol=1e-12)

    def test_rank_projection(self):
        name = "model.layers.0.mlp.up_proj.weight"
        _, edited = self.apply(method="lowrank", rank=2, strength=1, pattern=name)
        self.assertEqual(np.linalg.matrix_rank(edited[name]), 2)
        u, s, vh = np.linalg.svd(self.a[name], full_matrices=False)
        np.testing.assert_allclose(edited[name], (u[:, :2] * s[:2]) @ vh[:2], atol=1e-12)

    def test_rank_ge_dimension_identity(self):
        _, edited = self.apply(method="lowrank", rank=256, strength=1)
        for n in edited:
            np.testing.assert_array_equal(self.a[n], edited[n])

    def test_requantize_bounds(self):
        _, edited = self.apply(method="requantize", bits=3, strength=1)
        for n, x in self.a.items():
            if x.ndim == 2:
                step = abs(x).max(axis=1) / 3
                self.assertTrue(np.all(abs(edited[n] - x) <= step[:, None] / 2 + 1e-14))

    def test_zero_and_noop(self):
        for n in self.a:
            self.a[n].fill(0)
        self.save()
        _, edited = self.apply(method="requantize", strength=1, repair=True)
        self.assertTrue(all(np.isfinite(v).all() and not v.any() for v in edited.values()))

    def test_nonfinite_rejected_without_artifact(self):
        self.a["model.layers.0.mlp.up_proj.weight"][0, 0] = np.nan
        self.save()
        with self.assertRaises(ops.OperationError):
            self.apply()
        self.assertFalse((self.root / "output").exists())

    def test_cancelled_before_start(self):
        job = ops.Job()
        job.cancel()
        with self.assertRaises(ops.Cancelled):
            self.apply(job=job)
        self.assertFalse((self.root / "output").exists())

    def test_invalid_inputs(self):
        for args in ({"method": "noise", "strength": float("nan")},
                     {"method": "requantize", "bits": 1},
                     {"method": "lowrank", "rank": 0},
                     {"method": "noise", "pattern": "nomatch"}):
            with self.subTest(args=args), self.assertRaises(ops.OperationError):
                self.apply(**args)

    def test_evidence_always_abstains(self):
        self.assertEqual(evidence().verdict, "insufficient-evidence")
        self.assertIsNone(evidence().confidence)
        self.assertIsNone(evidence().p_value)


if __name__ == "__main__":
    unittest.main()
