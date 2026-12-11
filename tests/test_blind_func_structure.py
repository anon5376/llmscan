"""Structural blind tests on synthetic checkpoints. These check the code paths, not real-model behaviour;
real-model evidence is in docs/research/41-blind-func-results.md."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from llmscan import ops
from llmscan.checkpoint import open_checkpoint
from llmscan.patch import apply_edit
from llmscan.watermark.blind_func import devfix, gauge, inert
from llmscan.watermark.blind_func.arch import layout
from llmscan.watermark.blind_func.canonical import CanonicalEdit
from helpers import write_safetensors

D, FF, VOCAB, LAYERS, HEADS = 16, 512, 96, 2, 4


def balanced_llama(rng, tied_pool=True):
    """F32 Llama-shaped weights whose MLP neurons are balanced like trained ones (spread 0.02)."""
    def w(*shape):
        return rng.standard_normal(shape).astype(np.float32) * 0.1

    emb = w(VOCAB, D)
    emb[80:] = emb[80] + 1e-5 * rng.standard_normal((VOCAB - 80, D))  # unreachable rows collapsed
    t = {"model.embed_tokens.weight": ("F32", emb), "model.norm.weight": ("F32", np.ones(D, np.float32))}
    for i in range(LAYERS):
        p = f"model.layers.{i}."
        up, down = w(FF, D), w(D, FF)
        r = 0.02 * rng.standard_normal(FF)
        down *= (np.linalg.norm(up, axis=1) / np.linalg.norm(down, axis=0) * np.exp(-r))[None, :]
        t.update({
            p + "input_layernorm.weight": ("F32", np.ones(D, np.float32)),
            p + "post_attention_layernorm.weight": ("F32", np.ones(D, np.float32)),
            p + "self_attn.q_proj.weight": ("F32", w(D, D)), p + "self_attn.k_proj.weight": ("F32", w(D, D)),
            p + "self_attn.v_proj.weight": ("F32", w(D, D)), p + "self_attn.o_proj.weight": ("F32", w(D, D)),
            p + "mlp.gate_proj.weight": ("F32", w(FF, D)), p + "mlp.up_proj.weight": ("F32", up),
            p + "mlp.down_proj.weight": ("F32", down),
        })
    return t


def write_model(root: Path, tensors, tokens=80):
    root.mkdir(parents=True, exist_ok=True)
    write_safetensors(root / "model.safetensors", tensors)
    (root / "config.json").write_text(json.dumps({
        "model_type": "llama", "hidden_size": D, "intermediate_size": FF, "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS, "num_key_value_heads": HEADS, "vocab_size": VOCAB, "tie_word_embeddings": True}))
    (root / "tokenizer.json").write_text(json.dumps({"model": {"vocab": {f"t{i}": i for i in range(tokens)}}, "added_tokens": []}))


def silu(x):
    return x / (1 + np.exp(-x))


def mlp(ckpt, i, x):
    p = f"model.layers.{i}.mlp."
    g, u, d = (ckpt.to_float64(p + n + "_proj.weight") for n in ("gate", "up", "down"))
    return (silu(x @ g.T) * (x @ u.T)) @ d.T


class BlindFuncStructure(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.rng = np.random.default_rng(0)
        self.clean = self.root / "clean"
        write_model(self.clean, balanced_llama(self.rng))

    def tearDown(self):
        self.tmp.cleanup()

    def marked(self, name, make):
        out = self.root / name
        with open_checkpoint(self.clean) as c:
            edit, truth = make(c, layout(c))
            apply_edit(self.clean, out, edit, {"scheme": name})
        for f in ("config.json", "tokenizer.json"):
            (out / f).write_text((self.clean / f).read_text())
        return out, truth

    def test_clean_is_no_evidence(self):
        with open_checkpoint(self.clean) as c:
            self.assertEqual(gauge.detect(c, layout(c)).verdict, "no-evidence")
            self.assertEqual(inert.detect(c, str(self.clean)).verdict, "no-evidence")

    def test_scale_mark_detected_and_localized(self):
        out, truth = self.marked("scale", lambda c, lay: devfix.embed_scale(c, lay, 7, eps=0.2, m=16, rep=8, layers=[1]))
        with open_checkpoint(out) as w, open_checkpoint(self.clean) as c:
            ev = gauge.detect(w, layout(w))
            self.assertEqual(devfix.ber(devfix.verify_scale(w, c, layout(c), truth), truth.bits), 0.0)
            self.assertEqual(ev.verdict, "watermark-evidence")
            self.assertGreater(ev.localization["model.layers.1.mlp.up_proj.weight"], 1.0)
            self.assertLess(ev.localization["model.layers.0.mlp.up_proj.weight"], 1.0)

    def test_permutation_mark_is_invisible(self):
        out, truth = self.marked("perm", lambda c, lay: devfix.embed_perm(c, lay, 3, m=16))
        with open_checkpoint(out) as w, open_checkpoint(self.clean) as c:
            self.assertEqual(devfix.ber(devfix.verify_perm(w, c, layout(w), truth, layout(c)), truth.bits), 0.0)
            a, b = gauge.detect(c, layout(c)), gauge.detect(w, layout(w))
            self.assertEqual(b.verdict, "no-evidence")
            self.assertAlmostEqual(a.score, b.score, places=6)

    def test_inert_rows_detected(self):
        out, truth = self.marked("inert", lambda c, lay: devfix.embed_inert(c, 80, 11, m=16, rows=4, beta=0.5))
        with open_checkpoint(out) as w:
            ev = inert.detect(w, str(out))
            self.assertEqual(ev.verdict, "watermark-evidence")
            self.assertTrue(all(str(r) in ev.findings[0] for r in truth.params["rows"]))

    def test_insufficient_evidence(self):
        full = self.root / "full"
        write_model(full, balanced_llama(self.rng), tokens=VOCAB)  # every row reachable
        with open_checkpoint(full) as c:
            self.assertEqual(inert.detect(c, str(full)).verdict, "insufficient-evidence")
        other = self.root / "other"
        other.mkdir()
        write_safetensors(other / "model.safetensors", {"w": ("F32", np.ones((4, 4), np.float32))})
        with open_checkpoint(other) as c:
            self.assertIsNone(layout(c))
            self.assertEqual(gauge.detect(c, None).verdict, "insufficient-evidence")
        r = ops.run("watermark.blind_func_scan", {"model": str(other)})
        self.assertEqual(r["verdict"], "insufficient-evidence")

    def test_canonicalize_keeps_mlp_function_and_erases_gauge_marks(self):
        out, truth = self.marked("scale", lambda c, lay: devfix.embed_scale(c, lay, 7, eps=0.2, m=16, rep=8, layers=[1]))
        can = self.root / "canon"
        r = ops.run("watermark.canonicalize", {"model": str(out), "out": str(can)})
        self.assertIn("model.layers.1.mlp.up_proj.weight", r["changed"])
        x = self.rng.standard_normal((5, D))
        with open_checkpoint(out) as w, open_checkpoint(can) as k:
            for i in range(LAYERS):
                np.testing.assert_allclose(mlp(w, i, x), mlp(k, i, x), rtol=1e-4, atol=1e-6)
            u = k.to_float64("model.layers.1.mlp.up_proj.weight")
            d = k.to_float64("model.layers.1.mlp.down_proj.weight")
            np.testing.assert_allclose(np.linalg.norm(u, axis=1), np.linalg.norm(d, axis=0), rtol=1e-4)

    def test_canonical_form_is_orbit_invariant(self):
        """Two gauge-equivalent checkpoints canonicalize to the same weights."""
        out, _ = self.marked("perm", lambda c, lay: devfix.embed_perm(c, lay, 3, m=16))
        a, b = self.root / "ca", self.root / "cb"
        for src, dst in ((self.clean, a), (out, b)):
            with open_checkpoint(src) as c:
                apply_edit(src, dst, CanonicalEdit(c, layout(c)), {"op": "canon"})
        with open_checkpoint(a) as x, open_checkpoint(b) as y:
            for name in x.tensors:
                np.testing.assert_allclose(x.to_float64(name), y.to_float64(name), rtol=1e-5, atol=1e-7)

    def test_ops_registered_experimental_and_json(self):
        for name in ("watermark.blind_gauge", "watermark.blind_inert", "watermark.blind_func_scan", "watermark.canonicalize"):
            self.assertTrue(ops.get(name).experimental, name)
        r = ops.run("watermark.blind_func_scan", {"model": str(self.clean)})
        self.assertIn(r["verdict"], ("watermark-evidence", "no-evidence", "insufficient-evidence"))
        json.dumps(r)

    def test_family_wide_offset_is_not_evidence_but_one_layer_is(self):
        """v2: the balance level is family-specific (Gemma 3 sits near +0.9); only a layer unlike the others counts."""
        rng = np.random.default_rng(5)
        t = balanced_llama(rng)
        for k in list(t):
            if k.endswith("up_proj.weight"):
                t[k] = ("F32", t[k][1] * np.float32(np.exp(0.9)))
        write_model(self.root / "offset", t)
        with open_checkpoint(self.root / "offset") as c:
            self.assertEqual(gauge.detect(c, layout(c)).verdict, "no-evidence")
        k = "model.layers.1.mlp.up_proj.weight"
        t[k] = ("F32", t[k][1] * np.float32(np.exp(1.0)))
        write_model(self.root / "onelayer", t)
        with open_checkpoint(self.root / "onelayer") as c:
            ev = gauge.detect(c, layout(c))
        self.assertEqual(ev.verdict, "watermark-evidence")

    def test_attractor_needs_enough_prompts(self):
        from llmscan.watermark.blind_func import attractor
        self.assertEqual(attractor.detect(None, n=16).verdict, "insufficient-evidence")
        self.assertTrue(ops.get("watermark.blind_attractor").experimental)


if __name__ == "__main__":
    unittest.main()
