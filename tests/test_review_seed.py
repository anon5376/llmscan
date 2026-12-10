"""Review R10: a randomised watermark-removal export must not carry the seed that inverts it."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from helpers import tiny_llama, write_safetensors
from llmscan import ops, patch
from llmscan.checkpoint import open_checkpoint
from llmscan.patch import history

CONFIG = {"model_type": "llama", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
          "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": 2048}
SEED = 918273645
RANDOMISED = {
    "watermark.blind_stat_sanitize": {"noise": 0.01},
    "watermark.blind_remove_symmetry": {"method": "permute"},
    "watermark.blind_remove_numeric": {"method": "noise"},
    "watermark.scheme_attack": {"kind": "permute"},
    "watermark.collusion.attack": {"strategy": "noise", "noise": 0.01},
}


def make_model(path: Path, seed: int = 0) -> Path:
    path.mkdir()
    write_safetensors(path / "model.safetensors", tiny_llama(np.random.default_rng(seed), d=64, ff=128, vocab=2048))
    (path / "config.json").write_text(json.dumps(CONFIG))
    return path


def weights(model: Path) -> dict:
    with open_checkpoint(model) as ckpt:
        return {n: ckpt.to_float32(n).copy() for n in ckpt.tensors}


def seeds_in(value) -> list:
    if isinstance(value, dict):
        return [v for k, v in value.items() if k == "seed"] + [s for v in value.values() for s in seeds_in(v)]
    if isinstance(value, list):
        return [s for v in value for s in seeds_in(v)]
    return []


class SeedWithheld(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        patcher = mock.patch.dict(os.environ, {"LLMSCAN_HOME": str(self.d / "home")})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.model = make_model(self.d / "model")
        self.other = make_model(self.d / "other", seed=1)
        ops.load_all()

    def run_op(self, name: str, tag: str, **extra) -> tuple[dict, Path]:
        out = self.d / tag
        source = {"models": [str(self.model), str(self.other)]} if name == "watermark.collusion.attack" else {"model": str(self.model)}
        return ops.run(name, {**source, "out": str(out), **RANDOMISED[name], **extra}), out

    def test_seed_is_never_recorded(self):
        for name in RANDOMISED:
            for tag, extra in (("drawn", {}), ("given", {"seed": SEED}), ("preview", {"seed": SEED, "dry_run": True})):
                with self.subTest(name=name, seed=tag):
                    result, out = self.run_op(name, f"{name}-{tag}", **extra)
                    json.dumps(result, allow_nan=False)
                    self.assertNotIn(str(SEED), json.dumps(result))
                    if tag == "preview":
                        self.assertEqual(seeds_in(result), ["withheld"])
                        continue
                    manifest = patch.read_manifest(out)
                    self.assertEqual(manifest["recipe"]["seed"], "withheld")
                    self.assertEqual(seeds_in(manifest), ["withheld"])
                    self.assertTrue(all(s == "withheld" for s in seeds_in(result)), result)
                    for path in [p for p in self.d.rglob("*") if p.is_file() and p.suffix != ".safetensors"]:
                        self.assertNotIn(str(SEED), path.read_text(errors="replace"), path)
        records = list(history.events())
        self.assertTrue(records)
        self.assertTrue(all(s == "withheld" for s in seeds_in(records)))

    def test_given_seed_repeats_and_drawn_seed_does_not(self):
        for name in RANDOMISED:
            with self.subTest(name=name):
                a = weights(self.run_op(name, name + "-a", seed=SEED)[1])
                b = weights(self.run_op(name, name + "-b", seed=SEED)[1])
                c = weights(self.run_op(name, name + "-c")[1])
                e = weights(self.run_op(name, name + "-e")[1])
                self.assertTrue(all(np.array_equal(a[n], b[n]) for n in a))
                self.assertTrue(any(not np.array_equal(c[n], e[n]) for n in c))
                self.assertTrue(any(not np.array_equal(a[n], c[n]) for n in a))

    def test_omitted_seed_comes_from_the_operating_system(self):
        with mock.patch("llmscan.patch.os.urandom", return_value=b"\x07" * 8) as urandom:
            a = weights(self.run_op("watermark.blind_stat_sanitize", "u1")[1])
            b = weights(self.run_op("watermark.blind_stat_sanitize", "u2")[1])
        self.assertEqual(urandom.call_count, 2)
        self.assertTrue(all(np.array_equal(a[n], b[n]) for n in a))

    def test_sanitized_export_cannot_be_unpermuted_from_its_manifest(self):
        from llmscan.watermark.blind_stat import sanitize as s
        marked, secret = self.d / "marked", self.d / "secret.json"
        ops.run("watermark.blind_stat_fixture_embed", {"model": str(self.model), "out": str(marked), "secret": str(secret),
                                                        "family": "spread", "key": "k"})
        clean = self.d / "clean"
        ops.run("watermark.blind_stat_sanitize", {"model": str(marked), "out": str(clean), "low_bits": 0})
        seed = patch.read_manifest(clean)["recipe"]["seed"]
        with open_checkpoint(clean) as ckpt:
            blocks = s.mlp_blocks(dict(ckpt.tensors))
        self.assertTrue(blocks)

        def edit(name, info, ckpt):
            if name not in blocks:
                return None
            prefix, axis, width = blocks[name]
            return np.take(ckpt.to_float32(name), np.argsort(s._rng(seed, prefix, "perm").permutation(width)), axis=axis)

        patch.apply_edit(clean, self.d / "inverted", edit, {"operation": "invert"})
        before, after = weights(marked), weights(self.d / "inverted")
        self.assertTrue(all(not np.array_equal(before[n], after[n]) for n in blocks))

    def test_every_randomised_removal_operation_uses_the_shared_seed_parameter(self):
        by_name = {o.name: o for o in ops.all_operations()}
        for name in RANDOMISED:
            seed = {p.name: p for p in by_name[name].params}["seed"]
            self.assertIsNone(seed.default, name)
            self.assertIsNotNone(getattr(by_name[name].fn, "__wrapped__", None), name)
        for op in ops.all_operations():
            if getattr(op.fn, "__wrapped__", None) is not None and op.name.startswith("watermark."):
                for p in op.params:
                    if p.name == "seed" and op.writes:
                        self.assertIsNone(p.default, op.name)


if __name__ == "__main__":
    unittest.main()
