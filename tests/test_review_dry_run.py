"""Review R6: every writing operation whose edit goes through apply_edit offers dry_run, and a dry run writes nothing."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import tiny_llama, write_safetensors
from llmscan import ops

CONFIG = {"model_type": "llama", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
          "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": 2048}


class DryRun(unittest.TestCase):
    def test_a_dry_run_previews_the_change_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            model = d / "model"
            model.mkdir()
            write_safetensors(model / "model.safetensors", tiny_llama(np.random.default_rng(0), d=64, ff=128, vocab=2048))
            (model / "config.json").write_text(json.dumps(CONFIG))
            copies = []
            for user in (1, 2):
                copies.append(str(d / f"u{user}"))
                ops.run("watermark.collusion.embed", {"model": str(model), "out": copies[-1], "user": user, "key": "k", "length": 64, "users": 8})
            cases = {
                "watermark.blind_stat_fixture_embed": {"model": str(model), "secret": str(d / "secret.json"), "family": "lsb_replace", "key": "k"},
                "watermark.collusion.embed": {"model": str(model), "user": 3, "key": "k", "length": 64, "users": 8},
                "watermark.collusion.attack": {"models": copies},
                "watermark.forensics.permute_units": {"model": str(model)},
                "watermark.forensics.canonical_units": {"model": str(model)},
            }
            before = sorted(str(p) for p in d.rglob("*"))
            for name, params in cases.items():
                r = ops.run(name, {**params, "out": str(d / "out"), "dry_run": True})
                self.assertIs(r["dry_run"], True, name)
                self.assertTrue(r["changed"], name)
                self.assertEqual(sorted(str(p) for p in d.rglob("*")), before, name)
                json.dumps(r, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
