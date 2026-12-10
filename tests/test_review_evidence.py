"""Review R3/R4: copies that merely differ, or differ only in how they were copied, are not watermark evidence."""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import tiny_llama, write_safetensors
from llmscan import ops
from llmscan.watermark.collusion import localize

CONFIG = {"model_type": "llama", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
          "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": 2048}


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.model = self.d / "model"
        self.model.mkdir()
        write_safetensors(self.model / "model.safetensors", tiny_llama(np.random.default_rng(0), d=64, ff=128, vocab=2048))
        (self.model / "config.json").write_text(json.dumps(CONFIG))

    def run_op(self, name, **params):
        return ops.run(name, {k: str(v) if isinstance(v, Path) else v for k, v in params.items()})

    def verdict(self, *models):
        return self.run_op("watermark.collusion.localize", models=[str(m) for m in models])


class Localize(Case):
    def test_ordinary_edits_are_insufficient_evidence(self):
        edits = {
            "scale": ("patch.scale", {"pattern": "*mlp*", "factor": 1.01}),
            "noise": ("modify.tensor", {"select": "q_proj", "action": "noise", "value": 0.01}),
            "quantize": ("compress.quantize", {"include": "*mlp*", "grid": "int4_row"}),
            "prune": ("compress.prune", {"include": "*mlp*", "sparsity": 0.3}),
            "numeric": ("watermark.blind_remove_numeric", {"pattern": "*mlp*"}),
            "sanitize": ("watermark.blind_stat_sanitize", {}),
        }
        for label, (op, params) in edits.items():
            out = self.d / label
            try:
                self.run_op(op, model=self.model, out=out, **params)
            except ops.OperationError as e:
                self.fail(f"{label}: {e}")
            r = self.verdict(self.model, out)
            self.assertGreater(r["tensors_differing"], 0, label)
            self.assertEqual(r["evidence"]["verdict"], "insufficient-evidence", label)
            self.assertFalse(r["basis"]["met"], label)
            self.assertEqual(r["evidence"]["localization"], {}, label)
            self.assertTrue(any(str(localize.TWO_LEVEL_VARIATION) in f for f in r["evidence"]["findings"]), label)

    def test_fingerprinted_copies_meet_the_stated_threshold(self):
        for design in ("dense", "sparse"):
            copies = []
            for user in (1, 2):
                copies.append(self.d / f"{design}{user}")
                self.run_op("watermark.collusion.embed", model=self.model, out=copies[-1], user=user, key="k", length=64, users=8,
                            design=design, density=0.2)
            r = self.verdict(*copies)
            self.assertEqual(r["evidence"]["verdict"], "watermark-evidence", design)
            self.assertTrue(r["basis"]["two_level_steps"], design)
            self.assertIn("threshold", " ".join(r["evidence"]["assumptions"]))

    def test_the_threshold_is_applied_to_every_tensor_not_only_the_rows_shown(self):
        copies = []
        for user in (1, 2):
            copies.append(self.d / f"u{user}")
            self.run_op("watermark.collusion.embed", model=self.model, out=copies[-1], user=user, key="k", length=64, users=8)
        r = self.run_op("watermark.collusion.localize", models=[str(c) for c in copies], tensors=0)
        self.assertEqual((r["tensors"], r["evidence"]["verdict"]), ([], "watermark-evidence"))

    def test_identical_copies_are_no_evidence(self):
        shutil.copytree(self.model, self.d / "copy")
        self.assertEqual(self.verdict(self.model, self.d / "copy")["evidence"]["verdict"], "no-evidence")


class ForensicDiff(Case):
    def diff(self, other):
        return self.run_op("watermark.forensics.diff", models=[str(self.model), str(other)])

    def test_a_recursive_copy_is_not_evidence(self):
        copy = self.d / "copy"
        shutil.copytree(self.model, copy, copy_function=shutil.copyfile)  # like cp -r: new modification times
        for p in copy.iterdir():
            os.utime(p, ns=(1_700_000_000_123_456_789, 1_700_000_000_123_456_789))
        r = self.diff(copy)
        self.assertEqual(r["environment_channels"], ["files.timestamps"])
        self.assertEqual(r["evidence"]["verdict"], "no-evidence")
        self.assertEqual(r["evidence"]["score"], 0.0)
        self.assertTrue(any("not counted" in f for f in r["evidence"]["findings"]))
        self.assertFalse(any(f.startswith("differs from the reference copy") for f in r["evidence"]["findings"]))

    def test_download_records_are_not_evidence(self):
        copy = self.d / "copy"
        shutil.copytree(self.model, copy)
        for root, stamp in ((self.model, "1"), (copy, "2")):
            cache = root / ".cache" / "huggingface" / "download"
            cache.mkdir(parents=True)
            (cache / "config.json.metadata").write_text(f"abc\ndef\n{stamp}\n")
        r = self.diff(copy)
        self.assertIn("download.records", r["environment_channels"])
        self.assertEqual(r["evidence"]["verdict"], "no-evidence")

    def test_a_difference_in_what_was_distributed_is_still_evidence(self):
        for channel in ("json_key_order", "extra_file", "metadata"):
            out = self.d / channel
            self.run_op("watermark.forensics.plant", model=self.model, out=out, channel=channel)
            r = self.diff(out)
            self.assertEqual(r["evidence"]["verdict"], "watermark-evidence", channel)
            self.assertFalse(any("files.timestamps" in f and f.startswith("differs from") for f in r["evidence"]["findings"]), channel)


if __name__ == "__main__":
    unittest.main()
