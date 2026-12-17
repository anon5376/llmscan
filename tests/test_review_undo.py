"""Review R1: watermark removal and embed operations must not ship the data that reverses them."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import tiny_llama, write_safetensors
from llmscan import ops, patch

CONFIG = {"model_type": "llama", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
          "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": 2048}


def make_model(path: Path, seed: int = 0) -> Path:
    path.mkdir()
    write_safetensors(path / "model.safetensors", tiny_llama(np.random.default_rng(seed), d=64, ff=128, vocab=2048))
    (path / "config.json").write_text(json.dumps(CONFIG))
    return path


class UndoWithheld(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.model = make_model(self.d / "model")
        self.marked, self.secret = self.d / "marked", self.d / "secret.json"
        ops.run("watermark.blind_stat_fixture_embed", {"model": str(self.model), "out": str(self.marked),
                                                        "secret": str(self.secret), "family": "lsb_replace", "key": "k"})

    def detected(self, model) -> bool:
        return ops.run("watermark.blind_stat_fixture_verify", {"model": str(model), "secret": str(self.secret)})["detected"]

    def files(self, root: Path) -> set[str]:
        return {p.name for p in root.parent.iterdir() if p.name.startswith(root.name + ".")} | {p.name for p in root.iterdir()}

    def test_sanitized_output_cannot_be_rolled_back_to_the_marked_model(self):
        self.assertTrue(self.detected(self.marked))
        clean = self.d / "sanitized"
        result = ops.run("watermark.blind_stat_sanitize", {"model": str(self.marked), "out": str(clean)})
        self.assertFalse(self.detected(clean))
        self.assertIsNone(result["undo"])
        self.assertFalse(any("undo" in name for name in self.files(clean)), self.files(clean))
        manifest = patch.read_manifest(clean)
        self.assertIsNone(manifest["undo"])
        self.assertEqual(manifest["undo_withheld"]["source_id"], manifest["source_id"])
        self.assertFalse(manifest["undo_withheld"]["kept_elsewhere"])
        with self.assertRaisesRegex(ops.OperationError, "undo data withheld"):
            ops.run("patch.rollback", {"export": str(clean), "out": str(self.d / "restored")})
        self.assertFalse((self.d / "restored").exists())
        self.assertEqual(ops.run("patch.verify", {"export": str(clean), "source": ""})["undo"], "withheld")

    def test_marked_copy_does_not_carry_the_unmarked_original_or_the_key(self):
        self.assertFalse(any("undo" in name for name in self.files(self.marked)))
        text = patch.manifest_path(self.marked).read_text()
        manifest = json.loads(text)
        self.assertIn("undo_withheld", manifest)
        self.assertNotIn('"key"', text)
        self.assertNotIn("before_sha256", text)
        for record in manifest["tensors"].values():  # aggregate statistics only: no values, no per-element lists
            self.assertTrue(all(not isinstance(v, (list, dict)) or k == "shape" for k, v in record.items()), record)
        with self.assertRaisesRegex(ops.OperationError, "undo data withheld"):
            ops.run("patch.rollback", {"export": str(self.marked), "out": str(self.d / "restored")})

    def test_undo_can_be_kept_outside_the_output_on_request(self):
        clean, undo = self.d / "sanitized", self.d / "keep" / "undo.bin"
        undo.parent.mkdir()
        result = ops.run("watermark.blind_stat_sanitize", {"model": str(self.marked), "out": str(clean), "undo": str(undo)})
        self.assertEqual(result["undo"], str(undo))
        self.assertFalse(any("undo" in name for name in self.files(clean)))
        self.assertTrue(patch.read_manifest(clean)["undo_withheld"]["kept_elsewhere"])
        with self.assertRaisesRegex(ops.OperationError, "patch="):
            ops.run("patch.rollback", {"export": str(clean), "out": str(self.d / "restored")})
        ops.run("patch.rollback", {"export": str(clean), "patch": str(undo), "out": str(self.d / "restored")})
        self.assertEqual((self.d / "restored" / "model.safetensors").read_bytes(), (self.marked / "model.safetensors").read_bytes())

    def test_undo_path_must_be_new_and_outside_the_output_and_the_input(self):
        for bad in (self.d / "sanitized" / "undo.bin", self.d / "sanitized", self.marked / "undo.bin", self.secret,
                    self.d / "sanitized.llmscan-undo.bin"):
            with self.assertRaises(ops.OperationError, msg=str(bad)):
                ops.run("watermark.blind_stat_sanitize", {"model": str(self.marked), "out": str(self.d / "sanitized"), "undo": str(bad)})
            self.assertFalse((self.d / "sanitized").exists(), bad)

    def test_every_removal_and_embed_operation_withholds_undo(self):
        ops.load_all()
        names = {"watermark.blind_stat_sanitize", "watermark.blind_stat_fixture_embed", "watermark.blind_remove_numeric",
                 "watermark.blind_remove_symmetry", "watermark.canonicalize", "watermark.collusion.embed",
                 "watermark.collusion.attack", "watermark.forensics.canonical_units", "watermark.forensics.permute_units",
                 "watermark.scheme_embed", "watermark.scheme_attack"}
        by_name = {o.name: o for o in ops.all_operations()}
        for name in names:
            self.assertIn("undo", {p.name for p in by_name[name].params}, name)
        for name in names | {"watermark.scheme_bench"}:  # the benchmark keeps marked and attacked copies in its workdir
            self.assertIs(getattr(by_name[name].fn, "__wrapped__", None) is not None, True, name)
        outputs = {
            "watermark.blind_remove_numeric": {"model": str(self.marked), "pattern": "*layers.1.*"},
            "watermark.blind_remove_symmetry": {"model": str(self.marked)},
            "watermark.canonicalize": {"model": str(self.marked)},
            "watermark.forensics.canonical_units": {"model": str(self.marked), "verify": "no"},
            "watermark.forensics.permute_units": {"model": str(self.model), "verify": "no"},
            "watermark.collusion.embed": {"model": str(self.model), "user": 1, "key": "k", "length": 64, "users": 8},
        }
        for i, (name, params) in enumerate(outputs.items()):
            out = self.d / f"out{i}"
            ops.run(name, {**params, "out": str(out)})
            self.assertFalse(any("undo" in f for f in self.files(out)), name)
            self.assertIn("undo_withheld", patch.read_manifest(out), name)

    def test_other_writing_operations_keep_rollback(self):
        out = self.d / "scaled"
        ops.run("patch.scale", {"model": str(self.model), "pattern": "*", "factor": 1.5, "out": str(out)})
        self.assertTrue((out / "llmscan-undo.bin").is_file())
        self.assertNotIn("undo_withheld", patch.read_manifest(out))
        ops.run("patch.rollback", {"export": str(out), "out": str(self.d / "back")})
        self.assertEqual((self.d / "back" / "model.safetensors").read_bytes(), (self.model / "model.safetensors").read_bytes())


if __name__ == "__main__":
    unittest.main()
