"""An output parameter must never name an input, an alias of it, or a path inside an input directory."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import tiny_llama, write_safetensors
from llmscan import ops
from llmscan.checkpoint import open_checkpoint
from llmscan.io import convert

SRC = Path(__file__).resolve().parents[1] / "src"
CONFIG = {"model_type": "llama", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
          "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": 2048}


def snapshot(directory: Path) -> dict:
    return {str(p.relative_to(directory)): p.read_bytes() for p in sorted(directory.rglob("*")) if p.is_file()}


class Case(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        rng = np.random.default_rng(0)
        self.base_t = tiny_llama(rng, d=64, ff=128, vocab=2048)
        self.model = self.directory("model", self.base_t)
        other = {n: ("F32", v + rng.integers(-4, 5, size=v.shape).astype(np.float32) / 16) for n, (_, v) in self.base_t.items()}
        self.other = self.directory("other", other)
        self.before = {p: snapshot(p) for p in (self.model, self.other)}

    def directory(self, name, tensors):
        path = self.d / name
        path.mkdir()
        write_safetensors(path / "model.safetensors", tensors)
        (path / "config.json").write_text(json.dumps(CONFIG))
        return path

    def refused(self, name, **params):
        with self.assertRaises(ops.OperationError):
            ops.run(name, {k: (str(v) if isinstance(v, Path) else v) for k, v in params.items()})
        for path, before in self.before.items():
            self.assertEqual(snapshot(path), before, f"{name} changed {path}")

    def targets(self, source: Path):
        """Names that are the source, alias it, or lie inside it."""
        link, parent = self.d / "link", self.d / "parent"
        for p in (link, parent):
            if p.is_symlink():
                p.unlink()
        link.symlink_to(source)
        parent.symlink_to(self.d)
        return [source, source / "model.safetensors", source / "config.json", source / "new", link,
                link / "new", parent / source.name / "new", parent / source.name / "model.safetensors"]


class SideFiles(Case):
    def test_merge_diff_csv_cannot_replace_or_enter_a_model(self):
        for model in (self.model, self.other):
            for target in self.targets(model):
                self.refused("merge.diff", model=self.other, base=self.model, csv=target)

    def test_merge_diff_csv_still_writes_elsewhere(self):
        out = ops.run("merge.diff", {"model": str(self.other), "base": str(self.model), "csv": str(self.d / "t.csv")})
        self.assertTrue(Path(out["csv"]).read_text().startswith("name,"))

    def test_fixture_secret_cannot_replace_the_weights(self):
        for target in self.targets(self.model):
            self.refused("watermark.blind_stat_fixture_embed", model=self.model, out=self.d / "marked", secret=target,
                         family="lsb_replace")
            self.assertFalse((self.d / "marked").exists())

    def test_fixture_verify_may_read_a_secret_kept_inside_the_model(self):
        marked, secret = self.d / "marked", self.d / "secret.json"
        ops.run("watermark.blind_stat_fixture_embed", {"model": str(self.model), "out": str(marked), "secret": str(secret),
                                                       "family": "lsb_replace"})
        inside = marked / "secret.json"
        inside.write_text(secret.read_text())
        ops.run("watermark.blind_stat_fixture_verify", {"model": str(marked), "secret": str(inside)})

    def test_experiment_record_cannot_enter_the_model_it_ran_on(self):
        for target in (self.model / "model.safetensors", self.model / "config.json", self.model):
            self.refused("lab.experiment", op="inspect.summary", params={"model": str(self.model)}, out=target)

    def test_a_prompt_that_happens_to_be_a_directory_does_not_block_outputs(self):
        ops.refuse_output_on_inputs("x", self.d / "fresh.json", [], nested=[str(self.d), "/"])
        with self.assertRaises(ops.OperationError):
            ops.refuse_output_on_inputs("x", self.model / "config.json", [], nested=[str(self.model)])


class Checkpoints(Case):
    def test_writers_refuse_a_path_inside_the_source_directory(self):
        for target in self.targets(self.model):
            self.refused("convert.precision", model=self.model, out=target, dtype="F32")
            self.refused("export.gguf", model=self.model, out=target)
            self.refused("export.safetensors", model=self.model, out=target)
            self.refused("compress.extract_lora", model=self.other, base=self.model, out=target, rank=2)
            self.refused("watermark.forensics.plant", model=self.model, out=target, channel="metadata")
            self.refused("watermark.forensics.scrub", model=self.model, out=target, verify="no")
            self.refused("merge.linear", models=[str(self.other), str(self.model)], out=target)
            self.refused("patch.scale", model=self.model, out=target, pattern="*norm*", factor=1.5)

    def test_convert_functions_refuse_it_without_the_registry(self):
        with open_checkpoint(self.model) as ckpt:
            for fn in (convert.to_safetensors, convert.to_gguf):
                with self.assertRaises(Exception) as caught:
                    fn(ckpt, self.model / "new")
                self.assertIn("inside the source", str(caught.exception))
        self.assertEqual(snapshot(self.model), self.before[self.model])


class ResultFile(Case):
    def test_result_file_cannot_replace_a_file_of_the_model(self):
        env = {**os.environ, "PYTHONPATH": str(SRC)}
        for target in (self.model / "model.safetensors", self.model / "config.json", self.model / "r.json"):
            run = subprocess.run([sys.executable, "-m", "llmscan", "inspect", "summary", str(self.model), "--result-file", str(target)],
                                 capture_output=True, text=True, env=env, timeout=120)
            self.assertNotEqual(run.returncode, 0, run.stdout)
            self.assertEqual(snapshot(self.model), self.before[self.model])


if __name__ == "__main__":
    unittest.main()
