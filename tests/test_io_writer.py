import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import tiny_llama, write_safetensors, write_sharded
from llmscan.checkpoint import open_checkpoint
from llmscan.io import encode, write_like
from llmscan.safetensors_io import CheckpointError


class WriteLike(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        rng = np.random.default_rng(0)
        self.a = rng.standard_normal((4, 6)).astype(np.float32)
        self.b = rng.standard_normal((3,)).astype(np.float32)

    def test_unedited_copy_is_byte_identical(self):
        src = self.root / "m.safetensors"
        write_safetensors(src, {"a": ("BF16", self.a), "b": ("F32", self.b)})
        with open_checkpoint(src) as ck:
            self.assertEqual(write_like(ck, self.root / "copy.safetensors", lambda *_: None), [])
        with open_checkpoint(src) as x, open_checkpoint(self.root / "copy.safetensors") as y:
            self.assertEqual(list(x.tensors), list(y.tensors))
            for n in x.tensors:
                self.assertEqual(b"".join(x.iter_bytes(n)), b"".join(y.iter_bytes(n)))

    def test_edit_changes_one_tensor_and_keeps_source(self):
        src = self.root / "m.safetensors"
        write_safetensors(src, {"a": ("F32", self.a), "b": ("F16", self.b)})
        before = src.read_bytes()
        with open_checkpoint(src) as ck:
            changed = write_like(ck, self.root / "o.safetensors",
                                 lambda n, t, c: c.to_float32(n) * 2 if n == "a" else None)
        self.assertEqual(changed, ["a"])
        self.assertEqual(src.read_bytes(), before)
        with open_checkpoint(self.root / "o.safetensors") as y:
            np.testing.assert_array_equal(y.to_float32("a"), self.a * 2)
            np.testing.assert_array_equal(y.to_float32("b"), self.b.astype(np.float16).astype(np.float32))

    def test_sharded_directory_keeps_layout_and_side_files(self):
        src = self.root / "model"
        write_sharded(src, [{"a": ("F32", self.a)}, {"b": ("F32", self.b)}])
        (src / "config.json").write_text("{}")
        with open_checkpoint(src) as ck:
            write_like(ck, self.root / "out", lambda n, t, c: np.zeros(t.shape) if n == "b" else None)
            names = [f.name for f in ck.files]
        with open_checkpoint(self.root / "out") as y:
            self.assertEqual([f.name for f in y.files], names)
            self.assertFalse(y.to_float32("b").any())
        self.assertTrue((self.root / "out" / "config.json").is_file())

    def test_refuses_existing_output_and_leaves_nothing_on_failure(self):
        src = self.root / "m.safetensors"
        write_safetensors(src, {"a": ("F32", self.a)})
        with open_checkpoint(src) as ck:
            with self.assertRaises(CheckpointError):
                write_like(ck, src, lambda *_: None)
            with self.assertRaises(CheckpointError):
                write_like(ck, self.root / "bad.safetensors", lambda n, t, c: np.zeros((1, 1)))
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["m.safetensors"])

    def test_bf16_rounds_to_nearest_even(self):
        x = np.array([1.0, 1.0 + 2**-8, 1.0 + 3 * 2**-8, 1.0 + 2**-7, -0.0, np.inf], np.float32)
        words = np.frombuffer(encode(x, "BF16"), "<u2").astype(np.uint32) << 16
        np.testing.assert_array_equal(words.view(np.float32),
                                      np.array([1.0, 1.0, 1.0 + 2**-6, 1.0 + 2**-7, -0.0, np.inf], np.float32))


if __name__ == "__main__":
    unittest.main()
