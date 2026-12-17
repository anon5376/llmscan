"""Conversion between safetensors precisions and GGUF, resuming, cancelling, and hashing."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from helpers import tiny_llama, write_safetensors, write_sharded
from llmscan import ops
from llmscan.checkpoint import open_checkpoint
from llmscan.io import convert, hashing
from llmscan.io.names import qk_row_order
from llmscan.safetensors_io import CheckpointError


def model_dir(root: Path, name: str = "model", sharded: bool = False, model_type: str = "llama") -> Path:
    d = root / name
    d.mkdir()
    tensors = tiny_llama(np.random.default_rng(0), layers=2, d=64, ff=128, vocab=96)
    del tensors["lm_head.weight"]
    if sharded:
        items = list(tensors.items())
        write_sharded(d, [dict(items[:9]), dict(items[9:])])
    else:
        write_safetensors(d / "model.safetensors", tensors)
    (d / "config.json").write_text(json.dumps({
        "model_type": model_type, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 96, "max_position_embeddings": 128,
        "rms_norm_eps": 1e-5, "tie_word_embeddings": True}))
    (d / "tokenizer.json").write_text("{}")
    return d


def values(ckpt) -> dict:
    return {n: ckpt.to_float32(n) for n in ckpt.tensors}


class Temp(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)

    def run_op(self, name, **params):
        return ops.run(name, {k: str(v) if isinstance(v, Path) else v for k, v in params.items()})


class Precision(Temp):
    def test_every_precision_and_back(self):
        src = model_dir(self.root)
        with open_checkpoint(src) as c:
            want = values(c)
        for dtype, exact in (("F32", True), ("F16", True), ("F64", True), ("BF16", True),
                             ("F8_E4M3", False), ("F8_E5M2", False)):
            with self.subTest(dtype=dtype):
                out = self.root / f"out-{dtype}"
                r = self.run_op("convert.precision", model=src, out=out, dtype=dtype)
                self.assertEqual(r["dtypes"], {dtype: len(want)})
                self.assertIn("config.json", r["files"])
                self.assertTrue((out / "tokenizer.json").is_file())
                with open_checkpoint(out) as c:
                    self.assertEqual(list(c.tensors), list(want))
                    for n, w in want.items():
                        if exact:  # the test values are multiples of 1/16 in [-2, 2)
                            np.testing.assert_array_equal(c.to_float32(n), w)
                        else:
                            np.testing.assert_allclose(c.to_float32(n), w, rtol=0.13, atol=0.02)
                self.assertFalse(list(self.root.glob("*.partial")) + list(out.glob("*.journal")) + list(out.glob(".llmscan*")))

    def test_unchanged_precision_copies_bytes(self):
        src = model_dir(self.root)
        r = self.run_op("convert.precision", model=src, out=self.root / "copy.safetensors")
        self.assertEqual((r["copied"], r["converted"]), (r["tensors"], 0))
        with open_checkpoint(src) as a, open_checkpoint(self.root / "copy.safetensors") as b:
            self.assertEqual(hashing.manifest(a)["bytes_digest"], hashing.manifest(b)["bytes_digest"])

    def test_resharding_writes_an_index_and_reads_back(self):
        src = model_dir(self.root)
        out = self.root / "shards"
        r = self.run_op("convert.precision", model=src, out=out, max_shard_gb=20000 / (1 << 30))
        shards = sorted(p.name for p in out.glob("model-*.safetensors"))
        self.assertGreater(len(shards), 2)
        index = json.loads((out / "model.safetensors.index.json").read_text())
        self.assertEqual(sorted(set(index["weight_map"].values())), shards)
        self.assertTrue(all(p.stat().st_size <= 20000 + 4096 for p in out.glob("model-*.safetensors")))
        with open_checkpoint(src) as a, open_checkpoint(out) as b:
            self.assertEqual(r["tensors"], len(a.tensors))
            self.assertEqual(hashing.manifest(a)["bytes_digest"], hashing.manifest(b)["bytes_digest"])
        # and shards merge back into one file
        self.run_op("convert.precision", model=out, out=self.root / "one.safetensors")
        with open_checkpoint(src) as a, open_checkpoint(self.root / "one.safetensors") as b:
            self.assertEqual(hashing.manifest(a)["bytes_digest"], hashing.manifest(b)["bytes_digest"])

    def test_sharded_source(self):
        src = model_dir(self.root, sharded=True)
        self.run_op("convert.precision", model=src, out=self.root / "o", dtype="F16")
        with open_checkpoint(src) as a, open_checkpoint(self.root / "o") as b:
            self.assertEqual(hashing.manifest(a)["values_digest"], hashing.manifest(b)["values_digest"])

    def test_refuses_existing_output_and_wrong_format(self):
        src = model_dir(self.root)
        with self.assertRaisesRegex(ops.OperationError, "already exists"):
            self.run_op("convert.precision", model=src, out=src)
        with self.assertRaisesRegex(ops.OperationError, "use convert.precision"):
            self.run_op("export.safetensors", model=src, out=self.root / "x")
        with self.assertRaisesRegex(ops.OperationError, "use export.gguf"):
            self.run_op("convert.requantize", model=src, out=self.root / "x.gguf", dtype="Q8_0")


class GGUF(Temp):
    def test_export_and_back_is_lossless_at_f32_and_f16(self):
        src = model_dir(self.root)
        with open_checkpoint(src) as c:
            want = values(c)
        for dtype in ("F32", "F16", "BF16"):
            with self.subTest(dtype=dtype):
                gguf = self.root / f"m-{dtype}.gguf"
                r = self.run_op("export.gguf", model=src, out=gguf, dtype=dtype)
                self.assertIn("no metadata_from", r["warnings"][0])
                with open_checkpoint(gguf) as g:
                    self.assertEqual(g.metadata["general.architecture"], "llama")
                    self.assertEqual(g.metadata["llama.block_count"], 2)
                    self.assertEqual(g.metadata["llama.attention.head_count"], 4)
                    self.assertIn("blk.1.attn_q.weight", g.tensors)
                    self.assertEqual(g.tensors["blk.0.attn_norm.weight"].dtype, "F32")
                    self.assertEqual(g.tensors["blk.0.ffn_up.weight"].dtype, dtype)
                    # q and k rows are stored in llama.cpp's order
                    q = "model.layers.0.self_attn.q_proj.weight"
                    np.testing.assert_array_equal(g.to_float32("blk.0.attn_q.weight"), want[q][qk_row_order(64, 4, "gguf")])
                    k = "model.layers.1.self_attn.k_proj.weight"
                    np.testing.assert_array_equal(g.to_float32("blk.1.attn_k.weight"), want[k][qk_row_order(32, 2, "gguf")])
                    np.testing.assert_array_equal(g.to_float32("blk.0.attn_v.weight"),
                                                  want["model.layers.0.self_attn.v_proj.weight"])
                back = self.root / f"back-{dtype}"
                self.run_op("export.safetensors", model=gguf, out=back, config_from=src)
                self.assertTrue((back / "config.json").is_file())
                with open_checkpoint(back) as c:
                    self.assertEqual(sorted(c.tensors), sorted(want))
                    for n, w in want.items():
                        np.testing.assert_array_equal(c.to_float32(n), w)
                # value digests agree across the two formats, byte digests do not
                with open_checkpoint(src) as a, open_checkpoint(gguf) as g:
                    ma, mg = hashing.manifest(a), hashing.manifest(g)
                    self.assertEqual(ma["values_digest"], mg["values_digest"])
                    self.assertNotEqual(ma["bytes_digest"], mg["bytes_digest"])
                    self.assertTrue(hashing.verify(g, ma, field="values")["match"])
                    self.assertFalse(hashing.verify(g, ma, field="bytes")["match"])

    def test_quantized_export_and_requantize(self):
        src = model_dir(self.root)
        with open_checkpoint(src) as c:
            want = values(c)
        f32 = self.root / "m.gguf"
        self.run_op("export.gguf", model=src, out=f32, dtype="F32")
        for dtype, tol in (("Q8_0", 0.01), ("Q6_K", 0.03), ("Q5_K", 0.06), ("Q4_K", 0.12), ("Q4_0", 0.14)):
            with self.subTest(dtype=dtype):
                direct, via = self.root / f"d-{dtype}.gguf", self.root / f"v-{dtype}.gguf"
                r = self.run_op("export.gguf", model=src, out=direct, dtype=dtype)
                self.run_op("convert.requantize", model=f32, out=via, dtype=dtype)
                self.assertEqual(direct.read_bytes()[-4096:], via.read_bytes()[-4096:])
                with open_checkpoint(direct) as g:
                    self.assertEqual(g.metadata["general.quantization_version"], 2)
                    self.assertEqual(g.metadata["general.file_type"], convert.FILE_TYPES[dtype])
                    kinds = {t.dtype for t in g.tensors.values()}
                    self.assertIn("F32", kinds)  # vectors stay F32
                    block = g.block_values(dtype)
                    for n, t in g.tensors.items():
                        if len(t.shape) == 2:
                            self.assertEqual(t.dtype, dtype if t.shape[1] % block == 0 else convert.BLOCK_FALLBACK[dtype])
                    back = self.root / f"b-{dtype}.safetensors"
                    convert.to_safetensors(g, back)
                with open_checkpoint(back) as c:
                    err = np.sqrt(sum(((c.to_float32(n) - w) ** 2).sum() for n, w in want.items())
                                  / sum((w ** 2).sum() for w in want.values()))
                    self.assertLess(err, tol)
                    self.assertEqual({t.dtype for t in c.tensors.values()}, {"F32"})
                self.assertEqual(r["tensors"], len(want))

    def test_metadata_from_reproduces_header_order_and_adds_tied_output(self):
        src = model_dir(self.root)
        plain = self.root / "plain.gguf"
        self.run_op("export.gguf", model=src, out=plain, dtype="F16")
        again = self.root / "again.gguf"
        r = self.run_op("export.gguf", model=src, out=again, dtype="F16", metadata_from=plain)
        self.assertEqual(r["warnings"], [])
        self.assertEqual(again.read_bytes(), plain.read_bytes())
        other = model_dir(self.root, "qwen", model_type="qwen2")
        with self.assertRaisesRegex(ops.OperationError, "is a llama model, the source is qwen2"):
            self.run_op("export.gguf", model=other, out=self.root / "x.gguf", metadata_from=plain)

    def test_dry_run_writes_nothing_and_predicts_the_size(self):
        src = model_dir(self.root)
        before = sorted(p.name for p in self.root.iterdir())
        plan = self.run_op("export.gguf", model=src, out=self.root / "o.gguf", dtype="Q4_K", dry_run=True)
        shards = self.run_op("convert.precision", model=src, out=self.root / "o", dtype="F16",
                             max_shard_gb=20000 / (1 << 30), dry_run=True)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), before)
        real = self.run_op("export.gguf", model=src, out=self.root / "o.gguf", dtype="Q4_K")
        self.assertEqual((plan["bytes"], plan["dtypes"]), (real["bytes"], real["dtypes"]))
        self.assertEqual(plan["bytes"], (self.root / "o.gguf").stat().st_size)
        self.assertGreater(len(shards["files"]), 2)

    @unittest.skipUnless(hasattr(__import__("os"), "symlink"), "needs symlinks")
    def test_partial_file_name_is_not_written_through_a_link(self):
        src = model_dir(self.root)
        victim = self.root / "victim.bin"
        victim.write_bytes(b"keep me")
        (self.root / "o.gguf.partial").symlink_to(victim)
        self.run_op("export.gguf", model=src, out=self.root / "o.gguf")
        self.assertEqual(victim.read_bytes(), b"keep me")
        self.assertFalse((self.root / "o.gguf").is_symlink())

    def test_unknown_architecture_is_refused(self):
        src = model_dir(self.root, model_type="gpt2")
        with self.assertRaisesRegex(ops.OperationError, "no GGUF tensor layout"):
            self.run_op("export.gguf", model=src, out=self.root / "x.gguf")
        self.assertFalse((self.root / "x.gguf").exists())

    def test_written_gguf_loads_in_the_gguf_package(self):
        try:
            import gguf
        except ImportError:
            self.skipTest("the gguf package is not installed")
        src = model_dir(self.root)
        out = self.root / "m.gguf"
        self.run_op("export.gguf", model=src, out=out, dtype="Q4_K")
        reader = gguf.GGUFReader(out)
        with open_checkpoint(out) as g:
            self.assertEqual([t.name for t in reader.tensors], list(g.tensors))
            for t in reader.tensors:
                self.assertEqual(t.tensor_type.name, g.tensors[t.name].dtype)
                want = gguf.quants.dequantize(t.data, t.tensor_type)
                np.testing.assert_array_equal(g.to_float32(t.name), np.asarray(want, np.float32).reshape(g.tensors[t.name].shape))


class ResumeAndCancel(Temp):
    def test_interrupted_run_resumes_to_the_same_bytes(self):
        src = model_dir(self.root)
        for workers in (1, 3):
            with self.subTest(workers=workers), mock.patch.object(convert, "SYNC_BYTES", 4096):
                whole, out = self.root / f"whole{workers}.gguf", self.root / f"cut{workers}.gguf"
                with open_checkpoint(src) as c:
                    convert.to_gguf(c, whole, dtype="Q8_0", chunk=1024)
                    calls = 0

                    def stop(fraction, message):
                        nonlocal calls
                        calls += 1
                        if fraction > 0.6:
                            raise ops.Cancelled()

                    with self.assertRaises(ops.Cancelled):
                        convert.to_gguf(c, out, dtype="Q8_0", report=stop, workers=workers, chunk=1024)
                    self.assertFalse(out.exists())
                    partial = out.with_name(out.name + ".partial")
                    self.assertTrue(partial.is_file())
                    with partial.open("ab") as f:  # bytes written after the last journal entry
                        f.write(b"garbage")
                    r = convert.to_gguf(c, out, dtype="Q8_0", workers=workers, chunk=1024)
                self.assertGreater(r["resumed_tensors"], 0)
                self.assertLess(r["resumed_tensors"], r["tensors"])
                self.assertEqual(out.read_bytes(), whole.read_bytes())
                self.assertEqual(sorted(p.name for p in self.root.glob(f"cut{workers}*")), [out.name])

    def test_other_parameters_do_not_reuse_a_partial_file(self):
        src = model_dir(self.root)
        out = self.root / "o.gguf"

        def stop(fraction, message):
            if fraction > 0.6:
                raise ops.Cancelled()

        with open_checkpoint(src) as c, mock.patch.object(convert, "SYNC_BYTES", 4096):
            with self.assertRaises(ops.Cancelled):
                convert.to_gguf(c, out, dtype="Q8_0", report=stop)
            r = convert.to_gguf(c, out, dtype="F16")
            self.assertEqual(r["resumed_tensors"], 0)
            convert.to_gguf(c, self.root / "ref.gguf", dtype="F16")
        self.assertEqual(out.read_bytes(), (self.root / "ref.gguf").read_bytes())

    def test_sharded_directory_resumes_and_checks_parameters(self):
        src = model_dir(self.root)
        out = self.root / "o"
        seen = []

        def stop(fraction, message):
            seen.append(fraction)
            if fraction > 0.5:
                raise ops.Cancelled()

        with open_checkpoint(src) as c:
            with self.assertRaises(ops.Cancelled):
                convert.to_safetensors(c, out, dtype="F16", max_shard_bytes=20000, report=stop)
            self.assertFalse(out.exists())
            done = sorted(p.name for p in (self.root / "o.partial").glob("model-*.safetensors"))
            self.assertTrue(done)
            r = convert.to_safetensors(c, out, dtype="F16", max_shard_bytes=20000)
            self.assertGreater(r["resumed_tensors"], 0)
            convert.to_safetensors(c, self.root / "ref", dtype="F16", max_shard_bytes=20000)
            # a different precision must not pick up the F16 shards
            with self.assertRaises(ops.Cancelled):
                convert.to_safetensors(c, self.root / "p", dtype="F16", max_shard_bytes=20000, report=stop)
            r = convert.to_safetensors(c, self.root / "p", dtype="F32", max_shard_bytes=20000)
            self.assertEqual(r["resumed_tensors"], 0)
        for p in sorted((self.root / "ref").iterdir()):
            self.assertEqual((out / p.name).read_bytes(), p.read_bytes(), p.name)
        with open_checkpoint(self.root / "p") as c:
            self.assertEqual({t.dtype for t in c.tensors.values()}, {"F32"})

    def test_job_cancel_stops_an_operation(self):
        src = model_dir(self.root)
        job = ops.Job()
        job.cancel()
        with self.assertRaises(ops.Cancelled):
            ops.run("export.gguf", {"model": str(src), "out": str(self.root / "o.gguf")}, job)
        self.assertFalse((self.root / "o.gguf").exists())


class Hashing(Temp):
    def test_manifest_is_independent_of_workers_and_detects_a_change(self):
        src = model_dir(self.root)
        with open_checkpoint(src) as c:
            one = hashing.manifest(c, workers=1, files=True)
            many = hashing.manifest(c, workers=4, files=True)
            self.assertEqual(one, many)
            self.assertEqual(len(one["tensors"]), len(c.tensors))
            name = "model.layers.1.mlp.up_proj.weight"
            self.assertEqual(one["tensors"][name]["bytes"], hashing.tensor_bytes_digest(c, name))
            import hashlib
            self.assertEqual(one["tensors"][name]["bytes"], hashlib.sha256(b"".join(c.iter_bytes(name))).hexdigest())
            self.assertEqual(one["files"]["model.safetensors"]["digest"],
                             hashlib.sha256((src / "model.safetensors").read_bytes()).hexdigest())
            from llmscan.io import write_like
            write_like(c, self.root / "edited", lambda n, t, ck: ck.to_float32(n) + 1 if n == name else None)
        with open_checkpoint(self.root / "edited") as c:
            r = hashing.verify(c, one)
            self.assertFalse(r["match"])
            self.assertEqual(r["changed"], [name])
            self.assertEqual((r["missing"], r["unexpected"]), ([], []))

    def test_ops_write_and_verify_a_manifest(self):
        src = model_dir(self.root)
        m = self.run_op("hash.tensors", model=src, out=self.root / "m.json", algorithm="blake2b")
        self.assertNotIn("tensors", m)
        self.assertEqual(json.loads((self.root / "m.json").read_text())["bytes_digest"], m["bytes_digest"])
        self.assertTrue(self.run_op("hash.verify", model=src, manifest=self.root / "m.json")["match"])
        self.run_op("convert.precision", model=src, out=self.root / "f32", dtype="F32")
        self.assertFalse(self.run_op("hash.verify", model=self.root / "f32", manifest=self.root / "m.json")["match"])
        self.assertTrue(self.run_op("hash.verify", model=self.root / "f32", manifest=self.root / "m.json",
                                    field="values")["match"])
        with self.assertRaisesRegex(ops.OperationError, "already exists"):
            self.run_op("hash.tensors", model=src, out=self.root / "m.json")

    def test_support_matrix(self):
        r = self.run_op("formats.support", model=model_dir(self.root))
        self.assertEqual(r["model"]["format"], "safetensors")
        self.assertEqual([t["type"] for t in r["model"]["types"]], ["BF16"])
        rows = {(t["format"], t["type"]): t for t in r["types"]}
        for q in ("Q8_0", "Q4_0", "Q4_K", "Q5_K", "Q6_K"):
            self.assertTrue(rows[("gguf", q)]["decode"] and rows[("gguf", q)]["write"])
        self.assertTrue(rows[("safetensors", "F8_E4M3")]["decode"])
        json.dumps(r)


if __name__ == "__main__":
    unittest.main()
