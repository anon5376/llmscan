"""Quantized GGUF reading, 8-bit floats, name translation and GGUF write_like."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import GGML, gguf_float, write_gguf, write_safetensors
from llmscan.checkpoint import open_checkpoint
from llmscan.gguf_io import GGUFCheckpoint
from llmscan.io import ggml_quants as q
from llmscan.io import write_like
from llmscan.io.gguf_writer import build_header, encode_fp8, kv_record
from llmscan.io.names import gguf_name_to_hf, gguf_to_hf, hf_name_to_gguf, qk_row_order
from llmscan.safetensors_io import FP8_TABLES, CheckpointError


class Temp(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        self.rng = np.random.default_rng(0)


class QuantizedReading(Temp):
    def make(self, dtype, shape=(6, 512)):
        values = self.rng.standard_normal(shape).astype(np.float32)
        raw = q.encode(dtype, values).tobytes()
        path = self.root / f"{dtype}.gguf"
        write_gguf(path, {"w": (dtype, shape, raw), "b": gguf_float("F32", np.ones(3, np.float32))})
        return path, values, q.decode(dtype, np.frombuffer(raw, np.uint8)).reshape(shape)

    def test_whole_tensor_rows_and_pieces_agree(self):
        for dtype in ("Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"):
            with self.subTest(dtype=dtype):
                path, values, want = self.make(dtype)
                with open_checkpoint(path) as c:
                    self.assertIsInstance(c, GGUFCheckpoint)
                    np.testing.assert_array_equal(c.to_float32("w"), want)
                    # pieces of one block: nothing larger than a block is ever decoded
                    block = c.block_values(dtype)
                    pieces = list(c.iter_float32("w", chunk=block))
                    self.assertEqual({p.size for p in pieces}, {block})
                    np.testing.assert_array_equal(np.concatenate(pieces).reshape(want.shape), want)
                    np.testing.assert_array_equal(c.matrix_rows("w", 2, 5, None, np.float32), want[2:5])
                    cols = np.array([0, 7, 300])
                    np.testing.assert_array_equal(c.matrix_rows("w", 1, 3, cols, np.float64), want[1:3][:, cols])
                    np.testing.assert_array_equal(np.concatenate(list(c.iter_values("w"))), want.reshape(-1))
                    np.testing.assert_array_equal(c.to_float64("w"), want.astype(np.float64))
                    self.assertLess(np.abs(want - values).max(), 2.0)

    def test_piece_size_rounds_down_to_whole_blocks(self):
        path, _, want = self.make("Q4_K", (4, 512))
        with open_checkpoint(path) as c:
            sizes = [p.size for p in c.iter_float32("w", chunk=700)]
            self.assertEqual(sizes, [512] * 4)

    def test_row_order_reads_a_permutation(self):
        path, _, want = self.make("Q5_K", (8, 256))
        order = np.array([3, 2, 7, 6, 1, 0, 5, 4])
        with open_checkpoint(path) as c:
            got = np.concatenate(list(c.iter_rows_float32("w", order, chunk=600))).reshape(8, 256)
            np.testing.assert_array_equal(got, want[order])
            with self.assertRaises(IndexError):
                list(c.iter_rows_float32("w", np.array([8])))

    def test_type_without_decoder_still_gives_bytes(self):
        raw = bytes(range(36)) * 8
        write_gguf(self.root / "m.gguf", {"w": ("Q8_1", (1, 256), raw)})
        with open_checkpoint(self.root / "m.gguf") as c:
            self.assertFalse(c.decodable("Q8_1"))
            self.assertEqual(b"".join(c.iter_bytes("w")), raw)
            with self.assertRaisesRegex(CheckpointError, "dequantization not supported"):
                c.to_float32("w")
            with self.assertRaisesRegex(CheckpointError, "not a supported float type"):
                list(c.iter_float32("w"))

    def test_integer_tensors_are_listed(self):
        write_gguf(self.root / "m.gguf", {"i": (26, (2, 3), np.arange(6, dtype="<i4").tobytes())})
        with open_checkpoint(self.root / "m.gguf") as c:
            self.assertEqual((c.tensors["i"].dtype, c.tensors["i"].nbytes), ("I32", 24))
            self.assertFalse(c.decodable("I32"))


class FP8(Temp):
    def test_e4m3_table_values(self):
        t = FP8_TABLES["F8_E4M3"]
        self.assertEqual(t[0x00], 0.0)
        self.assertEqual(t[0x38], 1.0)
        self.assertEqual(t[0x7E], 448.0)  # the largest finite value
        self.assertEqual(t[0x01], 2.0 ** -9)  # the smallest subnormal
        self.assertEqual(t[0xB8], -1.0)
        self.assertTrue(np.isnan(t[0x7F]) and np.isnan(t[0xFF]))
        self.assertEqual(np.isinf(t).sum(), 0)

    def test_e5m2_table_values(self):
        t = FP8_TABLES["F8_E5M2"]
        self.assertEqual(t[0x3C], 1.0)
        self.assertEqual(t[0x7B], 57344.0)
        self.assertEqual(t[0x01], 2.0 ** -16)
        self.assertTrue(np.isposinf(t[0x7C]) and np.isneginf(t[0xFC]) and np.isnan(t[0x7D]))

    def test_tables_match_torch(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        codes = torch.arange(256, dtype=torch.uint8)
        for name, dtype in (("F8_E4M3", "float8_e4m3fn"), ("F8_E5M2", "float8_e5m2")):
            if not hasattr(torch, dtype):
                self.skipTest("this torch has no float8 types")
            want = codes.view(getattr(torch, dtype)).to(torch.float32).numpy()
            np.testing.assert_array_equal(FP8_TABLES[name], want)

    def test_encode_round_trips_every_code_and_rounds_to_nearest(self):
        for dtype, table in FP8_TABLES.items():
            if dtype == "F8_E8M0":
                continue
            with self.subTest(dtype=dtype):
                finite = np.flatnonzero(np.isfinite(table))
                back = np.frombuffer(encode_fp8(table[finite], dtype), np.uint8)
                np.testing.assert_array_equal(table[back], table[finite])
                np.testing.assert_array_equal(np.signbit(table[back]), np.signbit(table[finite]))
                x = self.rng.standard_normal(5000).astype(np.float32) * 3
                got = table[np.frombuffer(encode_fp8(x, dtype), np.uint8)]
                grid = np.sort(table[np.isfinite(table)])
                best = np.abs(grid[None, :] - x[:, None]).min(axis=1)
                np.testing.assert_allclose(np.abs(got - x), best, rtol=0, atol=1e-7)
                self.assertTrue(np.isnan(table[encode_fp8(np.array([np.nan]), dtype)[0]]))
                self.assertEqual(table[encode_fp8(np.array([1e9]), dtype)[0]], grid[-1])

    def test_safetensors_fp8_tensor_decodes_and_edits(self):
        codes = np.arange(256, dtype=np.uint8).reshape(16, 16)
        codes[codes == 0x7F] = 0
        codes[codes == 0xFF] = 0
        import json
        import struct
        header = json.dumps({"w": {"dtype": "F8_E4M3", "shape": [16, 16], "data_offsets": [0, 256]}}).encode()
        src = self.root / "m.safetensors"
        src.write_bytes(struct.pack("<Q", len(header)) + header + codes.tobytes())
        with open_checkpoint(src) as c:
            want = FP8_TABLES["F8_E4M3"][codes]
            np.testing.assert_array_equal(c.to_float32("w"), want)
            np.testing.assert_array_equal(c.matrix_rows("w", 3, 5, None, np.float32), want[3:5])
            write_like(c, self.root / "o.safetensors", lambda n, t, ck: ck.to_float32(n) * 2)
        with open_checkpoint(self.root / "o.safetensors") as c:
            self.assertEqual(c.tensors["w"].dtype, "F8_E4M3")
            np.testing.assert_array_equal(c.to_float32("w"), np.clip(want * 2, -448, 448))


class Names(unittest.TestCase):
    PAIRS = [
        ("token_embd.weight", "model.embed_tokens.weight"),
        ("output.weight", "lm_head.weight"),
        ("output_norm.weight", "model.norm.weight"),
        ("blk.11.attn_q.weight", "model.layers.11.self_attn.q_proj.weight"),
        ("blk.0.attn_q.bias", "model.layers.0.self_attn.q_proj.bias"),
        ("blk.3.attn_output.weight", "model.layers.3.self_attn.o_proj.weight"),
        ("blk.3.attn_k_norm.weight", "model.layers.3.self_attn.k_norm.weight"),
        ("blk.3.attn_norm.weight", "model.layers.3.input_layernorm.weight"),
        ("blk.3.ffn_norm.weight", "model.layers.3.post_attention_layernorm.weight"),
        ("blk.3.ffn_gate.weight", "model.layers.3.mlp.gate_proj.weight"),
        ("blk.3.ffn_down.weight", "model.layers.3.mlp.down_proj.weight"),
    ]

    def test_both_directions(self):
        for g, hf in self.PAIRS:
            self.assertEqual(gguf_name_to_hf(g), hf)
            self.assertEqual(hf_name_to_gguf(hf), g)

    def test_unknown_names_and_architectures_are_left_alone(self):
        self.assertIsNone(gguf_name_to_hf("blk.0.attn_qkv.weight"))
        self.assertIsNone(hf_name_to_gguf("transformer.h.0.attn.c_attn.weight"))
        self.assertEqual(gguf_to_hf(["token_embd.weight"], "gpt2"), {})
        self.assertEqual(gguf_to_hf(["token_embd.weight", "x"], "qwen2"), {"token_embd.weight": "model.embed_tokens.weight"})

    def test_qk_row_order_matches_llama_cpp_permute(self):
        rows, heads = 24, 3
        w = np.arange(rows * 5).reshape(rows, 5)
        # LlamaModel.permute from convert_hf_to_gguf.py
        want = w.reshape(heads, 2, rows // heads // 2, 5).swapaxes(1, 2).reshape(w.shape)
        to_gguf, to_hf = qk_row_order(rows, heads, "gguf"), qk_row_order(rows, heads, "hf")
        np.testing.assert_array_equal(w[to_gguf], want)
        np.testing.assert_array_equal(want[to_hf], w)
        with self.assertRaises(ValueError):
            qk_row_order(10, 3, "hf")

    def test_reader_exposes_names_and_row_order_for_llama_only(self):
        with tempfile.TemporaryDirectory() as d:
            for arch, permuted in (("llama", True), ("qwen2", False)):
                path = Path(d) / f"{arch}.gguf"
                w = np.arange(64, dtype=np.float32).reshape(8, 8)
                write_gguf(path, {"blk.0.attn_q.weight": gguf_float("F32", w),
                                  "blk.0.attn_v.weight": gguf_float("F32", w)},
                           [("general.architecture", 8, arch), (f"{arch}.attention.head_count", 4, 2)])
                with open_checkpoint(path) as c:
                    self.assertEqual(c.hf_names["blk.0.attn_q.weight"], "model.layers.0.self_attn.q_proj.weight")
                    self.assertEqual(sorted(c.row_order), ["blk.0.attn_q.weight"] if permuted else [])
                    hf = np.concatenate(list(c.iter_hf_float32("blk.0.attn_q.weight"))).reshape(8, 8)
                    want = w[qk_row_order(8, 2, "hf")] if permuted else w
                    np.testing.assert_array_equal(hf, want)


class GGUFWriteLike(Temp):
    def source(self):
        self.w = self.rng.standard_normal((4, 64)).astype(np.float32)
        self.raw = {t: q.encode(t, self.w).tobytes() for t in ("Q8_0", "Q4_0")}
        path = self.root / "m.gguf"
        write_gguf(path, {
            "f32": gguf_float("F32", self.w), "q8": ("Q8_0", (4, 64), self.raw["Q8_0"]),
            "f16": gguf_float("F16", self.w), "q4": ("Q4_0", (4, 64), self.raw["Q4_0"]),
            "odd": ("Q8_1", (1, 32), bytes(36)),
        }, [("general.architecture", 8, "llama"), ("x.list", 9, (8, ["a", "b"])), ("x.pi", 6, 3.25)], alignment=64)
        return path

    def test_unedited_copy_is_the_same_file(self):
        src = self.source()
        with open_checkpoint(src) as c:
            self.assertEqual(write_like(c, self.root / "copy.gguf", lambda *_: None), [])
        self.assertEqual((self.root / "copy.gguf").read_bytes(), src.read_bytes())

    def test_edit_requantizes_only_the_edited_tensor(self):
        src = self.source()
        before = src.read_bytes()
        with open_checkpoint(src) as c:
            changed = write_like(c, self.root / "o.gguf",
                                 lambda n, t, ck: ck.to_float32(n) * 2 if n in ("q8", "f16") else None)
        self.assertEqual(sorted(changed), ["f16", "q8"])
        self.assertEqual(src.read_bytes(), before)
        with open_checkpoint(src) as a, open_checkpoint(self.root / "o.gguf") as b:
            self.assertEqual(a.metadata, b.metadata)
            self.assertEqual([(t.name, t.dtype, t.shape, t.start) for t in a.tensors.values()],
                             [(t.name, t.dtype, t.shape, t.start) for t in b.tensors.values()])
            for n in ("f32", "q4", "odd"):
                self.assertEqual(b"".join(a.iter_bytes(n)), b"".join(b.iter_bytes(n)))
            np.testing.assert_array_equal(b.to_float32("f16"), (a.to_float32("f16") * 2).astype(np.float16))
            np.testing.assert_allclose(b.to_float32("q8"), a.to_float32("q8") * 2, atol=0.03)

    def test_edit_of_a_type_without_encoder_is_refused_and_leaves_nothing(self):
        src = self.source()
        with open_checkpoint(src) as c:
            with self.assertRaisesRegex(CheckpointError, "cannot write edited values as Q8_1"):
                write_like(c, self.root / "o.gguf", lambda n, t, ck: np.zeros(t.shape) if n == "odd" else None)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["m.gguf"])

    def test_refuses_to_overwrite(self):
        src = self.source()
        with open_checkpoint(src) as c:
            with self.assertRaisesRegex(CheckpointError, "already exists"):
                write_like(c, src, lambda *_: None)


class Header(Temp):
    def test_built_header_is_read_back(self):
        records = [kv_record("general.architecture", "qwen2"), kv_record("a.count", 7), kv_record("a.neg", -3),
                   kv_record("a.big", 1 << 40), kv_record("a.rate", 0.5), kv_record("a.flag", True),
                   kv_record("a.words", ["x", "yy"]), kv_record("a.nums", [1, 2, 3])]
        data = np.arange(12, dtype="<f4")
        header, pads = build_header(records, [("t", "F32", (3, 4), 48), ("u", "F16", (2,), 4)], alignment=32)
        self.assertEqual(len(header) % 32, 0)
        path = self.root / "h.gguf"
        path.write_bytes(header + data.tobytes() + b"\0" * pads[0] + np.float16([1, 2]).tobytes() + b"\0" * pads[1])
        with open_checkpoint(path) as c:
            self.assertEqual(c.metadata, {"general.architecture": "qwen2", "a.count": 7, "a.neg": -3, "a.big": 1 << 40,
                                          "a.rate": 0.5, "a.flag": True, "a.words": ["x", "yy"], "a.nums": [1, 2, 3]})
            np.testing.assert_array_equal(c.to_float32("t"), data.reshape(3, 4))
            np.testing.assert_array_equal(c.to_float32("u"), [1, 2])
        try:
            import gguf
        except ImportError:
            return
        r = gguf.GGUFReader(path)
        self.assertEqual([(t.name, list(t.shape)) for t in r.tensors], [("t", [4, 3]), ("u", [2])])
        self.assertEqual(int(r.fields["a.count"].parts[-1][0]), 7)


if __name__ == "__main__":
    unittest.main()
