from __future__ import annotations

import io
import json
import mmap
import struct
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

from helpers import GGML, encode, gguf_float, nbytes_gguf, tiny_llama, write_gguf, write_safetensors, write_sharded
from llmscan import cli, sanitize
from llmscan.gguf_io import GGUFCheckpoint, read_gguf_info
from llmscan.safetensors_io import Checkpoint, read_header_info


def run_cli(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            code = cli.main(list(argv))
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else 1
    return code, out.getvalue(), err.getvalue()


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


class TestAuditAndSanitizeSafetensors(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_metadata_and_container_audit_and_lossless_scrub(self):
        rng = np.random.default_rng(7)
        tensors = {
            "z.weight": ("F32", rng.standard_normal((8, 8)).astype(np.float32)),
            "a.weight": ("F32", rng.standard_normal((8, 8)).astype(np.float32)),
        }
        # Write non-canonical safetensors with KYC/watermark metadata, extra whitespace, and unsorted tensor order.
        blobs, header, offset = [], {
            "__metadata__": {
                "format": "pt",
                "kyc_user_id": "550e8400-e29b-41d4-a716-446655440000",
                "download_timestamp": "2026-12-17T08:00:00Z",
                "watermark_sig": "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4",
            }
        }, 0
        for name, (dt, arr) in tensors.items():
            raw = encode(arr, dt)
            header[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [offset, offset + len(raw)]}
            blobs.append(raw)
            offset += len(raw)
        # Non-canonical indented JSON with trailing spaces
        hbytes = (json.dumps(header, indent=2) + "   ").encode("utf-8")
        src = self.tmp / "watermarked.safetensors"
        src.write_bytes(struct.pack("<Q", len(hbytes)) + hbytes + b"".join(blobs))

        before = sanitize.audit_checkpoint(src)
        self.assertEqual(before.risk_level, "high")
        found_keys = {m["key"] for m in before.metadata_findings}
        self.assertEqual(found_keys, {"kyc_user_id", "download_timestamp", "watermark_sig"})
        issues = {c["issue"] for c in before.container_findings}
        self.assertIn("non-canonical-json-header", issues)
        self.assertIn("unsorted-header-tensors", issues)
        self.assertIn("unsorted-payload-tensors", issues)

        dst = self.tmp / "clean.safetensors"
        cfg = sanitize.SanitizeConfig.from_profile("lossless")
        rep = sanitize.sanitize_checkpoint(src, dst, cfg)
        self.assertEqual(rep.max_abs_delta, 0.0)
        self.assertEqual(set(rep.metadata_keys_stripped), {"kyc_user_id", "download_timestamp", "watermark_sig"})
        self.assertEqual(rep.metadata_keys_kept, ["format"])

        hinfo = read_header_info(dst)
        self.assertTrue(hinfo.is_canonical_json)
        self.assertEqual(hinfo.header_order, ["a.weight", "z.weight"])
        self.assertEqual(hinfo.payload_order, ["a.weight", "z.weight"])
        self.assertEqual(hinfo.metadata, {"format": "pt"})

        after = sanitize.audit_checkpoint(dst)
        self.assertEqual(after.risk_level, "clean")
        self.assertEqual(after.metadata_findings, [])
        self.assertEqual(after.container_findings, [])

        # Strip all metadata (including format=pt)
        dst_all = self.tmp / "clean_nometa.safetensors"
        cfg_all = sanitize.SanitizeConfig.from_profile("lossless")
        cfg_all.strip_all_metadata = True
        sanitize.sanitize_checkpoint(src, dst_all, cfg_all)
        self.assertEqual(read_header_info(dst_all).metadata, {})

    def test_sharded_directory_and_companion_files(self):
        rng = np.random.default_rng(11)
        weights = tiny_llama(rng, layers=1, d=8, ff=16, vocab=16)
        keys = list(weights.keys())
        mid = len(keys) // 2
        src_dir = self.tmp / "model_in"
        write_sharded(src_dir, [
            {k: weights[k] for k in keys[:mid]},
            {k: weights[k] for k in keys[mid:]},
        ])
        (src_dir / "config.json").write_text(json.dumps({"tie_word_embeddings": True}), encoding="utf-8")
        (src_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
        (src_dir / "download_receipt.json").write_text('{"user": "alice@example.com"}', encoding="utf-8")
        (src_dir / ".tracking_token").write_text("secret-id", encoding="utf-8")

        before = sanitize.audit_checkpoint(src_dir)
        extra = {c["file"] for c in before.container_findings if c["issue"] == "extra-directory-entry"}
        self.assertEqual(extra, {"download_receipt.json", ".tracking_token"})

        dst_dir = self.tmp / "model_out"
        cfg = sanitize.SanitizeConfig.from_profile("balanced")
        cfg.seed = 42
        rep = sanitize.sanitize_checkpoint(src_dir, dst_dir, cfg)
        self.assertEqual(rep.mlp_blocks_transformed, 1)
        self.assertEqual(set(rep.companion_files_copied), {"config.json", "tokenizer.json"})
        self.assertEqual(set(rep.companion_files_skipped), {"download_receipt.json", ".tracking_token"})
        self.assertFalse((dst_dir / "download_receipt.json").exists())
        self.assertFalse((dst_dir / ".tracking_token").exists())
        self.assertTrue((dst_dir / "model.safetensors.index.json").is_file())

        # Verify tied lm_head.weight was still written into its shard
        idx = json.loads((dst_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        self.assertIn("lm_head.weight", idx["weight_map"])
        self.assertEqual(idx["metadata"], {})

        after = sanitize.audit_checkpoint(dst_dir)
        self.assertEqual(after.container_findings, [])
        self.assertEqual(after.metadata_findings, [])


class TestFloatScrubbingAndWatermarkErasure(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_negative_zero_nan_and_subnormal_scrubbing(self):
        # Construct F32 tensor with -0.0, non-canonical NaN payload, and subnormal value
        bits = np.array([
            0x80000000,  # -0.0
            0x80000000,  # -0.0
            0x7FC12345,  # non-canonical quiet NaN with payload
            0x00000007,  # subnormal
            0x3F800000,  # +1.0
            0xBF800000,  # -1.0
        ], dtype="<u4")
        arr = bits.view("<f4").reshape(2, 3)
        src = self.tmp / "anomalies.safetensors"
        write_safetensors(src, {"w.weight": ("F32", arr)})

        before = sanitize.audit_checkpoint(src)
        self.assertEqual(before.negative_zero_count, 2)
        self.assertEqual(before.nan_count, 1)
        self.assertEqual(before.non_canonical_nan_count, 1)
        self.assertEqual(before.subnormal_count, 1)
        self.assertEqual(before.risk_level, "high")

        dst = self.tmp / "cleaned.safetensors"
        cfg = sanitize.SanitizeConfig.from_profile("lossless")
        cfg.flush_subnormals = True
        rep = sanitize.sanitize_checkpoint(src, dst, cfg)
        self.assertEqual(rep.negative_zeros_cleared, 2)
        self.assertEqual(rep.nans_canonicalized, 1)
        self.assertEqual(rep.subnormals_flushed, 1)

        after = sanitize.audit_checkpoint(dst)
        self.assertEqual(after.negative_zero_count, 0)
        self.assertEqual(after.non_canonical_nan_count, 0)
        self.assertEqual(after.subnormal_count, 0)
        self.assertEqual(after.nan_count, 1)

    def test_lsb_watermark_erasure_makes_two_user_copies_identical(self):
        rng = np.random.default_rng(123)
        base = rng.standard_normal((32, 32)).astype(np.float32)
        base_bits = base.view("<u4")

        # User A gets LSBs set to 0b11, User B gets LSBs set to 0b00 (2-bit covert watermark)
        # Keep base rounded to 4-bit grid first so ±2-bit perturbation stays strictly inside rounding cell.
        grid_bits = base_bits & np.uint32(0xFFFFFFF0)
        user_a = (grid_bits | np.uint32(0x1)).view("<f4")
        user_b = (grid_bits | np.uint32(0x2)).view("<f4")

        path_a = self.tmp / "user_a.safetensors"
        path_b = self.tmp / "user_b.safetensors"
        write_safetensors(path_a, {"layer.weight": ("F32", user_a)})
        write_safetensors(path_b, {"layer.weight": ("F32", user_b)})

        # Audit catches forced LSB bias in user_a (all bit-0 == 1)
        audit_a = sanitize.audit_checkpoint(path_a)
        self.assertEqual(len(audit_a.lsb_anomalies), 1)

        cfg = sanitize.SanitizeConfig.from_profile("lossless")
        cfg.lsb_bits_by_dtype = {"F64": 4, "F32": 4, "F16": 1, "BF16": 1}

        clean_a = self.tmp / "clean_a.safetensors"
        clean_b = self.tmp / "clean_b.safetensors"
        sanitize.sanitize_checkpoint(path_a, clean_a, cfg)
        sanitize.sanitize_checkpoint(path_b, clean_b, cfg)

        # Both users' sanitized checkpoints are byte-for-byte identical!
        self.assertEqual(clean_a.read_bytes(), clean_b.read_bytes())

        # Verify bottom 4 mantissa bits are strictly 0, post-sanitize audit is clean, and second pass is idempotent
        with Checkpoint(clean_a) as ck:
            out_bits = np.frombuffer(b"".join(ck.iter_bytes("layer.weight")), dtype="<u4")
            self.assertTrue(np.all((out_bits & np.uint32(0xF)) == 0))

        audit_clean = sanitize.audit_checkpoint(clean_a)
        self.assertEqual(audit_clean.risk_level, "clean")
        self.assertEqual(audit_clean.lsb_anomalies, [])

        clean_a2 = self.tmp / "clean_a2.safetensors"
        sanitize.sanitize_checkpoint(clean_a, clean_a2, cfg)
        self.assertEqual(clean_a.read_bytes(), clean_a2.read_bytes())

    def test_skip_1d_protects_layernorm_weights(self):
        rng = np.random.default_rng(5)
        norm = rng.uniform(0.5, 1.5, size=(16,)).astype(np.float32)
        proj = rng.standard_normal((16, 16)).astype(np.float32)
        src = self.tmp / "norm_test.safetensors"
        write_safetensors(src, {"model.norm.weight": ("F32", norm), "model.proj.weight": ("F32", proj)})

        dst = self.tmp / "norm_clean.safetensors"
        cfg = sanitize.SanitizeConfig.from_profile("aggressive")
        cfg.seed = 99
        sanitize.sanitize_checkpoint(src, dst, cfg)

        with Checkpoint(src) as c0, Checkpoint(dst) as c1:
            np.testing.assert_array_equal(c0.to_float32("model.norm.weight"), c1.to_float32("model.norm.weight"))
            self.assertFalse(np.array_equal(c0.to_float32("model.proj.weight"), c1.to_float32("model.proj.weight")))


class TestFunctionPreservingMLPTransforms(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_swiglu_permutation_and_scaling_preserves_forward_output(self):
        rng = np.random.default_rng(2026)
        d, ff = 12, 24
        w_gate = rng.standard_normal((ff, d)).astype(np.float32)
        w_up = rng.standard_normal((ff, d)).astype(np.float32)
        w_down = rng.standard_normal((d, ff)).astype(np.float32)
        b_gate = rng.standard_normal((ff,)).astype(np.float32)
        b_up = rng.standard_normal((ff,)).astype(np.float32)

        src = self.tmp / "mlp.safetensors"
        write_safetensors(src, {
            "model.layers.0.mlp.gate_proj.weight": ("F32", w_gate),
            "model.layers.0.mlp.gate_proj.bias": ("F32", b_gate),
            "model.layers.0.mlp.up_proj.weight": ("F32", w_up),
            "model.layers.0.mlp.up_proj.bias": ("F32", b_up),
            "model.layers.0.mlp.down_proj.weight": ("F32", w_down),
        })

        dst = self.tmp / "mlp_clean.safetensors"
        cfg = sanitize.SanitizeConfig.from_profile("lossless")
        cfg.permute_mlp = True
        cfg.mlp_scale = 0.25
        cfg.seed = 77
        rep = sanitize.sanitize_checkpoint(src, dst, cfg)
        self.assertEqual(rep.mlp_blocks_transformed, 1)

        with Checkpoint(dst) as ck:
            wg2 = ck.to_float32("model.layers.0.mlp.gate_proj.weight")
            bg2 = ck.to_float32("model.layers.0.mlp.gate_proj.bias")
            wu2 = ck.to_float32("model.layers.0.mlp.up_proj.weight")
            bu2 = ck.to_float32("model.layers.0.mlp.up_proj.bias")
            wd2 = ck.to_float32("model.layers.0.mlp.down_proj.weight")

        # Raw matrices are scrambled & rescaled
        self.assertFalse(np.allclose(w_gate, wg2))
        self.assertFalse(np.allclose(w_up, wu2))
        self.assertFalse(np.allclose(w_down, wd2))

        # Forward pass output is mathematically identical!
        x = rng.standard_normal((5, d)).astype(np.float32)
        y_orig = (silu(x @ w_gate.T + b_gate) * (x @ w_up.T + b_up)) @ w_down.T
        y_new = (silu(x @ wg2.T + bg2) * (x @ wu2.T + bu2)) @ wd2.T
        np.testing.assert_allclose(y_new, y_orig, rtol=1e-5, atol=1e-5)


class TestGGUFAuditAndSanitize(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_gguf_metadata_padding_stego_and_quantized_preservation(self):
        rng = np.random.default_rng(31)
        d, ff = 8, 16
        w_gate = rng.standard_normal((ff, d)).astype(np.float32)
        w_up = rng.standard_normal((ff, d)).astype(np.float32)
        w_down = rng.standard_normal((d, ff)).astype(np.float32)
        q_raw = bytes(rng.integers(0, 256, size=nbytes_gguf("Q4_0", (4, 32)), dtype=np.uint8))

        src = self.tmp / "model.gguf"
        write_gguf(
            src,
            tensors={
                "blk.0.ffn_up.weight": gguf_float("F32", w_up),
                "blk.0.ffn_gate.weight": gguf_float("F32", w_gate),
                "blk.0.ffn_down.weight": gguf_float("F32", w_down),
                "blk.0.attn_q.weight": ("Q4_0", (4, 32), q_raw),
            },
            metadata=[
                ("watermark.kyc_id", 8, "user-987654321"),
                ("general.architecture", 8, "llama"),
                ("general.author", 8, "tracked-distributor"),
                ("llama.block_count", 4, 1),
                ("tokenizer.ggml.tokens", 9, (8, ["<bos>", "hello", "world"])),
            ],
            alignment=64,
        )

        # Inject covert non-zero bytes into the alignment padding right before data_start
        raw_file = bytearray(src.read_bytes())
        with src.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            info = read_gguf_info(mm, src)
        # Find at least one zero padding byte before data_start or at end of file
        raw_file.extend(b"COVERT_ID_123456")
        src.write_bytes(bytes(raw_file))

        before = sanitize.audit_checkpoint(src)
        self.assertEqual(before.format, "gguf")
        self.assertEqual(before.risk_level, "high")
        self.assertEqual({m["key"] for m in before.metadata_findings}, {"watermark.kyc_id", "general.author"})
        self.assertTrue(any(c["issue"] == "nonzero-alignment-padding" for c in before.container_findings))

        dst = self.tmp / "clean.gguf"
        cfg = sanitize.SanitizeConfig.from_profile("balanced")
        cfg.seed = 55
        rep = sanitize.sanitize_checkpoint(src, dst, cfg)
        self.assertEqual(rep.format, "gguf")
        self.assertEqual(rep.mlp_blocks_transformed, 1)
        self.assertEqual(rep.tensors_quantized, 1)
        self.assertGreaterEqual(rep.gguf_padding_nonzero_cleared, 16)
        self.assertEqual(set(rep.metadata_keys_stripped), {"watermark.kyc_id", "general.author"})

        with GGUFCheckpoint(dst) as ck:
            self.assertEqual(ck.metadata["general.architecture"], "llama")
            self.assertEqual(ck.metadata["llama.block_count"], 1)
            self.assertEqual(ck.metadata["tokenizer.ggml.tokens"], ["<bos>", "hello", "world"])
            self.assertNotIn("watermark.kyc_id", ck.metadata)
            self.assertNotIn("general.author", ck.metadata)
            # Quantized tensor bytes preserved intact
            self.assertEqual(b"".join(ck.iter_bytes("blk.0.attn_q.weight")), q_raw)

        after = sanitize.audit_checkpoint(dst)
        self.assertEqual(after.risk_level, "clean")
        self.assertEqual(after.metadata_findings, [])
        self.assertEqual(after.container_findings, [])


class TestSanitizeAndAuditCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_cli_audit_and_sanitize_end_to_end(self):
        rng = np.random.default_rng(9)
        src = self.tmp / "in.safetensors"
        write_safetensors(src, tiny_llama(rng, layers=1, d=8, ff=16, vocab=16))

        # Audit clean-ish model (helpers.write_safetensors uses unsorted keys)
        audit_json = self.tmp / "audit.json"
        code, out, err = run_cli("audit", str(src), "--json", str(audit_json))
        self.assertEqual(code, 0, err)
        self.assertIn("audit:", out)
        self.assertTrue(audit_json.is_file())

        # Strict mode exits 2 when findings exist
        code_strict, _, _ = run_cli("audit", str(src), "--strict")
        self.assertEqual(code_strict, 2)

        # Sanitize end-to-end
        dst = self.tmp / "out.safetensors"
        rep_json = self.tmp / "sanitize_report.json"
        code, out, err = run_cli(
            "sanitize", str(src), "--out", str(dst),
            "--profile", "balanced", "--seed", "123", "--report", str(rep_json),
        )
        self.assertEqual(code, 0, err)
        self.assertIn("sanitized:", out)
        self.assertIn("verified:  clean", out)
        self.assertTrue(dst.is_file())
        self.assertTrue(rep_json.is_file())

        # Strict audit on sanitized output now passes with exit code 0
        code_after, _, _ = run_cli("audit", str(dst), "--strict")
        self.assertEqual(code_after, 0)

        # Refuses overwriting existing destination without --overwrite
        code_dup, _, _ = run_cli("sanitize", str(src), "--out", str(dst))
        self.assertNotEqual(code_dup, 0)

        # Refuses in-place overwrite
        code_inplace, _, _ = run_cli("sanitize", str(src), "--out", str(src), "--overwrite")
        self.assertNotEqual(code_inplace, 0)

        # Existing llmscan diff command works seamlessly between original and sanitized weights
        diff_out = self.tmp / "diff_out"
        code_diff, _, err_diff = run_cli("--base", str(src), "--suspect", str(dst), "--out", str(diff_out), "--inventory-only")
        self.assertEqual(code_diff, 0, err_diff)

    def test_regression_review_fixes(self):
        rng = np.random.default_rng(71)

        # 1. SEC_0001: ANSI escape sequences in metadata keys are escaped in format_text()
        ansi_src = self.tmp / "ansi.safetensors"
        raw = encode(rng.standard_normal((4, 4)).astype(np.float32), "F32")
        hdr = {
            "__metadata__": {"\x1b[31mkyc_id\x1b[0m": "val\r\nfake"},
            "w": {"dtype": "F32", "shape": [4, 4], "data_offsets": [0, len(raw)]},
        }
        hb = json.dumps(hdr).encode("utf-8")
        ansi_src.write_bytes(struct.pack("<Q", len(hb)) + hb + raw)
        txt = sanitize.audit_checkpoint(ansi_src).format_text()
        self.assertNotIn("\x1b", txt)
        self.assertIn("\\x1b[31mkyc_id\\x1b[0m", txt)

        # 2. BUG_0001: --report and --json refuse overwriting checkpoint files
        code_rep, _, _ = run_cli(
            "sanitize", str(ansi_src), "--out", str(self.tmp / "ok.safetensors"), "--report", str(ansi_src)
        )
        self.assertNotEqual(code_rep, 0)
        code_rep2, _, _ = run_cli(
            "sanitize", str(ansi_src), "--out", str(self.tmp / "ok2.safetensors"),
            "--report", str(self.tmp / "ok2.safetensors"), "--overwrite",
        )
        self.assertNotEqual(code_rep2, 0)
        code_js, _, _ = run_cli("audit", str(ansi_src), "--json", str(ansi_src), "--overwrite")
        self.assertNotEqual(code_js, 0)

        # 3. BUG_0002: Same-named shards in different subdirectories do not collide
        sub_src = self.tmp / "nested_shards"
        (sub_src / "a").mkdir(parents=True)
        (sub_src / "b").mkdir(parents=True)
        write_safetensors(sub_src / "a" / "shard.safetensors", {"t1": ("F32", rng.standard_normal((4, 4)).astype(np.float32))})
        write_safetensors(sub_src / "b" / "shard.safetensors", {"t2": ("F32", rng.standard_normal((4, 4)).astype(np.float32))})
        (sub_src / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": {"t1": "a/shard.safetensors", "t2": "b/shard.safetensors"}}),
            encoding="utf-8",
        )
        sub_dst = self.tmp / "nested_out"
        sanitize.sanitize_checkpoint(sub_src, sub_dst, sanitize.SanitizeConfig.from_profile("lossless"))
        with Checkpoint(sub_dst) as ck:
            self.assertEqual(set(ck.tensors.keys()), {"t1", "t2"})

        # 4. BUG_0003: Single-file safetensors with tied lm_head.weight alongside config.json
        tied_dir = self.tmp / "tied_single"
        tied_dir.mkdir()
        (tied_dir / "config.json").write_text(json.dumps({"tie_word_embeddings": True}), encoding="utf-8")
        tied_file = tied_dir / "model.safetensors"
        neg_zero_lm = np.array([[-0.0, 1.0], [2.0, -0.0]], dtype=np.float32)
        write_safetensors(tied_file, {
            "model.embed_tokens.weight": ("F32", np.ones((2, 2), dtype=np.float32)),
            "lm_head.weight": ("F32", neg_zero_lm),
        })
        tied_audit = sanitize.audit_checkpoint(tied_file)
        self.assertEqual(tied_audit.tensor_count, 2)
        self.assertEqual(tied_audit.negative_zero_count, 2)
        tied_out = self.tmp / "tied_out.safetensors"
        tied_rep = sanitize.sanitize_checkpoint(tied_file, tied_out, sanitize.SanitizeConfig.from_profile("lossless"))
        self.assertEqual(tied_rep.negative_zeros_cleared, 2)
        self.assertIn("lm_head.weight", read_header_info(tied_out).tensors)

        # 5. BUG_0004: Stripping non-default general.alignment in GGUF re-aligns output to default 32
        gguf_src = self.tmp / "align64.gguf"
        write_gguf(
            gguf_src,
            tensors={"w": gguf_float("F32", rng.standard_normal((4, 4)).astype(np.float32))},
            metadata=[("general.architecture", 8, "llama")],
            alignment=64,
        )
        gguf_dst = self.tmp / "align_stripped.gguf"
        cfg_strip = sanitize.SanitizeConfig.from_profile("lossless")
        cfg_strip.strip_meta = ("general.alignment",)
        sanitize.sanitize_checkpoint(gguf_src, gguf_dst, cfg_strip)
        with GGUFCheckpoint(gguf_dst) as ck:
            self.assertNotIn("general.alignment", ck.metadata)
            self.assertEqual(ck.tensors["w"].shape, (4, 4))


if __name__ == "__main__":
    unittest.main()
