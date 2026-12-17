"""GGML block quantization: decoders against hand-built blocks, encoders round-trip, and both
against the `gguf` package when it is installed."""

import struct
import unittest

import numpy as np

from llmscan.io import ggml_quants as q

try:
    import gguf
    from gguf import quants as ref
except ImportError:  # the reference package is optional
    gguf = None


def finite_blocks(dtype: str, n: int, seed: int = 0) -> np.ndarray:
    """Random blocks that the type's own encoder produced, so every field is valid."""
    rng = np.random.default_rng(seed)
    return q.encode(dtype, rng.standard_normal((n, q.BLOCK_TYPES[dtype][1])).astype(np.float32))


class Decode(unittest.TestCase):
    def test_q8_0_block_by_hand(self):
        ints = np.arange(-16, 16, dtype=np.int8)
        block = np.frombuffer(np.float16(0.5).tobytes() + ints.tobytes(), dtype=np.uint8)
        np.testing.assert_array_equal(q.decode("Q8_0", block)[0], ints * np.float32(0.5))

    def test_q4_0_block_by_hand(self):
        codes = np.arange(32) % 16
        packed = (codes[:16] | (codes[16:] << 4)).astype(np.uint8)
        block = np.frombuffer(np.float16(0.25).tobytes() + packed.tobytes(), dtype=np.uint8)
        np.testing.assert_array_equal(q.decode("Q4_0", block)[0], (codes - 8) * np.float32(0.25))

    def test_q4_1_block_by_hand(self):
        codes = np.arange(32) % 16
        packed = (codes[:16] | (codes[16:] << 4)).astype(np.uint8)
        raw = np.float16(0.5).tobytes() + np.float16(-2.0).tobytes() + packed.tobytes()
        np.testing.assert_array_equal(q.decode("Q4_1", np.frombuffer(raw, dtype=np.uint8))[0], codes * 0.5 - 2.0)

    def test_q6_k_block_by_hand(self):
        # every 6-bit code 40 (low nibble 8, high bits 2), sub-block scales 1..16, d = 0.5
        ql = bytes([0x88]) * 128
        qh = bytes([0b10101010]) * 64
        scales = bytes(range(1, 17))
        raw = ql + qh + scales + np.float16(0.5).tobytes()
        self.assertEqual(len(raw), 210)
        got = q.decode("Q6_K", np.frombuffer(raw, dtype=np.uint8))[0]
        want = np.repeat(np.arange(1, 17), 16) * 0.5 * (40 - 32)
        np.testing.assert_array_equal(got, want.astype(np.float32))

    def test_shapes_and_block_sizes(self):
        for dtype in q.DECODERS:
            with self.subTest(dtype=dtype):
                _, values, size = q.BLOCK_TYPES[dtype]
                out = q.decode(dtype, np.zeros((3, size), dtype=np.uint8))
                self.assertEqual((out.shape, out.dtype), ((3, values), np.float32))

    def test_unknown_type_is_rejected(self):
        with self.assertRaises(KeyError):
            q.decode("IQ1_S", np.zeros(50, dtype=np.uint8))


class Encode(unittest.TestCase):
    # relative RMS error each encoder must stay under on Gaussian data (measured, with margin)
    LIMITS = {"Q8_0": 0.006, "Q5_0": 0.05, "Q5_1": 0.045, "Q4_0": 0.095, "Q4_1": 0.085,
              "Q6_K": 0.02, "Q5_K": 0.041, "Q4_K": 0.08, "Q3_K": 0.17, "Q2_K": 0.31}

    def test_round_trip_error(self):
        rng = np.random.default_rng(1)
        for dtype, limit in self.LIMITS.items():
            for search in (True, False):
                with self.subTest(dtype=dtype, search=search):
                    x = rng.standard_normal((64, q.BLOCK_TYPES[dtype][1])).astype(np.float32)
                    blocks = q.encode(dtype, x, search)
                    self.assertEqual(blocks.shape, (64, q.BLOCK_TYPES[dtype][2]))
                    err = np.sqrt(((q.decode(dtype, blocks) - x) ** 2).mean()) / x.std()
                    self.assertLess(err, limit if search else limit * 1.1)

    def test_requantizing_decoded_values_is_stable(self):
        # what a block decodes to is representable, so encoding it again must not drift
        for dtype in ("Q8_0", "Q4_0", "Q5_0"):
            with self.subTest(dtype=dtype):
                first = q.decode(dtype, finite_blocks(dtype, 16))
                np.testing.assert_array_equal(q.decode(dtype, q.encode(dtype, first)), first)

    def test_zero_and_constant_blocks(self):
        for dtype in q.ENCODERS:
            with self.subTest(dtype=dtype):
                n = q.BLOCK_TYPES[dtype][1]
                zeros = q.decode(dtype, q.encode(dtype, np.zeros((2, n), np.float32)))
                np.testing.assert_array_equal(zeros, 0)
                const = q.decode(dtype, q.encode(dtype, np.full((2, n), 0.75, np.float32)))
                np.testing.assert_allclose(const, 0.75, rtol=0.08)

    def test_deterministic(self):
        x = np.random.default_rng(2).standard_normal((8, 256)).astype(np.float32)
        for dtype in q.ENCODERS:
            self.assertEqual(q.encode(dtype, x).tobytes(), q.encode(dtype, x.copy()).tobytes())


@unittest.skipIf(gguf is None, "the gguf reference package is not installed")
class AgainstGGUFPackage(unittest.TestCase):
    def test_decoders_match_on_valid_blocks(self):
        for dtype in q.ENCODERS:
            with self.subTest(dtype=dtype):
                blocks = finite_blocks(dtype, 32)
                want = ref.dequantize(blocks, getattr(gguf.GGMLQuantizationType, dtype))
                np.testing.assert_array_equal(q.decode(dtype, blocks), want)

    def test_decoders_match_on_arbitrary_bits(self):
        rng = np.random.default_rng(3)
        for dtype in q.DECODERS:
            if not hasattr(gguf.GGMLQuantizationType, dtype) or dtype == "Q8_K":
                continue
            with self.subTest(dtype=dtype):
                size = q.BLOCK_TYPES[dtype][2]
                blocks = rng.integers(0, 256, (64, size), dtype=np.uint8)
                with np.errstate(all="ignore"):
                    want = ref.dequantize(blocks, getattr(gguf.GGMLQuantizationType, dtype))
                np.testing.assert_array_equal(q.decode(dtype, blocks), want)

    def test_exact_encoders_are_byte_identical(self):
        x = np.random.default_rng(4).standard_normal((40, 32)).astype(np.float32) * 3
        x[0] = 0
        for dtype in q.EXACT_ENCODERS:
            with self.subTest(dtype=dtype):
                want = ref.quantize(x, getattr(gguf.GGMLQuantizationType, dtype))
                self.assertEqual(q.encode(dtype, x).tobytes(), want.tobytes())


if __name__ == "__main__":
    unittest.main()
