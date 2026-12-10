"""Fingerprinting codes, weight designs, the owner's reader and collusion strategies."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import tiny_llama, write_safetensors
from llmscan import ops
from llmscan.watermark.collusion import attacks, codes

COMMON = {"key": "k", "length": 256, "users": 40, "delta": 0.1}


def run(name, **params):
    return ops.run(name, params)


class Codes(unittest.TestCase):
    def test_innocent_scores_have_zero_mean_and_unit_variance_per_position(self):
        rng = np.random.default_rng(0)
        p = codes.biases(2000, rng, "tardos", 0.01)
        self.assertTrue(((p >= 0.01) & (p <= 0.99)).all())
        x = codes.codewords(p, 400, rng)
        y = rng.integers(0, 2, 2000).astype(float)
        s = codes.scores(x, p, y)
        self.assertLess(abs(s.mean()) / np.sqrt(2000), 0.2)
        self.assertAlmostEqual(s.std() / np.sqrt(2000), 1.0, delta=0.15)

    def test_marking_assumption_is_respected(self):
        rng = np.random.default_rng(1)
        x = codes.codewords(np.full(500, 0.5), 3, rng)
        agree = (x.sum(0) == 0) | (x.sum(0) == 3)
        for s in codes.STRATEGIES:
            y = codes.collude(x, s, rng)
            np.testing.assert_array_equal(y[agree], x[0][agree])

    def test_minority_vote_defeats_fair_bits_but_not_tardos(self):
        fair = codes.simulate(2000, 4, 100, "minority", "uniform", trials=10)
        tardos = codes.simulate(2000, 4, 100, "minority", "tardos", trials=10)
        self.assertEqual(fair["caught_at_least_one"], 0.0)
        self.assertEqual(tardos["caught_at_least_one"], 1.0)
        self.assertEqual(tardos["any_innocent_accused"], 0.0)

    def test_combine(self):
        x = np.array([[1, 1, 3, 0], [1, 2, 3, 0], [1, 2, 0, 4]], np.float32)
        rng = np.random.default_rng(0)
        np.testing.assert_allclose(attacks.combine(x, "average", rng), [1, 5 / 3, 2, 4 / 3], rtol=1e-6)
        np.testing.assert_array_equal(attacks.combine(x, "median", rng), [1, 2, 3, 0])
        np.testing.assert_array_equal(attacks.combine(x, "minority", rng), [1, 1, 0, 4])
        np.testing.assert_array_equal(attacks.combine(x, "majority", rng), [1, 2, 3, 0])
        np.testing.assert_array_equal(attacks.combine(x, "minmax", rng), [1, 1.5, 1.5, 2])
        picked = attacks.combine(x, "interleave", rng)
        self.assertTrue(all(picked[i] in x[:, i] for i in range(4)))


class Weights(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.src = cls.tmp / "m.safetensors"
        write_safetensors(cls.src, tiny_llama(np.random.default_rng(0), layers=2, d=32, ff=64, vocab=128))
        cls.copies = []
        for u in (3, 11, 27):
            out = cls.tmp / f"u{u}.safetensors"
            run("watermark.collusion.embed", model=str(cls.src), out=str(out), user=u, **COMMON)
            cls.copies.append(str(out))

    def trace(self, path, **extra):
        return run("watermark.collusion.trace", original=str(self.src), suspect=str(path), **{**COMMON, **extra})

    def test_single_copy_is_traced_and_the_original_is_not(self):
        t = self.trace(self.copies[0])
        self.assertEqual(t["accused"], [3])
        self.assertEqual(t["evidence"]["verdict"], "watermark-evidence")
        clean = self.trace(self.src)
        self.assertEqual(clean["accused"], [])
        self.assertEqual(clean["evidence"]["verdict"], "no-evidence")

    def test_wrong_key_finds_nothing(self):
        self.assertEqual(self.trace(self.copies[0], key="other")["accused"], [])

    def test_localize_reports_structure_without_the_key(self):
        loc = run("watermark.collusion.localize", models=self.copies)
        st = loc["structure"]
        self.assertEqual(st["carrier"], "two-level (antipodal)")
        self.assertGreater(st["differing_fraction"], 0.3)
        self.assertEqual(loc["evidence"]["verdict"], "watermark-evidence")
        self.assertTrue(all(n.endswith(".weight") for n in loc["evidence"]["localization"]))
        same = run("watermark.collusion.localize", models=[self.copies[0], self.copies[0]])
        self.assertEqual(same["evidence"]["verdict"], "no-evidence")

    def test_attacks_write_new_files_and_colluders_stay_traceable_or_not(self):
        before = [Path(p).read_bytes() for p in self.copies]
        for strategy in attacks.STRATEGIES:
            with self.subTest(strategy=strategy):
                out = self.tmp / f"pirate-{strategy}.safetensors"
                r = run("watermark.collusion.attack", models=self.copies, out=str(out), strategy=strategy)
                self.assertTrue(r["changed"])
                t = self.trace(out)
                self.assertFalse(set(t["accused"]) - {3, 11, 27}, "an innocent user was accused")
        self.assertEqual([Path(p).read_bytes() for p in self.copies], before)
        avg = self.trace(self.tmp / "pirate-average.safetensors")
        self.assertTrue(set(avg["accused"]) & {3, 11, 27})

    def test_designs(self):
        for design in ("gaussian", "sparse"):
            out = self.tmp / f"d-{design}.safetensors"
            params = {**COMMON, "design": design, "density": 0.25}
            run("watermark.collusion.embed", model=str(self.src), out=str(out), user=5, **params)
            t = run("watermark.collusion.trace", original=str(self.src), suspect=str(out), **params)
            self.assertEqual(t["accused"], [5], design)

    def test_parameter_checks(self):
        with self.assertRaises(ops.OperationError):
            run("watermark.collusion.embed", model=str(self.src), out=str(self.tmp / "x"), user=40, **COMMON)
        with self.assertRaises(ops.OperationError):
            run("watermark.collusion.localize", models=[self.copies[0]])
        with self.assertRaises(ops.OperationError):
            run("watermark.collusion.simulate", colluders=5, users=3)


if __name__ == "__main__":
    unittest.main()
