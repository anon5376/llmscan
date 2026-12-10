"""Neuron Lab parts that need only numpy: vector fitting, vector files, experiment comparison."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from llmscan import ops
from llmscan.lab import common, experiment, vectors
from llmscan.runtime import interventions as iv


def two_classes(n=40, d=24, seed=0):
    rng = np.random.default_rng(seed)
    axis = np.zeros(d)
    axis[3] = 1.0
    noise = rng.standard_normal((2 * n, d)) * 0.3
    noise[:, 0] *= 20  # a loud direction unrelated to the classes
    return noise[:n] + 2.0 * axis, noise[n:], axis


class Fit(unittest.TestCase):
    def test_every_method_points_from_negative_to_positive(self):
        pos, neg, axis = two_classes()
        for method in vectors.METHODS:
            v = vectors.fit(pos, neg, method, paired=True)
            self.assertEqual(v.shape, (24,))
            self.assertGreater(v @ (pos.mean(0) - neg.mean(0)), 0, method)
            self.assertTrue(np.isfinite(v).all())

    def test_mean_diff_is_the_difference_of_means(self):
        pos, neg, _ = two_classes()
        np.testing.assert_allclose(vectors.fit(pos, neg, "mean_diff"), pos.mean(0) - neg.mean(0), rtol=1e-5, atol=1e-6)

    def test_lda_and_probe_ignore_a_loud_unrelated_direction(self):
        pos, neg, axis = two_classes()
        cos = lambda v: abs(v @ axis) / np.linalg.norm(v)
        self.assertGreater(cos(vectors.fit(pos, neg, "lda")), 0.9)
        self.assertGreater(cos(vectors.fit(pos, neg, "probe")), 0.9)
        # unpaired PCA follows the loud direction instead: the documented failure of that method
        self.assertLess(cos(vectors.fit(pos, neg, "pca")), 0.5)

    def test_unknown_method(self):
        pos, neg, _ = two_classes()
        with self.assertRaises(ops.OperationError):
            vectors.fit(pos, neg, "magic")


class Files(unittest.TestCase):
    def test_round_trip_compose_interpolate(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a.npz", Path(d) / "b.npz"
            va = np.zeros((2, 4), np.float32)
            va[:, 0] = 2
            vb = np.zeros((2, 4), np.float32)
            vb[:, 1] = 4
            meta = {"suggested_layer": 1, "d_model": 4, "layers": 2}
            vectors.save(a, va, meta)
            vectors.save(b, vb, meta)
            got, m = vectors.load(a)
            np.testing.assert_array_equal(got, va)
            self.assertEqual(m["suggested_layer"], 1)
            with self.assertRaises(ops.OperationError):
                vectors.save(a, va, meta)  # never overwrites
            self.assertEqual(vectors.at_layer(a, None)[1], 1)
            with self.assertRaises(ops.OperationError):
                vectors.at_layer(a, 9)

            ops.run("steer.compose", {"vectors": [str(a), str(b)], "weights": [1, 0.5], "out": str(Path(d) / "c.npz")})
            np.testing.assert_allclose(vectors.load(Path(d) / "c.npz")[0][0], [2, 2, 0, 0])
            r = ops.run("steer.interpolate", {"a": str(a), "b": str(b), "t": 0.5, "mode": "slerp", "out": str(Path(d) / "s.npz")})
            s = vectors.load(Path(d) / "s.npz")[0][0]
            self.assertAlmostEqual(float(np.linalg.norm(s)), 3.0, places=5)  # length blends 2 -> 4
            self.assertAlmostEqual(float(s[0]), float(s[1]), places=5)       # direction is half-way
            self.assertEqual(r["cosine_a_b_per_layer"], [0.0, 0.0])
            ops.run("steer.interpolate", {"a": str(a), "b": str(b), "t": 0.25, "out": str(Path(d) / "l.npz")})
            np.testing.assert_allclose(vectors.load(Path(d) / "l.npz")[0][0], [1.5, 1, 0, 0])
            dry = ops.run("steer.compose", {"vectors": [str(a)], "dry_run": True})
            self.assertTrue(dry["dry_run"])
            self.assertNotIn("output", dry)

    def test_rejects_files_that_are_not_vectors(self):
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d) / "x.npz"
            np.savez(bad, other=np.zeros(3))
            with self.assertRaises(ops.OperationError):
                vectors.load(bad)
            with self.assertRaises(ops.OperationError):
                vectors.load(Path(d) / "missing.npz")


class Helpers(unittest.TestCase):
    def test_auroc(self):
        self.assertEqual(common.auroc(np.array([3.0, 4.0]), np.array([1.0, 2.0])), 1.0)
        self.assertEqual(common.auroc(np.array([1.0, 2.0]), np.array([3.0, 4.0])), 0.0)
        self.assertEqual(common.auroc(np.array([1.0, 1.0]), np.array([1.0, 1.0])), 0.5)

    def test_prompt_list(self):
        self.assertEqual(common.prompt_list("hi"), [{"prompt": "hi"}])
        self.assertEqual(common.prompt_list([{"prompt": "a", "target": " b"}])[0]["target"], " b")
        for bad in ([], [""], [{"prompt": "a", "extra": 1}], 3, [{"target": "x"}]):
            with self.assertRaises(ops.OperationError):
                common.prompt_list(bad)

    def test_experiment_differences(self):
        a = {"x": [1.0, 2.0], "s": "t", "n": None}
        self.assertEqual(experiment._differences(a, {"x": [1.0, 2.0000001], "s": "t", "n": None}, 1e-3)[1], [])
        self.assertEqual(experiment._differences(a, {"x": [1.0, 2.5], "s": "t", "n": None}, 1e-3)[1], ["x[1]"])
        self.assertEqual(experiment._differences(a, {"x": [1.0, 2.0], "s": "u", "n": None}, 1e-3)[1], ["s"])
        self.assertEqual(experiment._differences(a, {"x": [1.0], "s": "t", "n": None}, 1e-3)[1], ["x"])

    def test_experiment_refuses_writers_and_edited_files(self):
        with self.assertRaises(ops.OperationError):
            ops.run("lab.experiment", {"op": "steer.compose", "params": {}, "out": "/tmp/never.json"})
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "e.json"
            f.write_text('{"llmscan_experiment": 1, "op": "lab.devices", "params": {}, "result": {"a": 1}, "result_sha256": "0"}')
            with self.assertRaises(ops.OperationError):
                ops.run("lab.replay", {"experiment": str(f)})

    def test_intervention_validation(self):
        arch = type("A", (), {"n_layers": 2, "d_model": 4, "d_mlp": 8, "n_heads": 2})()
        iv.validate(arch, [{"type": "neuron", "layer": 1, "neurons": [7]}, {"type": "ablate", "vector": [1, 0, 0, 0]}])
        for bad in ([{"type": "neuron", "layer": 2, "neurons": [0]}], [{"type": "neuron", "layer": 0, "neurons": [8]}],
                    [{"type": "head", "layer": 0, "heads": [2]}], [{"type": "steer", "layer": 0, "vector": [1, 2]}],
                    [{"type": "ablate", "vector": [0, 0, 0, 0]}], [{"type": "warp"}], ["x"],
                    [{"type": "neuron", "layer": 0, "neurons": [1], "mode": "explode"}]):
            with self.assertRaises(ValueError, msg=str(bad)):
                iv.validate(arch, bad)

    def test_research_operations_are_marked_experimental(self):
        for name in ("lab.causal", "lab.find_neurons", "lab.patch", "lab.features", "steer.extract", "steer.apply",
                     "steer.bake", "lab.bake"):
            self.assertTrue(ops.get(name).experimental, name)


if __name__ == "__main__":
    unittest.main()
