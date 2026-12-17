import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import tiny_llama, write_safetensors, write_sharded
from llmscan import ops


class InspectCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.tensors = tiny_llama(np.random.default_rng(0))
        self.file = self.tmp / "m.safetensors"
        write_safetensors(self.file, self.tensors)

    def values(self, name: str) -> np.ndarray:
        return np.asarray(self.tensors[name][1], dtype=np.float64)

    def hf_dir(self) -> Path:
        d = self.tmp / "hf"
        names = list(self.tensors)
        write_sharded(d, [{n: self.tensors[n] for n in names[:len(names) // 2]},
                          {n: self.tensors[n] for n in names[len(names) // 2:]}])
        (d / "config.json").write_text(json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"],
                                                   "num_hidden_layers": 2, "hidden_size": 8, "vocab_size": 32}))
        return d


class Stats(InspectCase):
    def test_streamed_statistics_match_numpy(self):
        result = ops.run("inspect.stats", {"model": str(self.file), "sha256": True})
        self.assertEqual(len(result["rows"]), len(self.tensors))
        for row in result["rows"]:
            v = self.values(row["name"])
            self.assertEqual(row["shape"], list(v.shape))
            self.assertAlmostEqual(row["mean"], v.mean(), places=9)
            self.assertAlmostEqual(row["std"], v.std(), places=9)
            self.assertAlmostEqual(row["l2_norm"], np.linalg.norm(v), places=9)
            self.assertEqual((row["min"], row["max"]), (v.min(), v.max()))
            self.assertAlmostEqual(row["zero_fraction"], float((v == 0).mean()), places=12)
            self.assertEqual((row["nan"], row["inf"]), (0, 0))

    def test_statistics_over_many_blocks(self):
        from llmscan.ops import inspect as module

        big = np.random.default_rng(1).standard_normal((300, 70)).astype(np.float32)
        path = self.tmp / "big.safetensors"
        write_safetensors(path, {"w": ("F32", big)})
        old, module.BLOCK = module.BLOCK, 1000
        try:
            row = ops.run("inspect.stats", {"model": str(path), "sha256": True})["rows"][0]
            detail = ops.run("inspect.tensor", {"model": str(path), "name": "w", "bins": 10})
        finally:
            module.BLOCK = old
        v = big.astype(np.float64)
        self.assertAlmostEqual(row["mean"], v.mean(), places=9)
        self.assertAlmostEqual(row["std"], v.std(), places=9)
        self.assertEqual(row["sha256"], hashlib.sha256(big.tobytes()).hexdigest())
        self.assertEqual(detail["sha256"], row["sha256"])
        counts, edges = np.histogram(big, bins=10, range=(float(big.min()), float(big.max())))
        self.assertEqual(detail["histogram"]["counts"], counts.tolist())
        self.assertAlmostEqual(detail["approximate_quantiles"]["0.5"], float(np.median(v)), delta=4 * (v.max() - v.min()) / 4096)

    def test_nan_inf_and_zeros_are_counted(self):
        arr = np.array([[0.0, np.nan, np.inf], [-np.inf, 2.0, 0.0]], dtype=np.float32)
        path = self.tmp / "odd.safetensors"
        write_safetensors(path, {"w": ("F32", arr)})
        row = ops.run("inspect.stats", {"model": str(path)})["rows"][0]
        self.assertEqual((row["nan"], row["inf"], row["zero_fraction"]), (1, 2, 2 / 6))
        self.assertEqual((row["min"], row["max"]), (0.0, 2.0))  # over finite values
        json.dumps(row, allow_nan=False)

    def test_filter_sort_and_limit(self):
        result = ops.run("inspect.stats", {"model": str(self.file), "pattern": "*q_proj*", "sort": "l2_norm", "limit": 1})
        self.assertEqual(len(result["rows"]), 1)
        self.assertIn("q_proj", result["rows"][0]["name"])
        norms = {n: np.linalg.norm(self.values(n)) for n in self.tensors if "q_proj" in n}
        self.assertEqual(result["rows"][0]["name"], max(norms, key=norms.get))
        with self.assertRaises(ops.OperationError):
            ops.run("inspect.stats", {"model": str(self.file), "pattern": "nothing*"})

    def test_workers_and_sharded_directory_give_the_same_rows(self):
        single = ops.run("inspect.stats", {"model": str(self.file)})["rows"]
        threaded = ops.run("inspect.stats", {"model": str(self.hf_dir()), "workers": 4})["rows"]
        self.assertEqual(sorted(single, key=lambda r: r["name"]), sorted(threaded, key=lambda r: r["name"]))

    def test_cancellation_and_resume_from_the_work_directory(self):
        work = self.tmp / "work"
        work.mkdir()
        seen = []

        def progress(fraction, message):
            seen.append(fraction)
            if len(seen) == 3:
                job.cancel()

        job = ops.Job(progress=progress, workdir=work)
        with self.assertRaises(ops.Cancelled):
            ops.run("inspect.stats", {"model": str(self.file)}, job)
        done_before = len((work / "stats.jsonl").read_text().splitlines()) - 1  # the first line identifies the run
        self.assertGreaterEqual(done_before, 1)
        result = ops.run("inspect.stats", {"model": str(self.file)}, ops.Job(workdir=work))
        self.assertEqual(result["resumed"], done_before)
        self.assertEqual(result["rows"], ops.run("inspect.stats", {"model": str(self.file)})["rows"])


class Structure(InspectCase):
    def test_summary_and_formats(self):
        single = ops.run("inspect.summary", {"model": str(self.file)})
        directory = ops.run("inspect.summary", {"model": str(self.hf_dir())})
        self.assertEqual(single["format"], "safetensors")
        self.assertEqual(directory["format"], "hf-dir")
        total = sum(int(np.prod(a.shape)) for _, a in self.tensors.values())
        self.assertEqual((single["parameters"], directory["parameters"]), (total, total))

    def test_breakdown_adds_up(self):
        total = sum(int(np.prod(a.shape)) for _, a in self.tensors.values())
        for by in ("layer", "kind", "component", "dtype"):
            result = ops.run("inspect.breakdown", {"model": str(self.file), "by": by})
            self.assertEqual(sum(r["parameters"] for r in result[f"by_{by}"]), total, by)
            self.assertAlmostEqual(sum(r["share"] for r in result[f"by_{by}"]), 1.0, places=4)

    def test_architecture_reads_config_and_infers_from_tensors(self):
        declared = ops.run("inspect.architecture", {"model": str(self.hf_dir())})
        inferred = ops.run("inspect.architecture", {"model": str(self.file)})
        self.assertEqual(declared["declared"]["model_type"], "llama")
        self.assertEqual(declared["disagreements"], [])
        for result in (declared, inferred):
            self.assertEqual((result["derived"]["num_hidden_layers"], result["derived"]["hidden_size"],
                              result["derived"]["vocab_size"]), (2, 8, 32))
        (self.tmp / "hf" / "config.json").write_text(json.dumps({"num_hidden_layers": 5, "hidden_size": 8}))
        wrong = ops.run("inspect.architecture", {"model": str(self.tmp / "hf")})
        self.assertIn("num_hidden_layers", json.dumps(wrong["disagreements"]))
        json.dumps(declared, allow_nan=False)

    def test_metadata(self):
        result = ops.run("inspect.metadata", {"model": str(self.hf_dir())})
        self.assertIn("llama", json.dumps(result))
        self.assertEqual(ops.run("inspect.metadata", {"model": str(self.file)})["safetensors"],
                         {"m.safetensors": {"format": "pt"}})
        json.dumps(result, allow_nan=False)

    def test_tensor_errors(self):
        with self.assertRaisesRegex(ops.OperationError, "nope"):
            ops.run("inspect.tensor", {"model": str(self.file), "name": "nope"})
        with self.assertRaises(ops.OperationError):
            ops.run("inspect.summary", {"model": str(self.tmp / "missing")})

    def test_every_inspect_operation_declares_formats_and_documents_memory(self):
        for op in ops.groups()["inspect"]:
            self.assertTrue(op.formats, op.name)
            self.assertTrue(set(op.formats) <= set(ops.FORMATS), op.name)
            self.assertIn("memory", op.description.lower(), op.name)


if __name__ == "__main__":
    unittest.main()
