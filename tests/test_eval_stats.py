import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from llmscan import ops
from llmscan.eval import config, data, sandbox, stats
from llmscan.eval import regression as compare


class Stats(unittest.TestCase):
    def test_wilson_matches_known_value(self):
        lo, hi = stats.wilson(8, 10)
        self.assertAlmostEqual(lo, 0.4902, places=3)
        self.assertAlmostEqual(hi, 0.9433, places=3)
        self.assertEqual(stats.wilson(0, 10)[0], 0.0)

    def test_bootstrap_interval_contains_the_estimate_and_is_seeded(self):
        rng = np.random.default_rng(1)
        num, den = rng.normal(5, 1, 200), np.ones(200)
        a, b = stats.bootstrap_ci(num, den, 1000, 3), stats.bootstrap_ci(num, den, 1000, 3)
        self.assertEqual(a, b)
        self.assertLess(a[0], num.mean())
        self.assertGreater(a[1], num.mean())
        self.assertAlmostEqual(a[1] - a[0], 2 * 1.96 / math.sqrt(200), delta=0.08)

    def test_exact_permutation_is_the_sign_test(self):
        # 8 items, candidate worse on all: two-sided exact p = 2 / 2**8
        a, b, one = np.ones(8), np.zeros(8), np.ones(8)
        t = stats.paired_test(a, one, b, one)
        self.assertEqual(t["method"], "exact permutation")
        self.assertAlmostEqual(t["p"], 2 / 256)
        self.assertEqual(t["diff"], -1.0)

    def test_identical_inputs(self):
        x = np.arange(5.0)
        t = stats.paired_test(x, np.ones(5), x, np.ones(5))
        self.assertEqual((t["p"], t["diff"], t["method"]), (1.0, 0.0, "identical"))

    def test_false_positive_rate_under_the_null(self):
        rng = np.random.default_rng(0)
        hits = 0
        for i in range(300):
            a, b = rng.normal(0, 1, 40), rng.normal(0, 1, 40)
            hits += stats.paired_test(a, np.ones(40), b, np.ones(40), 500, i)["p"] < 0.05
        self.assertLess(hits / 300, 0.09)  # nominal 0.05; binomial sd 0.013

    def test_power_on_a_real_shift(self):
        rng = np.random.default_rng(0)
        a = rng.normal(0, 1, 60)
        t = stats.paired_test(a, np.ones(60), a - 0.5 + rng.normal(0, 0.3, 60), np.ones(60), 2000)
        self.assertLess(t["p"], 0.001)
        self.assertLess(t["ci"][1], 0)

    def test_holm_and_bh_match_hand_computation(self):
        p = [0.01, 0.04, 0.03, 0.005]
        self.assertTrue(np.allclose(stats.holm(p), [0.03, 0.06, 0.06, 0.02]))
        self.assertTrue(np.allclose(stats.benjamini_hochberg(p), [0.02, 0.04, 0.04, 0.02]))


def result(values: dict, tokenizer="t", scalars: dict | None = None) -> dict:
    metrics, items = {}, {}
    for name, (num, higher, kind) in values.items():
        num = np.asarray(num, float)
        metrics[name] = {"value": float(num.mean()), "kind": kind, "higher_is_better": higher, "primary": True,
                         "capability": "c", "unit": "", "tolerance": {"abs": 0.01}}
        items[name] = {"ids": [str(i) for i in range(len(num))], "num": num.tolist(), "den": [1.0] * len(num)}
    metrics.update(scalars or {})
    return {"schema": "llmscan.eval.result/1", "model": {"path": "/m/x", "tokenizer": tokenizer}, "config": {"tier": "quick"},
            "config_sha256": "c", "metrics": metrics, "items": items}


class Compare(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.acc = (rng.random(200) < 0.8).astype(float)
        self.nll = rng.normal(3, 0.5, 200)

    def test_flags_damage_and_not_the_copy(self):
        rng = np.random.default_rng(1)
        base = result({"a.accuracy": (self.acc, True, "binary"), "a.nll": (self.nll, False, "mean")})
        copy = result({"a.accuracy": (self.acc, True, "binary"), "a.nll": (self.nll, False, "mean")})
        bad = result({"a.accuracy": (self.acc * (rng.random(200) < 0.5), True, "binary"), "a.nll": (self.nll + 1, False, "mean")})
        good = result({"a.accuracy": (self.acc, True, "binary"), "a.nll": (self.nll - 1, False, "mean")})
        c = compare.compare([base, copy, bad, good], ["base", "copy", "bad", "good"], resamples=2000)
        verdicts = {m["label"]: m.get("verdict") for m in c["models"]}
        self.assertEqual(verdicts, {"base": None, "copy": "no significant change", "bad": "regression", "good": "improvement"})
        bad_entry = c["models"][2]
        self.assertEqual(sorted(bad_entry["regressions"]), ["a.accuracy", "a.nll"])
        self.assertIn("REGRESSION", compare.render(c))

    def test_noise_does_not_trigger_across_many_metrics(self):
        rng = np.random.default_rng(2)
        names = [f"m{i}.score" for i in range(30)]
        base = result({n: (rng.normal(0, 1, 50), True, "mean") for n in names})
        other = result({n: (rng.normal(0, 1, 50), True, "mean") for n in names})
        c = compare.compare([base, other], ["a", "b"], resamples=1000)
        self.assertEqual(c["models"][1]["verdict"], "no significant change")
        uncorrected = compare.compare([base, other], ["a", "b"], resamples=1000, correction="none")
        raw = [r["comparisons"]["b"]["p"] for r in uncorrected["metrics"]]
        self.assertTrue(all(r["comparisons"]["b"]["p_adjusted"] >= p for r, p in zip(c["metrics"], raw)))

    def test_significant_but_tiny_change_is_negligible(self):
        base = result({"a.nll": (self.nll, False, "mean")})
        tiny = result({"a.nll": (self.nll + 1e-4, False, "mean")})
        c = compare.compare([base, tiny], ["a", "b"], resamples=1000)
        self.assertEqual(c["metrics"][0]["comparisons"]["b"]["status"], "negligible")
        self.assertEqual(c["models"][1]["verdict"], "no significant change")
        strict = compare.compare([base, tiny], ["a", "b"], resamples=1000, tolerance={"a.nll": 0.0})
        self.assertEqual(strict["models"][1]["verdict"], "regression")

    def test_underpowered_tests_are_left_out_of_the_family(self):
        base = result({"small.accuracy": ([1, 1, 1], True, "binary"), "a.nll": (self.nll, False, "mean")})
        cand = result({"small.accuracy": ([0, 0, 0], True, "binary"), "a.nll": (self.nll + 1, False, "mean")})
        c = compare.compare([base, cand], ["a", "b"], resamples=1000)
        by = {r["name"]: r["comparisons"]["b"] for r in c["metrics"]}
        self.assertEqual(by["small.accuracy"]["status"], "no significant change")
        self.assertNotIn("p_adjusted", by["small.accuracy"])
        self.assertEqual(by["a.nll"]["family_size"], 1)

    def test_nonfinite_candidate_is_a_regression(self):
        base = result({"a.nll": (self.nll, False, "mean")})
        broken = result({"a.nll": (self.nll, False, "mean")})
        broken["metrics"]["a.nll"]["value"] = None
        zero = {"kind": "scalar", "value": 0, "rule": "zero", "higher_is_better": False, "primary": True}
        base["metrics"]["stability.nonfinite_logit_sequences"] = zero
        broken["metrics"]["stability.nonfinite_logit_sequences"] = {**zero, "value": 7}
        c = compare.compare([base, broken], ["a", "b"])
        self.assertEqual(c["models"][1]["verdict"], "regression")
        self.assertIn("stability.nonfinite_logit_sequences", c["models"][1]["system_regressions"])

    def test_scalar_rules(self):
        fast = {"kind": "scalar", "value": 100.0, "rule": "relative", "tolerance": 0.25, "higher_is_better": True, "samples": [98, 100, 103]}
        slow = {**fast, "value": 50.0, "samples": [49, 50, 52]}
        noisy = {**fast, "value": 70.0, "samples": [60, 70, 99]}
        self.assertEqual(compare._scalar(fast, slow)["status"], "regression")
        self.assertEqual(compare._scalar(fast, noisy)["status"], "within tolerance")
        self.assertEqual(compare._scalar(slow, fast)["status"], "improvement")

    def test_per_token_perplexity_is_not_compared_across_tokenizers(self):
        a = result({"lm.perplexity": (self.nll, False, "exp")}, tokenizer="x")
        b = result({"lm.perplexity": (self.nll + 1, False, "exp")}, tokenizer="y")
        for r in (a, b):
            r["metrics"]["lm.perplexity"]["unit"] = "per token; comparable only between models with the same tokenizer"
        c = compare.compare([a, b], ["a", "b"])
        self.assertEqual(c["metrics"][0]["comparisons"]["b"]["status"], "not comparable")

    def test_rejects_bad_input(self):
        with self.assertRaises(ops.OperationError):
            compare.compare([result({})])
        with self.assertRaises(ops.OperationError):
            compare.load_result(__file__)


class Config(unittest.TestCase):
    def test_tiers_and_round_trip(self):
        quick = config.resolve({"tier": "quick"})
        self.assertTrue(quick["offline"])
        self.assertTrue(all(s.source.startswith("bundled:") for s, _ in config.suites(quick)))
        self.assertEqual(config.resolve(quick), quick)
        std = config.resolve({"tier": "standard"})
        self.assertFalse(std["offline"])
        self.assertTrue(any(s.source.startswith("remote:") for s, _ in config.suites(std)))
        self.assertNotEqual(config.digest(quick), config.digest(config.resolve({"tier": "quick", "seed": 1})))

    def test_task_selection_and_errors(self):
        cfg = config.resolve({"tasks": "lm,facts", "limit": 3})
        self.assertEqual([(s.name, n) for s, n in config.suites(cfg)], [("lm", 3), ("facts", 3)])
        for bad in ({"tier": "huge"}, {"nope": 1}, {"tasks": "nothing"}):
            with self.assertRaises(ops.OperationError):
                config.resolve(bad)


class Data(unittest.TestCase):
    def test_every_bundled_file_loads_with_unique_ids(self):
        for s in config.SUITES:
            if s.source.startswith("bundled:"):
                rows = data.bundled(s.source.split(":")[1])
                self.assertGreater(len(rows), 5)
                self.assertEqual(len({r["id"] for r in rows}), len(rows))

    def test_bundled_licenses_are_recorded(self):
        text = (data.DATA_DIR / "LICENSES.md").read_text(encoding="utf-8")
        for f in data.DATA_DIR.glob("*.jsonl"):
            self.assertIn(f.name, text)
        for key, spec in data.REMOTE.items():
            self.assertTrue(spec["license"])
            self.assertIn(spec["dataset"], text)

    def test_multiple_choice_distractors_differ_from_the_answer(self):
        for name in ("facts", "reasoning", "multilingual_mc"):
            for r in data.bundled(name):
                options = [r["answer"], *r["distractors"]]
                self.assertGreaterEqual(len(options), 2, r["id"])
                self.assertEqual(len(set(options)), len(options), r["id"])

    def test_coding_prompts_and_tests_parse(self):
        for r in data.bundled("coding"):
            compile(r["prompt"] + "    pass\n" + r["test"], r["id"], "exec")

    def test_subsample_is_seeded_and_offline_remote_fails_clearly(self):
        rows = data.bundled("facts")
        self.assertEqual(data.subsample(rows, 7, 0), data.subsample(rows, 7, 0))
        self.assertNotEqual(data.subsample(rows, 7, 0), data.subsample(rows, 7, 1))
        with tempfile.TemporaryDirectory() as d, self.assertRaises(ops.OperationError):
            data.load("remote:gsm8k", 5, 0, Path(d), offline=True)


@unittest.skipIf(sandbox.isolation() == "none", "no network-isolating sandbox on this machine")
class Sandbox(unittest.TestCase):
    def test_pass_fail_timeout(self):
        self.assertTrue(sandbox.run("assert sum([1, 2]) == 3").ok)
        self.assertEqual(sandbox.run("assert 1 == 2").status, "failed")
        self.assertEqual(sandbox.run("while True: pass", timeout=1).status, "timeout")

    def test_no_network_no_subprocess_no_outside_writes(self):
        target = Path(tempfile.gettempdir()) / "llmscan-sandbox-escape"
        for code in ("import socket; socket.create_connection(('1.1.1.1', 53), 2)",
                     "import urllib.request; urllib.request.urlopen('http://example.com', timeout=2)",
                     "import os; assert os.system('true') == 0",
                     "import subprocess; subprocess.run(['true'], check=True)",
                     f"open({str(target)!r}, 'w').write('x')"):
            self.assertFalse(sandbox.run(code, timeout=5).ok, code)
        self.assertFalse(target.exists())

    @unittest.skipUnless(sandbox.memory_cap_enforced(), "the memory cap is only enforced on Linux")
    def test_memory_limit(self):
        self.assertFalse(sandbox.run("x = bytearray(2 * 1024**3)", memory_mib=256).ok)


if __name__ == "__main__":
    unittest.main()
