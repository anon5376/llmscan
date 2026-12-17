"""End-to-end checks of eval.run and eval.compare on a tiny randomly initialized model.

These test the plumbing (schema, determinism, resume, refusals, registry and CLI), not model
quality: a random model is not evidence that evaluation of real models works. Skipped without
the `runtime` extra.
"""

import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from llmscan import cli, ops

try:
    import tokenizers
    import torch
    import transformers
except ImportError:
    torch = None


def build_model(path: Path) -> None:
    from tokenizers import models, pre_tokenizers

    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab = {"<|endoftext|>": 0, **{ch: i + 1 for i, ch in enumerate(sorted(alphabet))}}
    tok = tokenizers.Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = tokenizers.decoders.ByteLevel()
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|endoftext|>", bos_token="<|endoftext|>")
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(vocab_size=len(vocab), n_positions=2048, n_embd=32, n_layer=2, n_head=2,
                                  bos_token_id=0, eos_token_id=0)
    model = transformers.GPT2LMHeadModel(cfg)
    model.save_pretrained(path)
    fast.save_pretrained(path)


SMALL = {"limit": 3, "window": 256, "max_document_tokens": 200, "generation_tokens": 8, "code_tokens": 8, "instruct_tokens": 8,
         "reasoning_tokens": 8, "distribution_tokens": 16, "bootstrap": 200, "probe": False}


@unittest.skipIf(torch is None, "needs the runtime extra")
class Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp())
        cls.model = cls.dir / "tiny"
        build_model(cls.model)
        cls.result = ops.run("eval.run", {"model": str(cls.model), "out": str(cls.dir / "base.json"), "settings": SMALL})

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def test_result_is_json_with_intervals_and_every_capability(self):
        full = json.loads((self.dir / "base.json").read_text())
        self.assertEqual(full["schema"], "llmscan.eval.result/1")
        json.dumps(self.result, allow_nan=False)
        caps = " ".join(m["capability"] for m in full["metrics"].values())
        for want in ("language modeling", "perplexity", "reasoning", "mathematics", "coding", "instruction following",
                     "factual accuracy", "multilingual", "output coherence", "repetition", "behavioral consistency",
                     "numerical stability"):
            self.assertIn(want, caps)
        m = full["metrics"]["lm.perplexity"]
        self.assertTrue(m["ci95"][0] <= m["value"] <= m["ci95"][1])
        self.assertEqual(len(full["items"]["lm.perplexity"]["ids"]), 3)
        self.assertNotIn("items", self.result)
        self.assertTrue(all(d["license"] and d["sha256"] for d in full["data"]))
        self.assertEqual(full["metrics"]["stability.nonfinite_logit_sequences"]["value"], 0)

    def test_perplexity_matches_a_direct_computation(self):
        from llmscan import runtime
        from llmscan.eval import data

        full = json.loads((self.dir / "base.json").read_text())
        rows = {r["id"]: r for r in data.bundled("lm_en")}
        m = runtime.load(self.model)
        nll = n = 0
        for rid in full["items"]["lm.perplexity"]["ids"]:
            ids = m.tokenizer(rows[rid]["text"]).input_ids[:200]
            t = torch.tensor([ids])
            with torch.no_grad():
                logits = m.model(t).logits[0, :-1].double()
            nll += float(torch.nn.functional.cross_entropy(logits, t[0, 1:], reduction="sum"))
            n += len(ids) - 1
        self.assertAlmostEqual(full["metrics"]["lm.perplexity"]["value"], float(np.exp(nll / n)), delta=1e-3 * np.exp(nll / n))

    def test_same_config_gives_identical_metrics(self):
        again = ops.run("eval.run", {"model": str(self.model), "config": str(self.dir / "base.json")})
        self.assertEqual(again["config_sha256"], self.result["config_sha256"])
        for name, m in self.result["metrics"].items():
            self.assertEqual(again["metrics"][name]["value"], m["value"], name)

    def test_resume_skips_finished_suites(self):
        work = self.dir / "work"
        work.mkdir(exist_ok=True)
        params = {"model": str(self.model), "settings": {**SMALL, "tasks": "lm,facts"}}
        first = ops.run("eval.run", params, ops.Job(workdir=work))
        second = ops.run("eval.run", params, ops.Job(workdir=work))
        self.assertEqual(first["timing"]["resumed_stages"], [])
        self.assertEqual(second["timing"]["resumed_stages"], ["lm", "facts"])
        self.assertEqual(first["metrics"]["lm.perplexity"], second["metrics"]["lm.perplexity"])

    def test_cancel_stops_the_run(self):
        job = ops.Job(progress=lambda f, m: job.cancel() if f > 0.1 else None)
        with self.assertRaises(ops.Cancelled):
            ops.run("eval.run", {"model": str(self.model), "settings": SMALL}, job)

    def test_refusals(self):
        for params in ({"model": str(self.dir / "missing")},
                       {"model": str(self.model / "config.json")},
                       {"model": str(self.model), "out": str(self.model / "config.json")},
                       {"model": str(self.model), "out": str(self.model / "result.json")},
                       {"model": str(self.model), "tier": "standard", "offline": True, "cache_dir": str(self.dir / "empty-cache")}):
            with self.assertRaises(ops.OperationError, msg=params):
                ops.run("eval.run", params)
        self.assertEqual(sorted(os.listdir(self.model)), sorted(os.listdir(self.model)))
        self.assertFalse((self.model / "result.json").exists())

    def test_dry_run_loads_nothing(self):
        r = ops.run("eval.run", {"model": str(self.dir / "missing"), "dry_run": True, "tier": "standard"})
        self.assertTrue(r["dry_run"])
        self.assertIn("remote:gsm8k", r["downloads"])

    def test_compare_flags_a_damaged_copy_and_not_an_identical_one(self):
        from llmscan.patch import apply_edit

        apply_edit(self.model, self.dir / "copy", lambda n, t, c: None, {"op": "copy"})
        rng = np.random.default_rng(0)
        apply_edit(self.model, self.dir / "noisy",
                   lambda n, t, c: c.to_float32(n) + rng.normal(0, 0.5, t.shape).astype(np.float32) if n.endswith("wte.weight") else None,
                   {"op": "noise"})
        before = {f.name: f.stat().st_mtime_ns for f in self.model.iterdir()}
        out = self.dir / "cmp"
        c = ops.run("eval.compare", {"models": f"{self.dir / 'base.json'},same={self.dir / 'copy'},noisy={self.dir / 'noisy'}",
                                     "out": str(out), "settings": {**SMALL, "limit": 12}, "resamples": 500})
        json.dumps(c, allow_nan=False)
        verdict = {m["label"]: m.get("verdict") for m in c["models"]}
        self.assertEqual(verdict["same"], "no significant change")
        self.assertEqual(c["models"][2]["patch"]["recipe"], {"op": "noise"})
        by = {r["name"]: r for r in c["metrics"]}
        self.assertEqual(by["lm.perplexity"]["comparisons"]["same"]["test"], "identical")
        self.assertNotEqual(by["lm.perplexity"]["values"]["noisy"], by["lm.perplexity"]["values"]["tiny"])
        self.assertTrue((out / "comparison.json").is_file() and (out / "comparison.txt").is_file())
        self.assertFalse((out / "reference-cache").exists())
        self.assertEqual(before, {f.name: f.stat().st_mtime_ns for f in self.model.iterdir()})

    def test_distribution_metrics_against_a_reference(self):
        from llmscan.patch import apply_edit

        if not (self.dir / "noisy2").exists():
            rng = np.random.default_rng(1)
            apply_edit(self.model, self.dir / "noisy2",
                       lambda n, t, c: c.to_float32(n) + rng.normal(0, 0.5, t.shape).astype(np.float32) if n.endswith("wte.weight") else None,
                       {"op": "noise"})
        same = ops.run("eval.run", {"model": str(self.model), "reference": str(self.model), "settings": {**SMALL, "tasks": "distribution,generation"}})
        self.assertNotIn("distribution.kl", same["metrics"])  # a model is not compared with itself
        r = ops.run("eval.run", {"model": str(self.dir / "noisy2"), "reference": str(self.model),
                                 "settings": {**SMALL, "tasks": "distribution,generation"}})
        self.assertGreater(r["metrics"]["distribution.kl"]["value"], 0)
        self.assertLessEqual(r["metrics"]["distribution.js"]["value"], np.log(2) + 1e-6)
        self.assertTrue(0 <= r["metrics"]["distribution.total_variation"]["value"] <= 1)
        self.assertIn("coherence.reference_nll", r["metrics"])

    def test_cli_matches_api(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli.main(["run", "eval.run", f"model={self.model}", "probe=false", "limit=3", "tasks=lm",
                             'settings={"window": 256, "max_document_tokens": 200, "bootstrap": 200}'])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(buf.getvalue())["metrics"]["lm.perplexity"]["value"],
                         self.result["metrics"]["lm.perplexity"]["value"])


class Registry(unittest.TestCase):
    def test_operations_are_registered_and_experimental(self):
        for name in ("eval.run", "eval.compare"):
            op = ops.get(name)
            self.assertTrue(op.experimental)
            self.assertEqual(op.requires, ("torch", "transformers"))
        tiers = ops.run("eval.tasks", {"tier": "full"})
        self.assertTrue(any(s["source"].startswith("remote:") for s in tiers["suites"]))
        self.assertTrue(all(s["license"] for s in tiers["suites"]))


if __name__ == "__main__":
    unittest.main()
