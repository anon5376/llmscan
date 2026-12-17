"""Neuron Lab against tiny randomly initialised models of three architectures.

These check the mechanics (hooks, shapes, exactness of baked edits, replay). They say nothing
about trained models; that evidence is in src/llmscan/lab/README.md. Skipped without torch.
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from llmscan import ops

try:
    import torch
    import transformers
except ImportError:
    torch = None


def build(kind: str, path: Path) -> None:
    torch.manual_seed(0)
    if kind == "gpt2":
        cfg = transformers.GPT2Config(vocab_size=50, n_positions=32, n_embd=16, n_layer=2, n_head=2)
    elif kind == "llama":
        cfg = transformers.LlamaConfig(vocab_size=50, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
                                       num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=32)
    else:
        cfg = transformers.GPTNeoXConfig(vocab_size=50, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
                                         num_attention_heads=2, max_position_embeddings=32)
    model = transformers.AutoModelForCausalLM.from_config(cfg)
    with torch.no_grad():  # default init leaves biases at zero; make them matter
        for name, p in model.named_parameters():
            if name.endswith("bias"):
                p.normal_(0, 0.1)
    model.save_pretrained(path)
    vocab = {f"w{i}": i for i in range(48)} | {"[UNK]": 48, "<eos>": 49}
    from tokenizers import Tokenizer, models, pre_tokenizers
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    transformers.PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", eos_token="<eos>").save_pretrained(path)


PROMPTS = ["w1 w2 w3 w4", "w5 w6 w7"]


@unittest.skipIf(torch is None, "needs the runtime extra")
class Lab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.models = {}
        for kind in ("gpt2", "llama", "neox"):
            build(kind, cls.dir / kind)
            cls.models[kind] = str(cls.dir / kind)

    @classmethod
    def tearDownClass(cls):
        from llmscan import runtime
        runtime.unload()
        cls.tmp.cleanup()

    def run_op(self, name, **params):
        result = ops.run(name, params)
        json.dumps(result, allow_nan=False)  # every result is strict JSON
        return result

    def test_trace_shapes_and_final_layer_matches_the_output(self):
        for kind, m in self.models.items():
            info = self.run_op("lab.model", model=m)
            self.assertEqual((info["n_layers"], info["d_model"], info["n_heads"]), (2, 16, 2), kind)
            t = self.run_op("lab.trace", model=m, prompt=PROMPTS[0])
            self.assertEqual(len(t["tokens"]), 4)
            self.assertEqual(np.shape(t["residual_norm"]), (3, 4))  # embeddings + 2 blocks
            # the last layer's own prediction is the model's prediction
            self.assertEqual(t["layer_prediction"][-1][-1]["token"], t["next_tokens"][0]["token"], kind)
            a = self.run_op("lab.attention", model=m, prompt=PROMPTS[0])
            att = np.array(a["attention"])
            self.assertEqual(att.shape, (2, 2, 4, 4))
            np.testing.assert_allclose(att.sum(-1), 1, atol=2e-3)
            self.assertTrue((np.triu(att[0, 0], 1) == 0).all())  # causal

    def test_hooks_leave_the_weights_alone(self):
        from llmscan import runtime
        m = runtime.load(self.models["llama"], cache=True)
        before = m.trace(PROMPTS[0]).logits
        specs = [{"type": "neuron", "layer": 0, "neurons": [1, 2], "mode": "zero"},
                 {"type": "steer", "layer": 1, "vector": [1.0] * 16, "scale": 2.0}]
        during = m.trace(PROMPTS[0], interventions=specs).logits
        self.assertGreater(np.abs(during - before).max(), 1e-3)
        np.testing.assert_array_equal(m.trace(PROMPTS[0]).logits, before)

    def test_ablation_removes_the_direction_from_every_write(self):
        from llmscan import runtime
        m = runtime.load(self.models["gpt2"], cache=True)
        v = np.random.default_rng(0).standard_normal(16)
        base = m.trace(PROMPTS[0]).resid
        got = m.trace(PROMPTS[0], interventions=[{"type": "ablate", "vector": v.tolist(), "embeddings": True}]).resid
        u = v / np.linalg.norm(v)
        self.assertGreater(np.abs(base @ u).max(), 0.05)
        self.assertLess(np.abs(got @ u).max(), 1e-4)

    def test_baked_edits_equal_the_runtime_interventions(self):
        v = np.random.default_rng(1).standard_normal(16).round(3).tolist()
        cases = {
            "neurons": [{"type": "neuron", "layer": 0, "neurons": [1, 5], "mode": "zero"},
                        {"type": "neuron", "layer": 1, "neurons": [2], "mode": "scale", "value": 3.0}],
            "heads": [{"type": "head", "layer": 1, "heads": [0], "mode": "zero"},
                      {"type": "head", "layer": 0, "heads": [1], "mode": "scale", "value": -0.5}],
            "ablate": [{"type": "ablate", "vector": v}],
            "both": [{"type": "neuron", "layer": 0, "neurons": [3], "mode": "scale", "value": 2.0},
                     {"type": "ablate", "vector": v, "layers": [0]}],
        }
        with_bias = {"set": [{"type": "neuron", "layer": 0, "neurons": [4], "mode": "set", "value": 0.7}],
                     "add": [{"type": "neuron", "layer": 1, "neurons": [4, 6], "mode": "add", "value": -0.4}],
                     "steer": [{"type": "steer", "layer": 0, "vector": v, "scale": 1.5}]}
        for kind, m in self.models.items():
            for name, specs in (cases | (with_bias if kind != "llama" else {})).items():
                out = self.dir / f"{kind}-{name}"
                r = self.run_op("lab.bake", model=m, interventions=specs, out=str(out), verify=PROMPTS)
                ver = r["verification"]
                self.assertLess(ver["max_abs_logit_difference"], 2e-4, (kind, name))
                self.assertGreater(max(p["max_abs_logit_change_from_original"] for p in ver["prompts"]), 1e-3, (kind, name))

    def test_bake_refuses_what_weights_cannot_express(self):
        llama, gpt2 = self.models["llama"], self.models["gpt2"]
        v = [1.0] * 16
        refused = [
            (llama, [{"type": "steer", "layer": 0, "vector": v}]),                       # no bias to add to
            (llama, [{"type": "neuron", "layer": 0, "neurons": [1], "mode": "set", "value": 1.0}]),
            (gpt2, [{"type": "steer", "layer": 0, "vector": v, "positions": [-1]}]),     # one position
            (gpt2, [{"type": "patch", "layer": 0, "position": 0, "values": v}]),
            (gpt2, [{"type": "ablate", "vector": v, "embeddings": True}]),               # tied unembedding
        ]
        for i, (m, specs) in enumerate(refused):
            out = self.dir / f"refused-{i}"
            with self.assertRaises(ops.OperationError, msg=str(specs)):
                self.run_op("lab.bake", model=m, interventions=specs, out=str(out))
            self.assertFalse(out.exists())
        dry = self.run_op("lab.bake", model=gpt2, interventions=[{"type": "ablate", "vector": v}], out=str(self.dir / "dry"), dry_run=True)
        self.assertTrue(dry["dry_run"])
        self.assertFalse((self.dir / "dry").exists())
        with self.assertRaises(ops.OperationError):  # never onto the input
            self.run_op("lab.bake", model=gpt2, interventions=[{"type": "ablate", "vector": v}], out=gpt2)

    def test_steering_pipeline(self):
        m = self.models["neox"]
        pos = [f"w1 w{i} w2" for i in range(3, 11)]
        neg = [f"w20 w{i} w21" for i in range(3, 11)]
        vec = str(self.dir / "v.npz")
        r = self.run_op("steer.extract", model=m, positive=pos, negative=neg, out=vec)
        self.assertEqual(len(r["layers"]), 2)
        self.assertIn("held_out_auroc", r["layers"][0])
        a = self.run_op("steer.apply", model=m, vector=vec, prompts=PROMPTS, layer=0, scales=[0.0, 5.0], controls=3, max_new_tokens=2)
        zero, strong = a["sweep"]
        self.assertAlmostEqual(zero["effect"]["vector"], 0.0, places=6)  # scale 0 is the unmodified model
        self.assertGreater(strong["effect"]["vector"], 0)
        self.assertEqual(strong["effect"]["random_directions"]["count"], 3)
        proj = strong["results"][0]["measurements"]["projection_on_vector"]
        self.assertGreater(proj["after"], proj["before"])
        b = self.run_op("steer.bake", model=m, vector=vec, layer=0, scale=5.0, out=str(self.dir / "steered"), verify=PROMPTS)
        self.assertLess(b["verification"]["max_abs_logit_difference"], 2e-4)
        cmp_ = self.run_op("lab.compare_models", model=m, other=str(self.dir / "steered"), prompts=PROMPTS, max_new_tokens=2)
        self.assertEqual(len(cmp_["results"]), 2)
        self.assertIn("before", cmp_["results"][0])
        self.assertIn("after", cmp_["results"][0])

    def test_causal_effect_has_controls_and_null_is_reported(self):
        m = self.models["gpt2"]
        items = [{"prompt": p, "target": "w9", "foil": "w10"} for p in PROMPTS]
        r = self.run_op("lab.causal", model=m, prompts=items, neurons=[[0, 1], [0, 2]], controls=8, seed=1)
        self.assertEqual(r["control"]["sets"], 8)
        self.assertGreaterEqual(r["p_empirical"], 1 / 9 - 1e-6)
        self.assertIn("random", r["finding"])
        again = self.run_op("lab.causal", model=m, prompts=items, neurons=[[0, 1], [0, 2]], controls=8, seed=1)
        self.assertEqual(r, again)  # seeded controls reproduce
        h = self.run_op("lab.causal", model=m, prompts=items, heads=[[1, 0]], controls=3)
        self.assertEqual(h["control"]["sets"], 3)
        with self.assertRaises(ops.OperationError):
            self.run_op("lab.causal", model=m, prompts=items)

    def test_patching_all_of_a_layer_restores_the_clean_answer(self):
        for kind, m in self.models.items():
            r = self.run_op("lab.patch", model=m, clean="w1 w2 w3", corrupt="w1 w7 w3", target="w9", foil="w10")
            grid = np.array(r["restored"])
            self.assertEqual(grid.shape, (2, 3))
            # the last block's last token is the whole input to the unembedding
            self.assertAlmostEqual(float(grid[-1, -1]), 1.0, places=3, msg=kind)
            # tokens before the changed one are identical in both runs, so patching them does nothing
            self.assertAlmostEqual(float(np.abs(grid[:, 0]).max()), 0.0, places=4, msg=kind)

    def test_other_views_and_experiment_replay(self):
        m = self.models["llama"]
        self.run_op("lab.neuron", model=m, layer=1, neuron=3, prompts=PROMPTS)
        c = self.run_op("lab.compare_prompts", model=m, prompt_a=PROMPTS[0], prompt_b=PROMPTS[0])
        self.assertTrue(all(abs(x - 1) < 1e-4 for x in c["last_token"]["resid_cosine_last_token"]))
        self.assertEqual(c["last_token"]["kl_next_token"], 0.0)
        self.run_op("lab.features", model=m, prompts=[f"w{i} w{i + 1}" for i in range(8)], layer=1, labels=[0, 1] * 4)
        f = self.run_op("lab.find_neurons", model=m, positive=[f"w1 w{i}" for i in range(2, 8)],
                        negative=[f"w30 w{i}" for i in range(2, 8)], top=3, validate=True, controls=3)
        self.assertEqual(f["correlation"]["kind"], "correlation")
        self.assertEqual(len(f["neurons"]), 3)
        exp = self.dir / "e.json"
        specs = [{"type": "neuron", "layer": 0, "neurons": [1], "mode": "zero"}]
        saved = self.run_op("lab.experiment", op="lab.intervene", out=str(exp), note="t",
                            params={"model": m, "prompts": PROMPTS, "interventions": specs, "max_new_tokens": 3})
        self.assertIn("before", saved["result"]["results"][0])
        again = self.run_op("lab.replay", experiment=str(exp))
        self.assertTrue(again["reproduced"] and again["identical"])
        self.assertEqual(again["inputs_changed"], [])
        with self.assertRaises(ops.OperationError):
            self.run_op("lab.experiment", op="lab.intervene", out=str(exp), params={"model": m, "prompts": PROMPTS, "interventions": specs})


if __name__ == "__main__":
    unittest.main()
