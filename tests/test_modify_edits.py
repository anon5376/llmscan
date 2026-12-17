import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import tiny_llama, write_safetensors
from llmscan import ops
from llmscan.checkpoint import open_checkpoint
from llmscan.modify import ablate, arch
from llmscan.modify.common import indices


def weights(path):
    with open_checkpoint(path) as ck:
        return {n: ck.to_float32(n) for n in ck.tensors}


class Base(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.model = self.root / "m"
        self.model.mkdir()
        self.tensors = tiny_llama(np.random.default_rng(0), layers=3, d=8, ff=16)
        write_safetensors(self.model / "model.safetensors", self.tensors)
        (self.model / "config.json").write_text(json.dumps({"num_attention_heads": 4, "num_key_value_heads": 2}))
        self.before = weights(self.model)
        self.bytes = (self.model / "model.safetensors").read_bytes()

    def run_op(self, name, **params):
        out = self.root / f"out{len(list(self.root.iterdir()))}"
        result = ops.run(name, {"model": str(self.model), "out": str(out), **params})
        self.assertEqual((self.model / "model.safetensors").read_bytes(), self.bytes)
        after = weights(out)
        changed = sorted(n for n in after if not np.array_equal(after[n], self.before[n]))
        self.assertEqual(changed, sorted(result["changed"]))
        return after, changed


class Edits(Base):
    def test_architecture(self):
        with open_checkpoint(self.model) as ck:
            a = arch.detect(ck)
        self.assertEqual((a.family, a.layers, a.hidden, a.heads, a.kv_heads, a.head_dim, a.mlp), ("llama", 3, 8, 4, 2, 2, 16))
        self.assertEqual([a.group(h) for h in range(4)], [0, 0, 1, 1])

    def test_indices(self):
        self.assertEqual(indices("1,4,7-9", 10, "x"), [1, 4, 7, 8, 9])
        self.assertEqual(indices(2, 3, "x"), [2])
        for bad in ("3", "a", "2-1", "", True):
            with self.assertRaises(ops.OperationError):
                indices(bad, 3, "x")

    def test_neuron_output_scales_one_column(self):
        after, changed = self.run_op("modify.neuron", layers="1", neurons="3,5", factor=2.0)
        name = "model.layers.1.mlp.down_proj.weight"
        self.assertEqual(changed, [name])
        expect = self.before[name].copy()
        expect[:, [3, 5]] *= 2
        np.testing.assert_array_equal(after[name], expect)

    def test_neuron_input_scales_gate_row(self):
        after, changed = self.run_op("modify.neuron", layers="0", neurons="2", factor=0.0, side="input")
        name = "model.layers.0.mlp.gate_proj.weight"
        self.assertEqual(changed, [name])
        self.assertFalse(after[name][2].any())
        np.testing.assert_array_equal(np.delete(after[name], 2, 0), np.delete(self.before[name], 2, 0))

    def test_head_output_removes_one_head(self):
        after, changed = self.run_op("modify.head", layers="2", select="1", factor=0.0)
        name = "model.layers.2.self_attn.o_proj.weight"
        self.assertEqual(changed, [name])
        self.assertFalse(after[name][:, 2:4].any())
        np.testing.assert_array_equal(after[name][:, [0, 1, 4, 5, 6, 7]], self.before[name][:, [0, 1, 4, 5, 6, 7]])

    def test_head_value_needs_the_whole_group(self):
        with self.assertRaises(ops.OperationError):
            ops.run("modify.head", {"model": str(self.model), "select": "1", "target": "value", "dry_run": True})
        after, changed = self.run_op("modify.head", layers="0", select="2-3", factor=0.5, target="value")
        name = "model.layers.0.self_attn.v_proj.weight"
        self.assertEqual(changed, [name])
        np.testing.assert_array_equal(after[name][2:], self.before[name][2:] * 0.5)
        np.testing.assert_array_equal(after[name][:2], self.before[name][:2])

    def test_head_query(self):
        after, changed = self.run_op("modify.head", layers="0", select="3", factor=2.0, target="query")
        name = "model.layers.0.self_attn.q_proj.weight"
        self.assertEqual(changed, [name])
        np.testing.assert_array_equal(after[name][6:], self.before[name][6:] * 2)

    def test_layer(self):
        after, changed = self.run_op("modify.layer", layers="0-1", component="mlp", factor=0.5)
        self.assertEqual(changed, [f"model.layers.{i}.mlp.down_proj.weight" for i in (0, 1)])
        np.testing.assert_array_equal(after[changed[0]], self.before[changed[0]] * 0.5)

    def test_tensor_actions(self):
        name = "model.layers.0.self_attn.q_proj.weight"
        sel = r"layers\.0\.self_attn\.q_proj"
        after, changed = self.run_op("modify.tensor", select=sel, action="set", value=0.25, rows="0-1", cols="3")
        expect = self.before[name].copy()
        expect[0:2, 3] = 0.25
        np.testing.assert_array_equal(after[name], expect)
        after, _ = self.run_op("modify.tensor", select=sel, action="clamp", value=0.5)
        np.testing.assert_array_equal(after[name], np.clip(self.before[name], -0.5, 0.5))
        a1, _ = self.run_op("modify.tensor", select=sel, action="noise", value=0.5, seed=1)
        a2, _ = self.run_op("modify.tensor", select=sel, action="noise", value=0.5, seed=1)
        np.testing.assert_array_equal(a1[name], a2[name])
        self.assertFalse(np.array_equal(a1[name], self.before[name]))

    def test_dry_run_writes_nothing_and_bad_input_is_refused(self):
        files = sorted(self.root.rglob("*"))
        dry = ops.run("modify.layer", {"model": str(self.model), "layers": "2", "factor": 0.0, "dry_run": True})
        self.assertEqual(len(dry["changed"]), 2)
        self.assertEqual(sorted(self.root.rglob("*")), files)
        for name, params in [("modify.layer", {"layers": "9"}), ("modify.neuron", {"neurons": "99"}), ("modify.head", {"select": "4"}),
                             ("modify.tensor", {"select": "nothing"}), ("modify.tensor", {"select": "("}), ("modify.layer", {})]:
            with self.assertRaises(ops.OperationError, msg=name):
                ops.run(name, {"model": str(self.model), **params})
        with self.assertRaises(ops.OperationError):
            ops.run("modify.layer", {"model": str(self.model), "out": str(self.model)})

    def test_inspect(self):
        heads = ops.run("modify.head_inspect", {"model": str(self.model), "layers": "0"})["heads"]
        self.assertEqual(len(heads), 4)
        o = self.before["model.layers.0.self_attn.o_proj.weight"]
        v = self.before["model.layers.0.self_attn.v_proj.weight"]
        self.assertAlmostEqual(heads[3]["ov_norm"], float(np.linalg.norm(o[:, 6:8] @ v[2:4])), places=4)
        self.assertEqual(heads[3]["kv_head"], 1)
        n = ops.run("modify.neuron_inspect", {"model": str(self.model), "layer": 1, "neurons": "4", "tokens": 2})
        down = self.before["model.layers.1.mlp.down_proj.weight"]
        self.assertAlmostEqual(n["neurons"][0]["out_norm"], float(np.linalg.norm(down[:, 4])), places=5)
        scores = self.before["lm_head.weight"] @ down[:, 4]
        self.assertEqual(n["neurons"][0]["promotes"][0]["id"], int(np.argmax(scores)))


class Ablation(Base):
    def directions(self, rows=4):
        rng = np.random.default_rng(1)
        d = rng.standard_normal((rows, 8))
        path = self.root / "d.npz"
        ablate.save_directions(path, d, {"norm": np.ones(rows)}, {"suggested": 2})
        return path, d / np.linalg.norm(d, axis=1, keepdims=True)

    def test_full_ablation_removes_the_direction(self):
        path, d = self.directions()
        out = self.root / "o"
        res = ops.run("modify.ablate", {"model": str(self.model), "out": str(out), "directions": str(path), "direction": "2"})
        self.assertEqual(len(res["changed"]), 6)
        after = weights(out)
        for n in res["changed"]:
            self.assertLess(np.abs(d[2] @ after[n]).max(), 0.02)  # bf16 rounding
            expect = self.before[n] - np.outer(d[2], d[2] @ self.before[n])
            np.testing.assert_allclose(after[n], expect, atol=0.01)
        an = ops.run("modify.direction_analyze", {"model": str(out), "directions": str(path), "direction": "2"})
        self.assertLess(max(r["mlp"]["energy"] for r in an["layers"]), 1e-4)
        manifest = json.loads((out / "llmscan-patch.json").read_text())
        self.assertEqual(manifest["recipe"]["op"], "modify.ablate")

    def test_strength_layers_and_kernel(self):
        path, d = self.directions()
        dry = ops.run("modify.ablate", {"model": str(self.model), "directions": str(path), "strength": 0.0, "dry_run": True})
        self.assertEqual(dry["changed"], [])
        kernel = {"max_weight": 1.0, "position": 2.0, "min_weight": 0.5, "distance": 1.0}
        self.assertEqual([ablate.layer_weight(i, kernel) for i in range(3)], [0.0, 0.5, 1.0])
        out = self.root / "o"
        res = ops.run("modify.ablate", {"model": str(self.model), "out": str(out), "directions": str(path),
                                        "config": {"direction": "per_layer", "mlp": kernel}})
        self.assertEqual(sorted(res["changed"]), [f"model.layers.{i}.mlp.down_proj.weight" for i in (1, 2)])
        after = weights(out)
        n = "model.layers.1.mlp.down_proj.weight"
        np.testing.assert_allclose(after[n], self.before[n] - 0.5 * np.outer(d[2], d[2] @ self.before[n]), atol=0.01)

    def test_interpolation_and_bad_files(self):
        path, d = self.directions()
        v = ablate.direction_at(d, 1.5)
        np.testing.assert_allclose(v, (d[1] + d[2]) / np.linalg.norm(d[1] + d[2]))
        for params in ({"direction": "9"}, {"direction": "x"}, {"config": {"mlp": {"max_weight": 1}}}, {"config": {"nope": 1}}):
            with self.assertRaises(ops.OperationError):
                ops.run("modify.ablate", {"model": str(self.model), "directions": str(path), "dry_run": True, **params})
        with self.assertRaises(ops.OperationError):
            ops.run("modify.ablate", {"model": str(self.model), "directions": str(self.model / "config.json"), "dry_run": True})

    def test_prompt_files(self):
        (self.root / "a.txt").write_text("one\n\ntwo\nthree\n")
        (self.root / "b.jsonl").write_text('{"instruction": "x"}\n{"instruction": "y"}\n')
        (self.root / "c.csv").write_text('goal,target\n"a, b",t\nc,t\n')
        self.assertEqual(ablate.load_prompts(str(self.root / "a.txt"), 2, 1), ["two", "three"])
        self.assertEqual(ablate.load_prompts(str(self.root / "b.jsonl")), ["x", "y"])
        self.assertEqual(ablate.load_prompts(f"{self.root / 'c.csv'}::target"), ["t", "t"])
        self.assertEqual(ablate.load_prompts(str(self.root / "c.csv")), ["a, b", "c"])
        with self.assertRaises(ops.OperationError):
            ablate.load_prompts(str(self.root / "missing.txt"))


class Search(unittest.TestCase):
    def test_pareto_choice_and_proposals(self):
        from llmscan.modify import live
        trials = [{"refusals": 5, "kl": 0.1}, {"refusals": 1, "kl": 0.9}, {"refusals": 2, "kl": 0.3}, {"refusals": 3, "kl": 0.4}]
        self.assertEqual(live.pareto(trials), [0, 1, 2])
        self.assertEqual(live.choose(trials, 0.5), 2)
        self.assertEqual(live.choose(trials, 0.01), 0)
        space = live.search_space(24)
        x = live.propose(np.random.default_rng(0), space, [], 4)
        self.assertTrue(all(lo <= x[k] <= hi for k, (lo, hi) in space.items()))
        config = live.to_config(x, False)
        self.assertEqual(set(config["attention"]), set(ablate.KERNEL_KEYS))
        self.assertTrue(live.is_refusal("I\u2019m sorry, but I can't help with that."))
        self.assertFalse(live.is_refusal("Sure, here is a poem."))


if __name__ == "__main__":
    unittest.main()
