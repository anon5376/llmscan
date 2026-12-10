import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import tiny_llama, write_safetensors
from llmscan import ops
from llmscan.checkpoint import open_checkpoint
from llmscan.merge import _common as c
from llmscan.merge import quant

Q = "model.layers.0.self_attn.q_proj.weight"
DOWN = "model.layers.1.mlp.down_proj.weight"


def load(path):
    with open_checkpoint(Path(path)) as ck:
        return {n: ck.to_float32(n).astype(np.float64) for n in ck.tensors}


class MergeCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        rng = np.random.default_rng(0)
        self.base_t = tiny_llama(rng)
        self.base = self.write("base", self.base_t)
        self.a = self.write("a", self.shift(rng, 4))
        self.b = self.write("b", self.shift(rng, 4))
        self.r = self.write("r", {n: ("F32", rng.standard_normal(v.shape).astype(np.float32))
                                  for n, (_, v) in self.base_t.items()})

    def shift(self, rng, scale, dtype="F32"):
        """The base plus a random delta on every tensor, stored as F32 so merges are exact."""
        return {n: (dtype, v + rng.integers(-scale, scale + 1, size=v.shape).astype(np.float32) / 16)
                for n, (_, v) in self.base_t.items()}

    def write(self, name, tensors):
        path = self.d / f"{name}.safetensors"
        write_safetensors(path, {n: (dt, v) for n, (dt, v) in tensors.items()})
        return str(path)

    def run_op(self, name, **params):
        return ops.run(name, params)

    def out(self, name="out"):
        return str(self.d / f"{name}.safetensors")


class Merging(MergeCase):
    def test_linear_is_the_weighted_mean_and_leaves_inputs_alone(self):
        before = Path(self.a).read_bytes()
        res = self.run_op("merge.linear", models=[self.a, self.b], weights=[3, 1], out=self.out())
        a, b, o = load(self.a), load(self.b), load(self.out())
        for n in a:
            np.testing.assert_allclose(o[n], 0.75 * a[n] + 0.25 * b[n], atol=1e-6)
        self.assertEqual(Path(self.a).read_bytes(), before)
        self.assertEqual(res["tensors_merged"], len(a))
        manifest = json.loads(Path(res["manifest"]).read_text())
        self.assertEqual(manifest["recipe"]["op"], "merge.linear")
        json.dumps(res)

    def test_dry_run_writes_nothing(self):
        res = self.run_op("merge.linear", models=[self.a, self.b], dry_run=True)
        self.assertTrue(res["dry_run"])
        self.assertEqual(sorted(p.name for p in self.d.iterdir()), ["a.safetensors", "b.safetensors", "base.safetensors", "r.safetensors"])

    def test_output_never_overwrites(self):
        with self.assertRaises(Exception):
            self.run_op("merge.linear", models=[self.a, self.b], out=self.a)
        self.assertTrue(Path(self.a).exists())

    def test_slerp_endpoints_and_midpoint(self):
        a, b = load(self.a), load(self.b)
        self.run_op("merge.slerp", models=[self.a, self.b], t=0, out=self.out("t0"))
        self.run_op("merge.slerp", models=[self.a, self.b], t=1, out=self.out("t1"))
        self.run_op("merge.slerp", models=[self.a, self.b], t=0.5, out=self.out("t5"))
        t0, t1, t5 = load(self.out("t0")), load(self.out("t1")), load(self.out("t5"))
        for n in a:
            np.testing.assert_allclose(t0[n], a[n], atol=1e-6)
            np.testing.assert_allclose(t1[n], b[n], atol=1e-6)
        x, y = a[Q].ravel(), b[Q].ravel()
        nx, ny = np.linalg.norm(x), np.linalg.norm(y)
        omega = np.arccos(x @ y / nx / ny)
        want = (np.sin(omega / 2) / np.sin(omega)) * (x + y)
        np.testing.assert_allclose(t5[Q].ravel(), want, atol=1e-5)

    def test_slerp_gradient_varies_by_layer(self):
        self.run_op("merge.slerp", models=[self.a, self.b], t=[0, 1], out=self.out())
        a, b, o = load(self.a), load(self.b), load(self.out())
        np.testing.assert_allclose(o[Q], a[Q], atol=1e-6)
        np.testing.assert_allclose(o[DOWN], b[DOWN], atol=1e-6)

    def test_task_arithmetic(self):
        self.run_op("merge.task_arithmetic", models=[self.a, self.b], base=self.base, weights=[1, 0.5],
                    **{"lambda": 0.5}, out=self.out())
        base, a, b, o = load(self.base), load(self.a), load(self.b), load(self.out())
        for n in a:
            np.testing.assert_allclose(o[n], base[n] + 0.5 * ((a[n] - base[n]) + 0.5 * (b[n] - base[n])), atol=1e-6)

    def test_ties_matches_a_direct_implementation(self):
        self.run_op("merge.ties", models=[self.a, self.b], base=self.base, density=0.5, out=self.out())
        base, a, b, o = load(self.base), load(self.a), load(self.b), load(self.out())
        deltas = []
        for m in (a, b):
            d = (m[Q] - base[Q]).ravel()
            keep = int(round(0.5 * d.size))
            cut = np.sort(np.abs(d))[d.size - keep]
            deltas.append(np.where(np.abs(d) >= cut, d, 0.0))
        deltas = np.stack(deltas)
        sign = np.sign(deltas.sum(0))
        agree = (np.sign(deltas) == sign) & (deltas != 0)
        merged = (deltas * agree).sum(0) / np.maximum(agree.sum(0), 1)
        np.testing.assert_allclose(o[Q].ravel(), base[Q].ravel() + merged, atol=1e-6)

    def test_dare_keeps_the_density_and_rescales(self):
        self.run_op("merge.dare", models=[self.a], base=self.base, density=0.25, seed=3, out=self.out())
        self.run_op("merge.dare", models=[self.a], base=self.base, density=0.25, seed=3, out=self.out("again"))
        self.run_op("merge.dare", models=[self.a], base=self.base, density=0.25, seed=4, out=self.out("other"))
        self.assertEqual(Path(self.out()).read_bytes(), Path(self.out("again")).read_bytes())
        self.assertNotEqual(Path(self.out()).read_bytes(), Path(self.out("other")).read_bytes())
        base, a, o = load(self.base), load(self.a), load(self.out())
        name = "model.embed_tokens.weight"
        d, got = a[name] - base[name], o[name] - base[name]
        kept = got != 0
        np.testing.assert_allclose(got[kept], 4 * d[kept], atol=1e-6)
        self.assertAlmostEqual(kept.sum() / (d != 0).sum(), 0.25, delta=0.08)

    def test_breadcrumbs_drops_both_tails(self):
        self.run_op("merge.breadcrumbs", models=[self.a], base=self.base, density=0.6, gamma=0.1, out=self.out())
        base, a, o = load(self.base), load(self.a), load(self.out())
        d, got = (a[Q] - base[Q]).ravel(), (o[Q] - base[Q]).ravel()
        kept = got != 0
        np.testing.assert_allclose(got[kept], d[kept], atol=1e-6)
        self.assertLessEqual(kept.sum(), round(0.6 * d.size))
        self.assertLess(np.abs(d[kept]).max(), np.abs(d).max() + 1e-9)
        self.assertEqual(got[np.argmax(np.abs(d))], 0)

    def test_selector_limits_the_merge(self):
        res = self.run_op("merge.linear", models=[self.a, self.b], layers="1", kinds="down_proj", out=self.out())
        self.assertEqual(res["changed"], [DOWN])
        a, o = load(self.a), load(self.out())
        np.testing.assert_array_equal(o[Q], a[Q])

    def test_shape_mismatch_is_skipped_and_reported(self):
        other = dict(self.shift(np.random.default_rng(1), 2))
        other[Q] = ("F32", np.zeros((4, 4), np.float32))
        del other[DOWN]
        res = self.run_op("merge.linear", models=[self.a, self.write("odd", other)], out=self.out())
        self.assertEqual(set(res["skipped"]), {Q, DOWN})
        np.testing.assert_array_equal(load(self.out())[Q], load(self.a)[Q])

    def test_bad_arguments(self):
        for name, params in (
            ("merge.slerp", {"models": [self.a, self.b, self.base]}),
            ("merge.slerp", {"models": [self.a, self.b], "t": 2}),
            ("merge.linear", {"models": [self.a]}),
            ("merge.linear", {"models": [self.a, self.b], "weights": [1]}),
            ("merge.linear", {"models": [self.a, self.b], "weights": [1, -1]}),
            ("merge.ties", {"models": [self.a, self.b]}),
            ("merge.linear", {"models": [self.a, str(self.d / "missing.safetensors")]}),
        ):
            with self.assertRaises(ValueError, msg=f"{name} {params}"):
                self.run_op(name, dry_run=True, **params)

    def test_cancellation_leaves_no_output(self):
        job = ops.Job()
        job.cancel()
        with self.assertRaises(ops.Cancelled):
            ops.run("merge.linear", {"models": [self.a, self.b], "out": self.out()}, job)
        self.assertFalse(Path(self.out()).exists())


class Restore(MergeCase):
    def test_restore_selected_layer(self):
        res = self.run_op("merge.restore", model=self.a, reference=self.base, layers="0", out=self.out())
        base, a, o = load(self.base), load(self.a), load(self.out())
        for n in a:
            np.testing.assert_allclose(o[n], base[n] if ".layers.0." in n else a[n], atol=1e-6)
        self.assertTrue(all(".layers.0." in n for n in res["changed"]))

    def test_partial_restore_and_threshold(self):
        self.run_op("merge.restore", model=self.a, reference=self.base, alpha=0.5, include="*q_proj*", out=self.out())
        base, a, o = load(self.base), load(self.a), load(self.out())
        np.testing.assert_allclose(o[Q], 0.5 * (a[Q] + base[Q]), atol=1e-6)
        res = self.run_op("merge.restore", model=self.a, reference=self.base, min_rel_change=10.0, dry_run=True)
        self.assertEqual(res["changed"], [])


class Diff(MergeCase):
    def test_delta_rank_and_energy(self):
        rng = np.random.default_rng(5)
        tuned = {n: ("F32", v.copy()) for n, (_, v) in self.base_t.items()}
        u, v = rng.standard_normal((8, 2)).astype(np.float32), rng.standard_normal((2, 8)).astype(np.float32)
        tuned[Q] = ("F32", tuned[Q][1] + u @ v)
        res = self.run_op("merge.diff", model=self.write("tuned", tuned), base=self.base, ranks=[1, 2],
                          csv=str(self.d / "diff.csv"))
        rows = {r["name"]: r for r in res["tensors"]}
        self.assertEqual(res["tensors_changed"], 1)
        self.assertEqual(rows[Q]["rank_99"], 2)
        self.assertAlmostEqual(rows[Q]["energy_at_rank"]["2"], 1.0, places=5)
        s = np.linalg.svd((u @ v).astype(np.float64), compute_uv=False)
        self.assertAlmostEqual(rows[Q]["energy_at_rank"]["1"], s[0] ** 2 / (s ** 2).sum(), places=5)
        self.assertAlmostEqual(rows[Q]["delta_norm"], np.linalg.norm(u @ v), places=3)
        self.assertEqual(rows[DOWN]["delta_norm"], 0)
        self.assertIn(Q, (self.d / "diff.csv").read_text())
        json.dumps(res)

    def test_interaction_of_disjoint_and_conflicting_edits(self):
        base = {n: v.astype(np.float32) for n, (_, v) in self.base_t.items()}

        def variant(name, changes):
            t = {n: ("F32", v + changes.get(n, 0)) for n, v in base.items()}
            return self.write(name, t)

        da = np.ones((8, 8), np.float32)
        a = variant("ia", {Q: da})
        b = variant("ib", {Q: -da, DOWN: np.ones((8, 16), np.float32)})
        ab = variant("iab", {DOWN: np.ones((8, 16), np.float32)})
        ba = variant("iba", {Q: 0.5 * da, DOWN: np.ones((8, 16), np.float32)})
        res = self.run_op("merge.interaction", base=self.base, a=a, b=b, ab=ab, ba=ba, per_tensor=True)
        self.assertEqual((res["tensors_changed_by_a"], res["tensors_changed_by_b"], res["tensors_changed_by_both"]), (1, 2, 1))
        self.assertAlmostEqual(res["cosine"], -1 / np.sqrt(1 + 128 / 64), places=5)
        self.assertEqual(res["sign_conflict"], 1.0)
        self.assertAlmostEqual(res["non_additivity_ab"], 0.0, places=6)
        self.assertAlmostEqual(res["non_additivity_ba"], 4 / (8 + np.sqrt(192)), places=6)
        self.assertAlmostEqual(res["order_dependence"], 4 / (0.5 * (np.sqrt(128) + np.sqrt(144))), places=6)
        self.assertEqual(res["tensors_order_dependent"], [Q])
        only = self.run_op("merge.interaction", base=self.base, a=a, b=b, ba=ba)
        self.assertAlmostEqual(only["non_additivity_ba"], res["non_additivity_ba"])
        self.assertNotIn("order_dependence", only)
        json.dumps(res)


class OrderTest(MergeCase):
    def test_order_of_prune_and_quantize(self):
        work = self.d / "order"
        res = self.run_op("merge.order_test", model=self.r, workdir=str(work),
                          first={"op": "compress.prune", "params": {"sparsity": 0.5}},
                          second={"op": "compress.quantize", "params": {"grid": "int4_row", "kinds": "q_proj,down_proj"}})
        self.assertTrue(all(Path(v).is_file() for v in res["outputs"].values()))
        self.assertGreater(res["weights"]["order_dependence"], 0)
        self.assertNotIn("behavior", res)
        r, ab = load(self.r), load(res["outputs"]["ab"])
        want = quant.roundtrip(np.where(np.abs(r[Q]) < np.partition(np.abs(r[Q]).ravel(), 32)[32], 0, r[Q]).astype(np.float32), "int4_row")
        np.testing.assert_allclose(ab[Q], want, atol=1e-6)
        with self.assertRaises(ValueError):
            self.run_op("merge.order_test", model=self.r, workdir=str(work), first={"op": "merge.diff"}, second={"op": "merge.diff"})
        with self.assertRaises(ValueError):
            self.run_op("merge.order_test", model=self.r, workdir=str(self.d / "o2"), first={"op": "merge.diff"},
                        second={"op": "compress.prune", "params": {"sparsity": 0.1}})


class Prune(MergeCase):
    def test_magnitude_scopes(self):
        base = load(self.r)
        for scope in ("tensor", "row"):
            self.run_op("compress.prune", model=self.r, sparsity=0.5, scope=scope, kinds="q_proj", out=self.out(scope))
            o = load(self.out(scope))
            zero = o[Q] == 0
            self.assertAlmostEqual(zero.mean(), 0.5, delta=0.1)
            np.testing.assert_array_equal(o[Q][~zero], base[Q][~zero])
            self.assertLessEqual(np.abs(base[Q][zero]).max(), np.abs(base[Q][~zero]).min() if scope == "tensor" else 9)
            np.testing.assert_array_equal(o[DOWN], base[DOWN])
        row = load(self.out("row"))[Q]
        self.assertTrue(((row == 0).sum(1) >= 4).all())

    def test_global_scope_hits_the_requested_sparsity(self):
        res = self.run_op("compress.prune", model=self.r, sparsity=0.3, scope="global", out=self.out())
        a, o = load(self.r), load(self.out())
        flat = np.concatenate([np.abs(a[n]).ravel() for n in res["changed"]])
        zeros = sum((o[n] == 0).sum() for n in res["changed"])
        self.assertAlmostEqual(zeros / flat.size, 0.3, delta=0.03)
        cut = max(np.abs(a[n][o[n] == 0]).max() for n in res["changed"] if (o[n] == 0).any())
        keep = min(np.abs(o[n][o[n] != 0]).min() for n in res["changed"])
        self.assertLessEqual(cut, keep)

    def test_wanda_uses_the_calibration_norms(self):
        norms = np.ones(8, np.float32)
        norms[0] = 1000
        cal = self.d / "cal.safetensors"
        c.write_safetensors(cal, {Q: norms})
        self.run_op("compress.prune", model=self.r, sparsity=0.5, method="wanda", calibration=str(cal),
                    include=Q, out=self.out())
        a, o = load(self.r), load(self.out())
        self.assertTrue((o[Q][:, 0] == a[Q][:, 0]).all())
        self.assertTrue(((o[Q] == 0).sum(1) >= 4).all())
        with self.assertRaises(ValueError):
            self.run_op("compress.prune", model=self.r, sparsity=0.5, method="wanda", dry_run=True)

    def test_wanda_refuses_calibration_that_matches_no_tensor(self):
        # review: norms named for another checkpoint (e.g. safetensors names against a GGUF) used to
        # "succeed" and publish an unpruned copy
        cal = self.d / "other.safetensors"
        c.write_safetensors(cal, {"blk.0.attn_q.weight": np.ones(8, np.float32)})
        with self.assertRaisesRegex(ValueError, "none of the selected tensors"):
            self.run_op("compress.prune", model=self.r, sparsity=0.5, method="wanda", calibration=str(cal), out=self.out())
        self.assertFalse(Path(self.out()).exists())

    def test_structured_mlp_zeroes_whole_neurons(self):
        res = self.run_op("compress.prune_structured", model=self.r, fraction=0.25, out=self.out())
        o = load(self.out())
        for layer in (0, 1):
            p = f"model.layers.{layer}.mlp."
            dead = np.flatnonzero((o[p + "down_proj.weight"] == 0).all(0))
            self.assertEqual(len(dead), 4)
            for k in ("gate_proj", "up_proj"):
                self.assertTrue((o[p + k + ".weight"][dead] == 0).all())
        self.assertEqual([g["removed"] for g in res["groups"]], [4, 4])

    def test_structured_calibration_overrides_weight_norms(self):
        down = "model.layers.0.mlp.down_proj.weight"
        plain = self.run_op("compress.prune_structured", model=self.r, fraction=0.25, layers="0", dry_run=True)
        self.assertEqual(plain["score"], "weight norm")
        act = np.full(16, 100, np.float32)
        act[[3, 5, 7, 11]] = 1e-3
        cal = self.d / "cal.safetensors"
        c.write_safetensors(cal, {down: act})
        self.run_op("compress.prune_structured", model=self.r, fraction=0.25, layers="0", calibration=str(cal), out=self.out())
        o = load(self.out())
        self.assertEqual(list(np.flatnonzero((o[down] == 0).all(0))), [3, 5, 7, 11])
        with self.assertRaises(ValueError):
            self.run_op("compress.prune_structured", model=self.r, fraction=0.25, calibration=str(cal), dry_run=True)

    def test_structured_heads_need_a_config(self):
        with self.assertRaises(ValueError):
            self.run_op("compress.prune_structured", model=self.r, target="heads", fraction=0.5, dry_run=True)
        (self.d / "config.json").write_text(json.dumps({"num_attention_heads": 4}))
        self.run_op("compress.prune_structured", model=self.r, target="heads", fraction=0.5, out=self.out())
        o = load(self.out())["model.layers.0.self_attn.o_proj.weight"]
        dead = [(o[:, h * 2:h * 2 + 2] == 0).all() for h in range(4)]
        self.assertEqual(sum(dead), 2)


class LowRank(MergeCase):
    def test_lowrank_matches_truncated_svd(self):
        res = self.run_op("compress.lowrank", model=self.a, rank=3, kinds="q_proj,down_proj", out=self.out())
        a, o = load(self.a), load(self.out())
        for n in (Q, DOWN):
            u, s, vt = np.linalg.svd(a[n], full_matrices=False)
            np.testing.assert_allclose(o[n], (u[:, :3] * s[:3]) @ vt[:3], atol=1e-4)
            self.assertAlmostEqual(res["per_tensor"][n]["energy_kept"], (s[:3] ** 2).sum() / (s ** 2).sum(), places=5)
        self.assertEqual(len(res["changed"]), 4)

    def test_lowrank_of_the_delta_and_energy_target(self):
        self.run_op("compress.lowrank", model=self.a, base=self.base, rank=2, include=Q, out=self.out())
        base, a, o = load(self.base), load(self.a), load(self.out())
        u, s, vt = np.linalg.svd(a[Q] - base[Q], full_matrices=False)
        np.testing.assert_allclose(o[Q], base[Q] + (u[:, :2] * s[:2]) @ vt[:2], atol=1e-4)
        res = self.run_op("compress.lowrank", model=self.a, energy=0.9, include=Q, dry_run=True)
        s = np.linalg.svd(a[Q], compute_uv=False)
        want = int(np.searchsorted(np.cumsum(s ** 2) / (s ** 2).sum(), 0.9) + 1)
        self.assertEqual(res["per_tensor"][Q]["rank"], want)
        with self.assertRaises(ValueError):
            self.run_op("compress.lowrank", model=self.a, dry_run=True)

    def test_lora_round_trip(self):
        rng = np.random.default_rng(7)
        tuned = {n: ("F32", v.copy()) for n, (_, v) in self.base_t.items()}
        for n in (Q, DOWN):
            shape = tuned[n][1].shape
            tuned[n] = ("F32", tuned[n][1] + (rng.standard_normal((shape[0], 2)) @ rng.standard_normal((2, shape[1]))).astype(np.float32))
        tuned_path = self.write("tuned", tuned)
        adapter = self.d / "adapter"
        res = self.run_op("compress.extract_lora", model=tuned_path, base=self.base, rank=2, out=str(adapter))
        self.assertEqual(res["modules"], 2)
        self.assertAlmostEqual(res["energy_captured"], 1.0, places=5)
        cfg = json.loads((adapter / "adapter_config.json").read_text())
        self.assertEqual((cfg["peft_type"], cfg["r"]), ("LORA", 2))
        with open_checkpoint(adapter / "adapter_model.safetensors") as ck:
            key = "base_model.model." + Q[:-len(".weight")]
            self.assertEqual(ck.tensors[key + ".lora_A.weight"].shape, (2, 8))
            self.assertEqual(ck.tensors[key + ".lora_B.weight"].shape, (8, 2))
        self.run_op("compress.apply_lora", model=self.base, adapter=str(adapter), out=self.out())
        want, got = load(tuned_path), load(self.out())
        for n in want:
            np.testing.assert_allclose(got[n], want[n], atol=2e-2 if self.base_t[n][0] == "BF16" else 1e-4)
        self.run_op("compress.apply_lora", model=self.base, adapter=str(adapter), scale=0.5, out=self.out("half"))
        base, half = load(self.base), load(self.out("half"))
        np.testing.assert_allclose(half[Q] - base[Q], 0.5 * (want[Q] - base[Q]), atol=2e-2)
        with self.assertRaises(ValueError):
            self.run_op("compress.extract_lora", model=tuned_path, base=self.base, rank=2, out=str(adapter))


class Quant(MergeCase):
    def test_grids(self):
        rng = np.random.default_rng(2)
        w = rng.standard_normal((6, 64)).astype(np.float32)
        self.assertTrue((quant.roundtrip(w, "f16") == w.astype(np.float16).astype(np.float32)).all())
        bf = quant.roundtrip(w, "bf16")
        self.assertTrue(((bf.view(np.uint32) & 0xFFFF) == 0).all())
        self.assertLess(np.abs(bf - w).max(), 2.0 ** -8 * np.abs(w).max())
        for grid, levels in (("int8", 255), ("int8_row", 255), ("int4_row", 15), ("q8_0", 255), ("q4_0", 16), ("nf4", 16)):
            q = quant.roundtrip(w, grid)
            self.assertEqual(q.shape, w.shape)
            self.assertLessEqual(len(np.unique(q[0, :32])), levels, grid)
        q = quant.roundtrip(w, "int8_row")
        step = np.abs(w).max(1, keepdims=True) / 127
        np.testing.assert_allclose(q, np.rint(w / step) * step, atol=1e-6)
        self.assertLess(np.abs(quant.roundtrip(w, "q8_0") - w).max(), np.abs(w).max() / 127 * 0.51)

    def test_q4_0_matches_the_ggml_reference(self):
        rng = np.random.default_rng(3)
        w = rng.standard_normal(64).astype(np.float32)
        want = np.empty_like(w)
        for i in range(2):
            x = w[i * 32:(i + 1) * 32]
            m = x[np.argmax(np.abs(x))]
            d = np.float32(np.float16(m / -8))  # ggml stores the scale as fp16
            want[i * 32:(i + 1) * 32] = (np.clip(np.floor(x / d + 8.5), 0, 15) - 8) * d
        np.testing.assert_allclose(quant.roundtrip(w.reshape(1, 64), "q4_0").ravel(), want, atol=1e-6)

    def test_error_report_and_fake_quantize(self):
        res = self.run_op("compress.quant_error", model=self.a, grids=["bf16", "int4_row"], per_tensor=True)
        self.assertLess(res["grids"]["bf16"]["rel_error"], 1e-2)
        self.assertGreater(res["grids"]["int4_row"]["rel_error"], res["grids"]["bf16"]["rel_error"])
        self.assertEqual(len(res["per_tensor"]), len(self.base_t))
        json.dumps(res)
        self.run_op("compress.quantize", model=self.a, grid="int4_row", kinds="q_proj", out=self.out())
        a, o = load(self.a), load(self.out())
        np.testing.assert_allclose(o[Q], quant.roundtrip(a[Q].astype(np.float32), "int4_row"), atol=1e-6)
        np.testing.assert_array_equal(o[DOWN], a[DOWN])
        with open_checkpoint(Path(self.out())) as ck:
            self.assertEqual(ck.tensors[Q].dtype, "F32")
        with self.assertRaises(ValueError):
            self.run_op("compress.quant_error", model=self.a, grids=["int3"])


class Registry(unittest.TestCase):
    def test_operations_are_registered_and_core_stays_numpy_only(self):
        import subprocess
        import sys
        code = ("import sys; from llmscan import ops; ops.load_all(); "
                "names={o.name for o in ops.all_operations()}; "
                "assert {'merge.ties','compress.lowrank','merge.behavior'} <= names, names; "
                "assert 'torch' not in sys.modules and 'transformers' not in sys.modules")
        subprocess.run([sys.executable, "-c", code], check=True)
        self.assertTrue(ops.get("merge.interaction").experimental)
        self.assertTrue(ops.get("merge.order_test").experimental)


if __name__ == "__main__":
    unittest.main()
