import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

import test_patch_support  # noqa: F401
from helpers import gguf_float, tiny_llama, write_gguf, write_safetensors, write_sharded
from llmscan import ops, patch
from llmscan.checkpoint import open_checkpoint
from llmscan.patch import history, recipes

ROOT = Path(__file__).resolve().parent.parent
MLP = "model.layers.*.mlp.down_proj.weight"


def tree(path: Path) -> dict:
    path = Path(path)
    if path.is_file():
        return {path.name: path.read_bytes()}
    return {str(p.relative_to(path)): p.read_bytes() for p in sorted(path.rglob("*")) if p.is_file()}


def model_file(where: Path, name="m.safetensors", seed=0, **kw) -> Path:
    d = where
    write_safetensors(d / name, tiny_llama(np.random.default_rng(seed), **kw))
    return d / name


def model_dir(d: Path, name="model", seed=0) -> Path:
    t = list(tiny_llama(np.random.default_rng(seed)).items())
    write_sharded(d / name, [dict(t[: len(t) // 2]), dict(t[len(t) // 2:])])
    (d / name / "config.json").write_text('{"model_type": "llama"}')
    return d / name


class Case(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self._home = os.environ.get("LLMSCAN_HOME")
        os.environ["LLMSCAN_HOME"] = str(self.d / "home")
        self.addCleanup(lambda: os.environ.__setitem__("LLMSCAN_HOME", self._home))

    def scale(self, src, out, factor=1.5, pattern=MLP, **kw):
        return ops.run("patch.scale", {"model": str(src), "out": str(out), "pattern": pattern, "factor": factor, **kw})


class ApplyAndRollback(Case):
    def test_dry_run_writes_nothing_and_predicts_the_export(self):
        src = model_file(self.d)
        before = tree(self.d)
        dry = ops.run("patch.scale", {"model": str(src), "pattern": MLP, "factor": 1.5, "dry_run": True})
        self.assertEqual({k: v for k, v in tree(self.d).items() if not k.startswith("home")}, before)
        self.assertFalse((self.d / "home").exists())
        res = self.scale(src, self.d / "o.safetensors")
        self.assertEqual(dry["changed"], res["changed"])
        self.assertEqual(len(res["changed"]), 2)
        self.assertEqual(dry["summary"], res["summary"])
        m = patch.read_manifest(self.d / "o.safetensors")
        self.assertEqual(dry["tensors"], m["tensors"])
        self.assertTrue(dry["enough_space"])
        json.dumps(dry), json.dumps(res)

    def test_rollback_is_byte_identical_file(self):
        src = model_file(self.d)
        out = self.d / "o.safetensors"
        self.scale(src, out)
        self.assertNotEqual(out.read_bytes(), src.read_bytes())
        plan = ops.run("patch.rollback", {"export": str(out), "dry_run": True})
        self.assertEqual(plan["restores_tensors"], 2)
        r = ops.run("patch.rollback", {"export": str(out), "out": str(self.d / "back.safetensors")})
        self.assertEqual((self.d / "back.safetensors").read_bytes(), src.read_bytes())
        self.assertTrue(r["matches_manifest_source"])

    def test_rollback_is_byte_identical_sharded_directory(self):
        src = model_dir(self.d)
        before = tree(src)
        out = self.d / "export"
        res = self.scale(src, out)
        self.assertEqual(tree(src), before)
        self.assertTrue((out / "config.json").is_file())
        self.assertTrue((out / patch.MANIFEST).is_file() and (out / patch.UNDO).is_file())
        back = self.d / "back"
        ops.run("patch.rollback", {"export": str(out), "out": str(back)})
        self.assertEqual(tree(back), before)
        self.assertEqual(len(res["changed"]), 2)

    def test_half_precision_rollback(self):
        rng = np.random.default_rng(1)
        src = self.d / "h.safetensors"
        write_safetensors(src, {"model.layers.0.mlp.down_proj.weight": ("F16", rng.standard_normal((4, 4)).astype(np.float32)),
                                "model.layers.0.mlp.up_proj.weight": ("BF16", rng.standard_normal((4, 4)).astype(np.float32)),
                                "ids": ("I64", np.arange(5))})
        out = self.d / "o.safetensors"
        res = self.scale(src, out, pattern="*", factor=1.0001)
        self.assertNotIn("ids", res["changed"])
        ops.run("patch.rollback", {"export": str(out), "out": str(self.d / "b.safetensors")})
        self.assertEqual((self.d / "b.safetensors").read_bytes(), src.read_bytes())

    def test_noop_edit_is_reported_unchanged(self):
        src = model_file(self.d)
        res = self.scale(src, self.d / "o.safetensors", factor=1.0)
        self.assertEqual(res["changed"], [])
        d = ops.run("patch.diff", {"export": str(self.d / "o.safetensors")})
        self.assertEqual(d["summary"]["status"], {"identical": 21})

    def test_never_overwrites(self):
        src = model_file(self.d)
        other = model_file(self.d, "other.safetensors", seed=3)
        keep = other.read_bytes()
        for target in (src, other):
            with self.assertRaises(ops.OperationError):
                self.scale(src, target)
        link = self.d / "link.safetensors"
        link.symlink_to(src)
        with self.assertRaises(ops.OperationError):
            self.scale(src, link)
        d = model_dir(self.d)
        with self.assertRaises(ops.OperationError):
            self.scale(d, d / "inside")
        out = self.d / "o.safetensors"
        self.scale(src, out)
        for op, params in (("patch.rollback", {"export": str(out), "out": str(src)}),
                           ("patch.rollback", {"export": str(out), "out": str(out)}),
                           ("patch.create", {"source": str(src), "export": str(out), "out": str(other)}),
                           ("patch.recipe_save", {"export": str(out), "out": str(other)})):
            with self.assertRaises(ops.OperationError, msg=op):
                ops.run(op, params)
        self.assertEqual(other.read_bytes(), keep)
        self.assertFalse(any(p.name.endswith(".llmscan-job") for p in self.d.iterdir()))

    def test_rollback_refuses_a_tampered_export(self):
        src = model_file(self.d)
        out = self.d / "o.safetensors"
        self.scale(src, out)
        raw = bytearray(out.read_bytes())
        with open_checkpoint(out) as c:
            t = next(t for n, t in c.tensors.items() if "q_proj" in n)  # an unchanged tensor
        raw[t.start] ^= 0xFF
        out.write_bytes(raw)
        with self.assertRaisesRegex(ops.OperationError, "SHA-256"):
            ops.run("patch.rollback", {"export": str(out), "out": str(self.d / "b.safetensors")})
        self.assertFalse((self.d / "b.safetensors").exists())
        v = ops.run("patch.verify", {"export": str(out)})
        self.assertFalse(v["ok"])

    def test_without_undo_data(self):
        src = model_file(self.d)
        out = self.d / "o.safetensors"
        with patch.options(reversible=False):
            res = self.scale(src, out)
        self.assertIsNone(res["undo"])
        with self.assertRaisesRegex(ops.OperationError, "no undo data"):
            ops.run("patch.rollback", {"export": str(out), "out": str(self.d / "b.safetensors")})

    def test_cancel_leaves_no_output(self):
        src = model_file(self.d)
        job = ops.Job()
        job.progress = lambda f, m: job.cancel() if f > 0.3 else None
        with self.assertRaises(ops.Cancelled):
            ops.run("patch.scale", {"model": str(src), "out": str(self.d / "o.safetensors"), "pattern": "*", "factor": 2.0}, job)
        self.assertFalse((self.d / "o.safetensors").exists())
        listing = ops.run("patch.recover", {"path": str(self.d)})
        self.assertEqual([j["status"] for j in listing["jobs"]], ["interrupted"])
        ops.run("patch.recover", {"path": str(self.d), "action": "clean"})
        self.assertEqual(sorted(p.name for p in self.d.iterdir() if p.name != "home"), ["m.safetensors"])


class PatchFiles(Case):
    def test_two_way_patch_between_arbitrary_checkpoints(self):
        a = model_file(self.d, "a.safetensors", seed=0)
        b = model_file(self.d, "b.safetensors", seed=0)
        t = tiny_llama(np.random.default_rng(0))
        name = next(n for n in t if "q_proj" in n)
        t[name] = (t[name][0], t[name][1] + 1)
        t["extra.weight"] = ("F32", np.ones(3, np.float32))
        write_safetensors(b, t)
        p = self.d / "ab.llmscanpatch"
        dry = ops.run("patch.create", {"source": str(a), "export": str(b), "two_way": True, "dry_run": True})
        self.assertEqual(dry["tensors_stored"], 1)
        self.assertFalse(p.exists())
        made = ops.run("patch.create", {"source": str(a), "export": str(b), "out": str(p), "two_way": True})
        ops.run("patch.apply", {"model": str(a), "patch": str(p), "out": str(self.d / "b2.safetensors")})
        ops.run("patch.apply", {"model": str(b), "patch": str(p), "out": str(self.d / "a2.safetensors"), "side": "undo"})
        self.assertEqual((self.d / "b2.safetensors").read_bytes(), b.read_bytes())
        self.assertEqual((self.d / "a2.safetensors").read_bytes(), a.read_bytes())
        wrong = model_file(self.d, "c.safetensors", seed=9)
        with self.assertRaises(ops.OperationError):
            ops.run("patch.apply", {"model": str(wrong), "patch": str(p), "out": str(self.d / "x.safetensors")})
        self.assertFalse((self.d / "x.safetensors").exists())

    def test_one_way_patch_has_no_redo(self):
        a, b = model_file(self.d, "a.safetensors", seed=0), model_file(self.d, "b.safetensors", seed=1)
        p = self.d / "p.bin"
        ops.run("patch.create", {"source": str(a), "export": str(b), "out": str(p)})
        with self.assertRaisesRegex(ops.OperationError, "no redo side"):
            ops.run("patch.apply", {"model": str(a), "patch": str(p), "out": str(self.d / "x.safetensors")})

    def test_damaged_patch_file(self):
        a, b = model_file(self.d, "a.safetensors", seed=0), model_file(self.d, "b.safetensors", seed=1)
        p = self.d / "p.bin"
        ops.run("patch.create", {"source": str(a), "export": str(b), "out": str(p)})
        p.write_bytes(p.read_bytes()[:-9])
        with self.assertRaises(ops.OperationError):
            ops.run("patch.apply", {"model": str(b), "patch": str(p), "out": str(self.d / "x.safetensors"), "side": "undo"})

    def test_gguf_patch_round_trip(self):
        rng = np.random.default_rng(0)
        w = {n: rng.standard_normal((4, 4)).astype(np.float32) for n in ("blk.0.attn_q.weight", "blk.0.ffn_down.weight")}
        a, b = self.d / "a.gguf", self.d / "b.gguf"
        write_gguf(a, {n: gguf_float("F32", v) for n, v in w.items()}, [("general.architecture", 8, "llama")])
        w["blk.0.ffn_down.weight"] = w["blk.0.ffn_down.weight"] * 2
        write_gguf(b, {n: gguf_float("F32", v) for n, v in w.items()}, [("general.architecture", 8, "llama")])
        p = self.d / "p.bin"
        made = ops.run("patch.create", {"source": str(a), "export": str(b), "out": str(p), "two_way": True})
        self.assertEqual(made["tensors_stored"], 1)
        ops.run("patch.apply", {"model": str(a), "patch": str(p), "out": str(self.d / "b2.gguf")})
        ops.run("patch.apply", {"model": str(b), "patch": str(p), "out": str(self.d / "a2.gguf"), "side": "undo"})
        self.assertEqual((self.d / "b2.gguf").read_bytes(), b.read_bytes())
        self.assertEqual((self.d / "a2.gguf").read_bytes(), a.read_bytes())
        d = ops.run("patch.diff", {"export": str(b), "source": str(a)})
        self.assertEqual(d["summary"]["status"], {"identical": 1, "changed": 1})
        self.scale(a, self.d / "o.gguf", pattern="*ffn_down*", factor=2.0)  # GGUF edits go through the streaming writer
        self.assertEqual((self.d / "o.gguf").read_bytes(), b.read_bytes())
        ops.run("patch.rollback", {"export": str(self.d / "o.gguf"), "out": str(self.d / "r.gguf")})
        self.assertEqual((self.d / "r.gguf").read_bytes(), a.read_bytes())


class Reports(Case):
    def test_diff_reports_and_manifest_agreement(self):
        src = model_file(self.d)
        out = self.d / "o.safetensors"
        self.scale(src, out, factor=2.0)
        d = ops.run("patch.diff", {"export": str(out), "report": str(self.d / "r.json")})
        self.assertEqual(d["summary"]["status"]["changed"], 2)
        self.assertTrue(d["manifest"]["agrees"])
        full = json.loads((self.d / "r.json").read_text())
        row = full["tensors"][0]
        with open_checkpoint(src) as a, open_checkpoint(out) as b:
            x, y = a.to_float64(row["name"]), b.to_float64(row["name"])
        self.assertAlmostEqual(row["max_abs_change"], float(np.abs(y - x).max()), places=6)
        self.assertAlmostEqual(row["l2_change"], float(np.linalg.norm(y - x)), places=4)
        self.assertAlmostEqual(row["relative_change"], 1.0, places=5)
        self.assertEqual(row["elements_changed"], int((x != y).sum()))
        ops.run("patch.diff", {"export": str(out), "source": str(src), "report": str(self.d / "r.csv")})
        with open(self.d / "r.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual({r["name"] for r in rows}, {r["name"] for r in full["tensors"]})
        with self.assertRaises(ops.OperationError):
            ops.run("patch.diff", {"export": str(out), "report": str(self.d / "r.json")})

    def test_verify_detects_each_kind_of_damage(self):
        src = model_dir(self.d)
        out = self.d / "export"
        self.scale(src, out)
        self.assertTrue(ops.run("patch.verify", {"export": str(out), "source": "auto", "tensors": True})["ok"])
        (out / "config.json").write_text("{}")
        v = ops.run("patch.verify", {"export": str(out)})
        self.assertFalse(v["ok"])
        self.assertIn("config.json", json.dumps(v))
        shutil.rmtree(out)
        self.scale(src, out)
        undo = out / patch.UNDO
        undo.write_bytes(undo.read_bytes()[:-1] + b"x")
        self.assertFalse(ops.run("patch.verify", {"export": str(out)})["ok"])
        with self.assertRaises(ops.OperationError):
            ops.run("patch.verify", {"export": str(src)})  # no manifest

    def test_validate(self):
        src = model_file(self.d)
        out = self.d / "o.safetensors"
        self.scale(src, out)
        v = ops.run("patch.validate", {"export": str(out), "deep": True})
        self.assertTrue(v["ok"], v)
        bad = self.d / "nan.safetensors"
        self.scale(src, bad, factor=float("inf"))
        v = ops.run("patch.validate", {"export": str(bad)})
        self.assertFalse(v["ok"])
        self.assertIn("finite", json.dumps(v))
        trunc = self.d / "t.safetensors"
        trunc.write_bytes(src.read_bytes()[:-10])
        self.assertFalse(ops.run("patch.validate", {"export": str(trunc)})["ok"])

    def test_hash(self):
        a = model_file(self.d, "a.safetensors")
        b = model_file(self.d, "b.safetensors")
        c = model_file(self.d, "c.safetensors", seed=5)
        ha, hb, hc = (ops.run("patch.hash", {"model": str(p), "tensors": True}) for p in (a, b, c))
        self.assertEqual(ha["files"]["a.safetensors"], patch.sha256(a))
        self.assertEqual(ha["tensor_content_sha256"], hb["tensor_content_sha256"])
        self.assertNotEqual(ha["tensor_content_sha256"], hc["tensor_content_sha256"])
        self.assertEqual(ha["structure_sha256"], hc["structure_sha256"])


class Recipes(Case):
    def test_save_and_apply_to_compatible_model(self):
        src = model_file(self.d)
        out = self.d / "o.safetensors"
        self.scale(src, out, factor=1.25)
        rp = self.d / "recipe.json"
        saved = ops.run("patch.recipe_save", {"export": str(out), "out": str(rp)})
        self.assertEqual(saved["operations"], ["patch.scale"])
        recipe = json.loads(rp.read_text())
        self.assertNotIn(str(self.d), json.dumps(recipe["steps"]))  # no machine paths in the steps
        again = self.d / "again.safetensors"
        ops.run("patch.recipe_apply", {"recipe": str(rp), "model": str(src), "out": str(again)})
        self.assertEqual(again.read_bytes(), out.read_bytes())
        other = model_file(self.d, "other.safetensors", seed=7)
        res = ops.run("patch.recipe_apply", {"recipe": str(rp), "model": str(other), "out": str(self.d / "o2.safetensors")})
        with open_checkpoint(other) as a, open_checkpoint(self.d / "o2.safetensors") as b:
            n = res["changed"][0]
            np.testing.assert_array_equal(b.to_float32(n), a.to_float32(n) * np.float32(1.25))
        dry = ops.run("patch.recipe_apply", {"recipe": str(rp), "model": str(other), "dry_run": True})
        self.assertEqual(dry["first_step"]["changed"], res["changed"])

    def test_incompatible_model_is_refused(self):
        src = model_file(self.d)
        out = self.d / "o.safetensors"
        self.scale(src, out)
        rp = self.d / "recipe.json"
        ops.run("patch.recipe_save", {"export": str(out), "out": str(rp)})
        wide = model_file(self.d, "wide.safetensors", d=16, ff=32)
        deep = model_file(self.d, "deep.safetensors", layers=3)
        shallow = model_file(self.d, "shallow.safetensors", layers=1)
        for m, text in ((wide, "another shape"), (shallow, "missing"), (deep, "strict=false")):
            self.assertFalse(ops.run("patch.recipe_check", {"recipe": str(rp), "model": str(m)})["compatible"])
            with self.assertRaisesRegex(ops.OperationError, "not compatible.*" + text):
                ops.run("patch.recipe_apply", {"recipe": str(rp), "model": str(m), "out": str(self.d / "x.safetensors")})
            self.assertFalse((self.d / "x.safetensors").exists())
        res = ops.run("patch.recipe_apply", {"recipe": str(rp), "model": str(deep), "out": str(self.d / "x.safetensors"), "strict": False})
        self.assertEqual(len(res["changed"]), 3)
        (self.d / "bad.json").write_text('{"steps": []}')
        with self.assertRaises(ops.OperationError):
            ops.run("patch.recipe_apply", {"recipe": str(self.d / "bad.json"), "model": str(src), "out": str(self.d / "y.safetensors")})

    def test_chained_exports_become_a_multi_step_recipe(self):
        src = model_file(self.d)
        one, two = self.d / "one.safetensors", self.d / "two.safetensors"
        self.scale(src, one, factor=1.5)
        ops.run("testpatch.add", {"model": str(one), "out": str(two), "pattern": "*q_proj*", "value": 0.5})
        rp = self.d / "recipe.json"
        saved = ops.run("patch.recipe_save", {"export": str(two), "out": str(rp)})
        self.assertEqual(saved["operations"], ["patch.scale", "testpatch.add"])
        again = self.d / "again.safetensors"
        res = ops.run("patch.recipe_apply", {"recipe": str(rp), "model": str(src), "out": str(again)})
        self.assertEqual(again.read_bytes(), two.read_bytes())
        self.assertEqual(len(res["changed"]), 4)
        ops.run("patch.rollback", {"export": str(again), "out": str(self.d / "back.safetensors")})
        self.assertEqual((self.d / "back.safetensors").read_bytes(), src.read_bytes())  # straight back to the original
        self.assertEqual(sorted(p.name for p in self.d.iterdir() if "llmscan-job" in p.name), [])
        self.assertEqual(recipes.from_export(again)["steps"], json.loads(rp.read_text())["steps"])

    def test_export_without_replayable_recipe(self):
        src = model_file(self.d)
        patch.apply_edit(src, self.d / "o.safetensors", lambda n, t, c: c.to_float32(n) * 2 if "q_proj" in n else None, {"note": "ad hoc"})
        with self.assertRaisesRegex(ops.OperationError, "replayable"):
            ops.run("patch.recipe_save", {"export": str(self.d / "o.safetensors"), "out": str(self.d / "r.json")})


class History(Case):
    def test_modifications_experiments_and_lineage(self):
        src = model_file(self.d)
        one, two = self.d / "one.safetensors", self.d / "two.safetensors"
        self.scale(src, one)
        ops.run("testpatch.add", {"model": str(one), "out": str(two), "pattern": "*q_proj*"})
        rec = ops.run("history.record", {"name": "ppl", "model": str(two), "params": {"data": "wikitext"}, "results": {"ppl": 12.5},
                                         "tags": ["eval"]})
        ops.run("history.record", {"name": "unrelated", "dry_run": True})
        listed = ops.run("history.list", {})["events"]
        self.assertEqual([e["kind"] for e in listed], ["experiment", "modification", "modification"])
        self.assertEqual(ops.run("history.show", {"id": rec["id"][:-2]})["results"], {"ppl": 12.5})
        self.assertEqual(len(ops.run("history.list", {"model": str(one)})["events"]), 2)
        self.assertEqual(len(ops.run("history.list", {"kind": "experiment"})["events"]), 1)
        lin = ops.run("history.lineage", {"model": str(two)})
        self.assertEqual([s["op"] for s in lin["steps"]], ["patch.scale", "testpatch.add"])
        self.assertEqual([e["name"] for e in lin["experiments"][lin["model_id"]]], ["ppl"])
        store = history.store_path()
        self.assertEqual(store.parent, self.d / "home")
        if os.name == "posix":
            self.assertEqual(store.stat().st_mode & 0o077, 0)
        os.environ["LLMSCAN_HOME"] = str(self.d / "empty")  # another machine: the manifests still tell the story
        lin = ops.run("history.lineage", {"model": str(two)})
        self.assertEqual([s["recipe"]["op"] for s in lin["manifest_steps"]], ["patch.scale", "testpatch.add"])

    def test_history_can_be_disabled(self):
        src = model_file(self.d)
        os.environ["LLMSCAN_HISTORY"] = "off"
        try:
            res = self.scale(src, self.d / "o.safetensors")
        finally:
            del os.environ["LLMSCAN_HISTORY"]
        self.assertIsNone(res.get("history_id"))
        self.assertFalse(history.store_path().exists())


CHILD = """
import sys
sys.path[:0] = {paths!r}
import test_patch_support
from llmscan import ops
ops.run("testpatch.slow", {params!r})
"""


class KilledProcess(Case):
    """A real child process is killed with SIGKILL (TerminateProcess on Windows) while it writes."""

    def start(self, params):
        code = CHILD.format(paths=[str(ROOT / "src"), str(ROOT / "tests")], params=params)
        env = {**os.environ, "LLMSCAN_HOME": str(self.d / "home")}
        return subprocess.Popen([sys.executable, "-c", code], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    def kill_after(self, proc, log: Path, count: int):
        deadline = time.time() + 60
        while time.time() < deadline:
            if log.exists() and len(log.read_text().splitlines()) >= count:
                break
            if proc.poll() is not None:
                self.fail("child ended early: " + proc.stderr.read().decode())
            time.sleep(0.01)
        else:
            proc.kill()
            self.fail("child made no progress")
        if os.name == "posix":
            os.kill(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
        proc.wait()
        proc.stderr.close()
        if os.name == "posix":
            self.assertEqual(proc.returncode, -signal.SIGKILL)

    def interrupted(self, src, out):
        log = self.d / "log.txt"
        params = {"model": str(src), "out": str(out), "pattern": "*", "factor": 2.0, "delay": 0.15, "log": str(log)}
        proc = self.start(params)
        self.kill_after(proc, log, 6)
        return params, log

    def test_kill_then_resume_reuses_finished_tensors(self):
        src = model_file(self.d)
        before = src.read_bytes()
        out = self.d / "o.safetensors"
        params, log = self.interrupted(src, out)
        self.assertFalse(out.exists())
        self.assertFalse(patch.manifest_path(out).exists())
        self.assertEqual(src.read_bytes(), before)
        jobs = ops.run("patch.recover", {"path": str(self.d)})["jobs"]
        self.assertEqual(len(jobs), 1)
        self.assertEqual((jobs[0]["status"], jobs[0]["resumable"], jobs[0]["operation"]), ("interrupted", True, "testpatch.slow"))
        finished = jobs[0]["tensors_finished"]
        self.assertGreaterEqual(finished, 5)
        first_run = log.read_text().splitlines()
        res = ops.run("patch.recover", {"path": str(out), "action": "resume"})["jobs"][0]
        self.assertEqual(res["status"], "resumed")
        self.assertEqual(res["result"]["resumed_tensors"], finished)
        second_run = log.read_text().splitlines()[len(first_run):]
        self.assertEqual(set(second_run) & set(first_run[:finished]), set())  # nothing finished was recomputed
        clean = self.d / "clean.safetensors"
        ops.run("testpatch.slow", {**params, "out": str(clean), "delay": 0.0, "log": None})
        self.assertEqual(out.read_bytes(), clean.read_bytes())
        self.assertTrue(ops.run("patch.verify", {"export": str(out), "source": "auto"})["ok"])
        ops.run("patch.rollback", {"export": str(out), "out": str(self.d / "back.safetensors")})
        self.assertEqual((self.d / "back.safetensors").read_bytes(), before)
        self.assertEqual(ops.run("patch.recover", {"path": str(self.d)})["jobs"], [])
        self.assertFalse(any(p.name.endswith(".llmscan-job") for p in self.d.iterdir()))

    def test_kill_then_clean_removes_only_the_job(self):
        src = model_dir(self.d)
        before = tree(src)
        out = self.d / "export"
        self.interrupted(src, out)
        self.assertFalse(out.exists())
        cwd = os.getcwd()
        os.chdir(self.d)
        try:
            self.assertEqual(len(ops.run("patch.recover", {"path": "."})["jobs"]), 1)
            res = ops.run("patch.recover", {"path": ".", "action": "clean"})
        finally:
            os.chdir(cwd)
        self.assertEqual([j["status"] for j in res["jobs"]], ["cleaned"])
        self.assertEqual(sorted(p.name for p in self.d.iterdir() if p.name not in ("home", "log.txt")), ["model"])
        self.assertEqual(tree(src), before)

    def test_running_job_is_not_touched_and_blocks_a_second_writer(self):
        src = model_file(self.d)
        out = self.d / "o.safetensors"
        log = self.d / "log.txt"
        params = {"model": str(src), "out": str(out), "pattern": "*", "factor": 2.0, "delay": 0.2, "log": str(log)}
        proc = self.start(params)
        try:
            while not log.exists():
                self.assertIsNone(proc.poll())
                time.sleep(0.01)
            for action in ("list", "clean", "resume"):
                jobs = ops.run("patch.recover", {"path": str(self.d), "action": action})["jobs"]
                self.assertEqual([j["status"] for j in jobs], ["running"])
            with self.assertRaisesRegex(ops.OperationError, "another llmscan process"):
                ops.run("testpatch.slow", {**params, "delay": 0.0})
        finally:
            proc.kill()
            proc.wait()
            proc.stderr.close()

    def test_changed_source_invalidates_the_cache(self):
        src = model_file(self.d)
        out = self.d / "o.safetensors"
        params, _ = self.interrupted(src, out)
        model_file(self.d, seed=4)  # the source is replaced after the kill
        res = ops.run("testpatch.slow", {**params, "delay": 0.0, "log": None})
        self.assertEqual(res["resumed_tensors"], 0)
        with open_checkpoint(src) as a, open_checkpoint(out) as b:
            n = next(iter(a.tensors))
            np.testing.assert_array_equal(b.to_float32(n), a.to_float32(n) * 2)


if __name__ == "__main__":
    unittest.main()
