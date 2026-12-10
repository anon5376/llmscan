import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from helpers import tiny_llama, write_safetensors
from llmscan import ops

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "plugin"


class PluginCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.addCleanup(ops.reset)
        self.addCleanup(lambda: [sys.modules.pop(m, None) for m in list(sys.modules) if m.startswith(("plug_", "llmscan_example"))])

    def load(self, modules: str, *paths: Path):
        for path in paths:
            sys.path.insert(0, str(path))
            self.addCleanup(sys.path.remove, str(path))
        patcher = mock.patch.dict(os.environ, {"LLMSCAN_PLUGINS": modules})
        patcher.start()
        self.addCleanup(patcher.stop)
        ops.reset()

    def module(self, name: str, body: str) -> None:
        (self.tmp / f"{name}.py").write_text(textwrap.dedent(body))


class Plugins(PluginCase):
    def test_example_plugin_registers_and_runs(self):
        self.load("llmscan_example_plugin.operations", EXAMPLE)
        op = ops.get("example.row-norms")
        self.assertEqual(op.origin, "plugin:llmscan_example_plugin.operations")
        self.assertTrue(op.experimental)
        tensors = tiny_llama(np.random.default_rng(0))
        write_safetensors(self.tmp / "m.safetensors", tensors)
        name = next(n for n in tensors if n.endswith("q_proj.weight"))
        result = ops.run("example.row-norms", {"model": str(self.tmp / "m.safetensors"), "name": name, "top": 2})
        norms = np.linalg.norm(np.asarray(tensors[name][1], dtype=np.float64), axis=1)
        self.assertEqual(result["rows"][0]["row"], int(np.argmax(norms)))
        self.assertAlmostEqual(result["rows"][0]["l2_norm"], float(norms.max()), places=6)
        self.assertEqual(ops.get("inspect.summary").origin, "builtin")

    def test_example_declares_the_entry_point_the_loader_reads(self):
        import tomllib

        project = tomllib.loads((EXAMPLE / "pyproject.toml").read_text())["project"]
        self.assertEqual(project["entry-points"][ops.PLUGIN_GROUP], {"example": "llmscan_example_plugin.operations"})

    def test_entry_points_are_loaded_as_modules_and_callables(self):
        self.module("plug_mod", """
            from llmscan import ops
            @ops.operation("plugmod.hello", "Say hello.")
            def hello(job, p):
                return "hello"
        """)
        self.module("plug_call", """
            from llmscan import ops
            def register():
                ops.operation("plugcall.hello", "Say hello.")(lambda job, p: "called")
        """)
        self.load("", self.tmp)
        from importlib.metadata import EntryPoint

        found = [EntryPoint("a", "plug_mod", ops.PLUGIN_GROUP), EntryPoint("b", "plug_call:register", ops.PLUGIN_GROUP),
                 EntryPoint("c", "plug_missing", ops.PLUGIN_GROUP)]
        with mock.patch("importlib.metadata.entry_points", lambda **kw: found if kw.get("group") == ops.PLUGIN_GROUP else []):
            ops.reset()
            self.assertEqual(ops.run("plugmod.hello"), "hello")
            self.assertEqual(ops.run("plugcall.hello"), "called")
            self.assertEqual(ops.get("plugmod.hello").origin, "plugin:a")
            self.assertTrue(any("plug_missing" in why or "c" in key for key, why in ops.unavailable().items()))

    def test_broken_plugin_is_isolated_and_rolled_back(self):
        self.module("plug_broken", """
            from llmscan import ops
            @ops.operation("plugbroken.first", "Registered before the failure.")
            def first(job, p):
                return 1
            raise RuntimeError("boom")
        """)
        self.load("plug_broken", self.tmp)
        names = [op.name for op in ops.all_operations()]
        self.assertIn("inspect.summary", names)
        self.assertNotIn("plugbroken.first", names)
        self.assertTrue(any("boom" in why for why in ops.unavailable().values()))

    def test_plugin_cannot_replace_a_builtin_operation(self):
        self.module("plug_shadow", """
            from llmscan import ops
            @ops.operation("inspect.summary", "Not the real one.")
            def summary(job, p):
                return "shadowed"
        """)
        self.load("plug_shadow", self.tmp)
        self.assertEqual(ops.get("inspect.summary").origin, "builtin")
        self.assertNotEqual(ops.get("inspect.summary").summary, "Not the real one.")
        self.assertTrue(any("inspect.summary" in why for why in ops.unavailable().values()))

    def test_plugin_operation_is_a_cli_command_and_a_job(self):
        write_safetensors(self.tmp / "m.safetensors", tiny_llama(np.random.default_rng(0)))
        env = {**os.environ, "LLMSCAN_PLUGINS": "llmscan_example_plugin.operations", "LLMSCAN_JOBS_DIR": str(self.tmp / "jobs"),
               "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(EXAMPLE)])}
        run = lambda *args: subprocess.run([sys.executable, "-m", "llmscan", *args], capture_output=True, text=True,
                                           env=env, timeout=120)
        self.assertIn("example.row-norms", run("plugins").stdout)
        self.assertIn("--top", run("example", "row-norms", "--help").stdout)
        out = run("example", "row-norms", str(self.tmp / "m.safetensors"), "--name", "model.layers.0.self_attn.q_proj.weight",
                  "--top", "1", "--json", "--job")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn('"l2_norm"', out.stdout)


class Registry(unittest.TestCase):
    def test_existing_decorator_forms_still_work_and_new_fields_default(self):
        self.addCleanup(ops.reset)
        ops.operation("compat.plain", "Plain.", [ops.Param("x", "int", default=1)])(lambda job, p: p["x"])
        ops.operation("compat.flags", "Flags.", (), writes=True, experimental=True, requires=("torch",))(lambda job, p: 0)
        self.assertEqual(ops.run("compat.plain", {"x": 2}), 2)
        plain, flags = ops.get("compat.plain"), ops.get("compat.flags")
        self.assertEqual((plain.estimate, plain.formats, plain.resumable), (None, (), False))
        self.assertEqual((flags.writes, flags.experimental, flags.requires), (True, True, ("torch",)))
        described = plain.describe()
        for key in ("name", "group", "summary", "writes", "experimental", "requires", "params"):
            self.assertIn(key, described)
        self.assertEqual(ops.Operation("a.b", "s", (), lambda j, p: 0).name, "a.b")
        with self.assertRaises(TypeError):
            ops.operation("compat.bad", "Bad.", (), no_such_flag=True)(lambda job, p: 0)

    def test_estimate_merges_declared_values_with_machine_state(self):
        self.addCleanup(ops.reset)
        ops.operation("compat.est", "Estimate.", [ops.Param("n", "int", default=1)],
                      estimate=lambda p: {"peak_memory_bytes": p["n"] << 40, "seconds": 2.0})(lambda job, p: 0)
        est = ops.estimate("compat.est", {"n": 1024})
        self.assertEqual((est["peak_memory_bytes"], est["seconds"], est["declared"]), (1024 << 40, 2.0, True))
        self.assertIs(est["fits_memory"], False)
        self.assertIs(ops.estimate("compat.plain2", {}) if False else ops.estimate("inspect.summary", {"model": "x"})["declared"], True)

    def test_unknown_operation_suggests(self):
        with self.assertRaisesRegex(ops.OperationError, "inspect.summary"):
            ops.get("inspect.sumary")


class Docs(unittest.TestCase):
    def test_reference_docs_match_the_registry(self):
        from llmscan.ops import docs

        ops.reset()
        with mock.patch.dict(os.environ, {"LLMSCAN_PLUGINS": ""}):
            ops.reset()
            self.addCleanup(ops.reset)
            self.assertEqual(docs.write(ROOT / "docs", check=True), [], "run `llmscan docs` and commit the result")
            text = docs.generate()
        for op in ops.all_operations():
            if op.origin == "builtin":
                self.assertIn(f"### `{op.name}`", text["API.md"])
                self.assertIn(f"`llmscan {op.group} {op.verb}`", text["CLI.md"])
                for p in op.params:
                    self.assertIn(f"`{p.name}`", text["API.md"])


if __name__ == "__main__":
    unittest.main()
