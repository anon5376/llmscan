"""Review regressions: what an operation declares must match what it needs."""

import unittest

from llmscan import ops


class DeclaredRequirements(unittest.TestCase):
    def test_operations_that_always_run_a_model_declare_torch(self):
        ops.load_all()
        by_name = {o.name: o for o in ops.all_operations()}
        for name in ("watermark.blind_stat_capability", "watermark.collusion.capability", "watermark.blind_attractor",
                     "watermark.theory_leak", "watermark.theory_symmetries"):
            self.assertIn("torch", by_name[name].requires, name)


class BlindStatLimitations(unittest.TestCase):
    def test_known_quantize_and_prune_false_positives_are_stated_with_the_verdict(self):
        from llmscan.watermark.blind_stat import detect
        text = " ".join(detect.ALTERNATIVES)
        for word in ("compress.quantize", "compress.prune", "false positives"):
            self.assertIn(word, text)



class TorchOnlyBehindRuntime(unittest.TestCase):
    # stand-alone research scripts, not imported by the package; left as they are and listed in docs/REVIEW.md
    LEFT = {"watermark/blind_func/experiments/" + n for n in ("evalu.py", "exp_fp.py", "exp_noise.py", "exp_removal.py", "exp_station.py")}

    def test_no_module_outside_runtime_imports_torch_or_transformers(self):
        import ast
        from pathlib import Path
        import llmscan
        root = Path(llmscan.__file__).parent
        found = set()
        for path in root.rglob("*.py"):
            rel = path.relative_to(root).as_posix()
            if rel.startswith("runtime/"):
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
                if any(n.split(".")[0] in ("torch", "transformers") for n in names):
                    found.add(rel)
        self.assertEqual(found, self.LEFT)


if __name__ == "__main__":
    unittest.main()
