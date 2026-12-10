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


if __name__ == "__main__":
    unittest.main()
