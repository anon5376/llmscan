import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from helpers import write_safetensors
from llmscan import cli, ops


class Registry(unittest.TestCase):
    def test_validate_coerces_defaults_and_rejects(self):
        op = ops.Operation("t.x", "", (ops.Param("n", "int", minimum=1), ops.Param("m", "path", required=True)), lambda j, p: p)
        self.assertEqual(op.validate({"n": "3", "m": "a"}), {"n": 3, "m": "a"})
        self.assertEqual(op.validate({"m": "a"}), {"n": None, "m": "a"})
        for bad in ({"n": 0, "m": "a"}, {"n": "x", "m": "a"}, {}, {"m": "a", "z": 1}, {"n": 1.5, "m": "a"}):
            with self.assertRaises(ops.OperationError):
                op.validate(bad)

    def test_cancelled_job_stops_at_next_report(self):
        job = ops.Job()
        job.cancel()
        with self.assertRaises(ops.Cancelled):
            job.report(0.5)

    def test_unknown_operation(self):
        with self.assertRaises(ops.OperationError):
            ops.run("no.such")


class InspectThroughApiAndCli(unittest.TestCase):
    def test_same_result(self):
        with tempfile.TemporaryDirectory() as d:
            model = Path(d) / "m.safetensors"
            write_safetensors(model, {"a.weight": ("F32", np.ones((2, 3), np.float32))})
            api = ops.run("inspect.summary", {"model": str(model)})
            self.assertEqual((api["tensors"], api["parameters"], api["dtypes"]), (1, 6, {"F32": 1}))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(cli.main(["run", "inspect.summary", f"model={model}"]), 0)
            self.assertEqual(json.loads(out.getvalue()), json.loads(json.dumps(api)))

    def test_cli_reports_bad_input(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(cli.main(["run", "inspect.summary", "model=/no/such/model"]), 1)
            self.assertEqual(cli.main(["frobnicate"]), 2)


if __name__ == "__main__":
    unittest.main()
