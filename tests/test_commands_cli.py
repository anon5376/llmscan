import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from helpers import tiny_llama, write_safetensors
from llmscan import jobs

TESTS = Path(__file__).resolve().parent
SRC = TESTS.parent / "src"


def settle(root) -> None:
    """Wait for the workers of every job under `root` to exit, so the directory can be removed."""
    deadline = time.time() + 30
    for state in Path(root).glob("*/state.json"):
        pid = (jobs.read_json(state) or {}).get("pid")
        while jobs.pid_alive(pid) and time.time() < deadline:
            time.sleep(0.02)


class CliCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.addCleanup(settle, self.tmp / "jobs")
        self.env = {**os.environ, "LLMSCAN_PLUGINS": "jobs_fixture_ops", "LLMSCAN_JOBS_DIR": str(self.tmp / "jobs"),
                    "PYTHONPATH": os.pathsep.join([str(SRC), str(TESTS)])}
        self.env.pop("LLMSCAN_TRACEBACK", None)
        self.model = self.tmp / "m.safetensors"
        write_safetensors(self.model, tiny_llama(np.random.default_rng(0)))

    def cli(self, *args, **kwargs):
        return subprocess.run([sys.executable, "-m", "llmscan", *map(str, args)], capture_output=True, text=True,
                              env=self.env, timeout=120, cwd=self.tmp, **kwargs)


class Generated(CliCase):
    def test_group_verb_flags_positional_and_key_value_agree(self):
        results = [json.loads(self.cli(*args).stdout) for args in (
            ("inspect", "summary", "--model", self.model, "--json"),
            ("inspect", "summary", self.model, "--json"),
            ("inspect", "summary", f"model={self.model}", "--json"),
            ("inspect.summary", self.model, "--json"),
            ("run", "inspect.summary", f"model={self.model}"),
            ("run", "inspect.summary", "--model", self.model),
        )]
        self.assertTrue(all(r == results[0] for r in results))
        self.assertEqual(results[0]["tensors"], len(tiny_llama(np.random.default_rng(0))))

    def test_text_output_and_result_file(self):
        out = self.cli("inspect", "summary", self.model, "--result-file", "r.json")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("tensors:", out.stdout)
        self.assertEqual(json.loads((self.tmp / "r.json").read_text())["tensors"], json.loads(
            self.cli("inspect", "summary", self.model, "--json").stdout)["tensors"])

    def test_help_is_generated_from_the_registry(self):
        top = self.cli("help")
        self.assertEqual(top.returncode, 0)
        for word in ("inspect", "testjobs", "jobs", "replay", "exit status"):
            self.assertIn(word, top.stdout)
        group = self.cli("testjobs")
        self.assertIn("slow", group.stdout)
        self.assertIn("Report progress slowly.", group.stdout)
        op = self.cli("testjobs", "slow", "--help")
        self.assertEqual(op.returncode, 0)
        for word in ("--steps", "--delay", "--json", "--dry-run", "--estimate", "default: 5"):
            self.assertIn(word, op.stdout)
        self.assertEqual(self.cli("help", "testjobs", "slow").stdout, op.stdout)

    def test_ops_lists_and_describes(self):
        listing = self.cli("ops")
        self.assertIn("inspect.summary", listing.stdout)
        described = json.loads(self.cli("ops", "testjobs.write").stdout)
        self.assertTrue(described["writes"])
        self.assertEqual([p["name"] for p in described["params"]], ["output", "text", "dry_run", "json"])
        everything = json.loads(self.cli("ops", "--json").stdout)
        self.assertIn("inspect.stats", [o["name"] for o in everything["operations"]])

    def test_exit_codes(self):
        cases = [
            (("inspect", "summary", self.model), 0),
            (("inspect", "summary", self.tmp / "missing.safetensors"), 1),
            (("testjobs", "fail"), 1),
            (("testjobs", "slow", "--steps", "0"), 1),
            (("frobnicate",), 2),
            (("inspect", "summry", self.model), 2),
            (("testjobs", "slow", "--nope", "1"), 2),
            (("testjobs", "slow", "--steps", "many"), 1),
            (("run",), 2),
            (("testjobs", "needs"), 3),
            (("testjobs", "bug"), 4),
        ]
        for args, code in cases:
            out = self.cli(*args)
            self.assertEqual(out.returncode, code, (args, out.stderr))
            if code:
                self.assertTrue(out.stderr.strip(), args)
                self.assertEqual(out.stdout, "", args)
        self.assertIn("did you mean summary", self.cli("inspect", "summry", "x").stderr)
        self.assertNotIn("Traceback", self.cli("testjobs", "bug").stderr)
        self.assertIn("Traceback", self.cli("testjobs", "bug", "--traceback").stderr)

    def test_progress_goes_to_stderr_and_quiet_silences_it(self):
        out = self.cli("testjobs", "slow", "--steps", "3", "--json")
        self.assertEqual(json.loads(out.stdout), {"steps": 3})
        self.assertIn("step 3", out.stderr)
        self.assertEqual(self.cli("testjobs", "slow", "--steps", "3", "--quiet").stderr, "")

    def test_dry_run_of_a_writing_operation_writes_nothing(self):
        target = self.tmp / "out.txt"
        out = self.cli("testjobs", "write", "--output", target, "--dry-run", "--cli-json")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertFalse(json.loads(out.stdout)["written"])
        self.assertFalse(target.exists())
        self.assertFalse((self.tmp / "jobs").exists())  # a preview is not a job
        plan = json.loads(self.cli("testjobs", "slow", "--steps", "2", "--dry-run", "--json").stdout)
        self.assertEqual((plan["dry_run"], plan["params"]["steps"]), (True, 2))

    def test_parameter_named_like_a_general_flag_keeps_its_flag(self):
        target = self.tmp / "out.txt"
        out = self.cli("testjobs", "write", "--output", target, "--json", "custom", "--cli-json", "--no-job")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(json.loads(out.stdout)["json"], "custom")

    def test_estimate(self):
        estimate = json.loads(self.cli("inspect", "stats", self.model, "--estimate", "--json").stdout)
        self.assertEqual(estimate["input_bytes"], self.model.stat().st_size)
        self.assertGreater(estimate["peak_memory_bytes"], 0)
        self.assertIn("fits_memory", estimate)

    def test_params_file_and_flag_override(self):
        (self.tmp / "p.json").write_text(json.dumps({"steps": 2, "delay": 0}))
        self.assertEqual(json.loads(self.cli("testjobs", "slow", "--params", "p.json", "--json").stdout), {"steps": 2})
        self.assertEqual(json.loads(self.cli("testjobs", "slow", "--params", "p.json", "--steps", "4", "--json").stdout),
                         {"steps": 4})

    def test_legacy_scan_is_untouched(self):
        self.assertEqual(self.cli().returncode, 2)
        usage = self.cli("--help")
        self.assertEqual(usage.returncode, 0)
        self.assertIn("--base", usage.stdout)
        self.assertIn("--suspect", usage.stdout)


class JobsCli(CliCase):
    def test_writing_operation_runs_as_a_job_and_replays(self):
        target = self.tmp / "out.txt"
        out = self.cli("testjobs", "write", "--output", target, "--cli-json")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(target.read_text(), "hello")
        listing = json.loads(self.cli("jobs", "list", "--json").stdout)
        self.assertEqual([(j["operation"], j["state"]) for j in listing], [("testjobs.write", "done")])
        job = listing[0]["id"]
        self.assertEqual(json.loads(self.cli("jobs", "result", job).stdout)["written"], True)
        self.assertEqual(json.loads(self.cli("jobs", "show", job, "--json").stdout)["config"]["params"]["text"], "hello")
        same = self.cli("replay", job, f"output={self.tmp / 'again.txt'}", "--json")
        self.assertEqual(same.returncode, 0, same.stderr)
        self.assertIs(json.loads(same.stdout)["identical"], True)
        differs = self.cli("replay", job, f"output={self.tmp / 'other.txt'}", "text=changed", "--json")
        self.assertEqual(differs.returncode, 1)
        self.assertIs(json.loads(differs.stdout)["identical"], False)

    def test_detach_wait_cancel_resume(self):
        started = json.loads(self.cli("testjobs", "slow", "--steps", "100000", "--delay", "0.02", "--detach", "--json").stdout)
        job = started["job"]
        deadline = time.time() + 60
        while json.loads(self.cli("jobs", "show", job, "--json").stdout)["state"] != "running" and time.time() < deadline:
            time.sleep(0.1)
        self.assertEqual(self.cli("jobs", "cancel", job).returncode, 0)
        self.assertEqual(self.cli("jobs", "wait", job).returncode, 130)
        crashed = json.loads(self.cli("testjobs", "crash", "--detach", "--json").stdout)["job"]
        self.assertEqual(self.cli("jobs", "wait", crashed).returncode, 1)
        resumed = self.cli("jobs", "resume", crashed)
        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        self.assertEqual(json.loads(self.cli("jobs", "result", crashed).stdout), {"resumed": True})
        self.assertEqual(self.cli("jobs", "rm", job).returncode, 0)
        self.assertEqual(self.cli("jobs", "show", job).returncode, 1)

    def test_batch(self):
        specs = [{"operation": "inspect.summary", "params": {"model": str(self.model)}},
                 {"operation": "testjobs.slow", "params": {"steps": 2}}]
        (self.tmp / "b.json").write_text(json.dumps(specs))
        out = self.cli("batch", "b.json", "-j", "2", "--json")
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual([s["state"] for s in json.loads(out.stdout)], ["done", "done"])
        (self.tmp / "b.json").write_text(json.dumps(specs + [{"operation": "testjobs.fail"}]))
        self.assertEqual(self.cli("batch", "b.json", "--quiet").returncode, 1)


@unittest.skipIf(os.name == "nt", "POSIX signals")
class Interrupt(CliCase):
    def interrupt(self, *args):
        process = subprocess.Popen([sys.executable, "-m", "llmscan", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, env=self.env, cwd=self.tmp)
        line = ""
        while "step" not in line:  # the operation is running
            line = process.stderr.readline()
            self.assertTrue(line, "the command ended before reporting progress")
        process.send_signal(signal.SIGINT)
        out, err = process.communicate(timeout=60)
        return process.returncode, out, err

    def test_ctrl_c_cancels_an_in_process_operation(self):
        code, out, err = self.interrupt("testjobs", "slow", "--steps", "100000", "--delay", "0.02")
        self.assertEqual(code, 130)
        self.assertEqual(out, "")
        self.assertIn("cancelled", err)

    def test_ctrl_c_cancels_the_worker_of_a_job(self):
        code, _, err = self.interrupt("testjobs", "slow", "--steps", "100000", "--delay", "0.02", "--job")
        self.assertEqual(code, 130)
        listing = json.loads(self.cli("jobs", "list", "--json").stdout)
        self.assertEqual([j["state"] for j in listing], ["cancelled"])


if __name__ == "__main__":
    unittest.main()
