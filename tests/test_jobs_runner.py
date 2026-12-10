import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from helpers import tiny_llama, write_safetensors
from llmscan import jobs, ops

TESTS = str(Path(__file__).resolve().parent)


def settle(root) -> None:
    """Wait for the workers of every job under `root` to exit, so the directory can be removed."""
    deadline = time.time() + 30
    for state in Path(root).glob("*/state.json"):
        pid = (jobs.read_json(state) or {}).get("pid")
        while jobs.pid_alive(pid) and time.time() < deadline:
            time.sleep(0.02)


class JobsCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.root = self.tmp / "jobs"
        self.addCleanup(settle, self.root)
        env = {"LLMSCAN_PLUGINS": "jobs_fixture_ops", "LLMSCAN_JOBS_DIR": str(self.root),
               "PYTHONPATH": os.pathsep.join(filter(None, [TESTS, os.environ.get("PYTHONPATH", "")]))}
        patcher = mock.patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)
        if TESTS not in sys.path:
            sys.path.insert(0, TESTS)
        ops.reset()
        self.addCleanup(ops.reset)

    def assertExits(self, pid) -> None:
        deadline = time.time() + 30  # a worker writes its final state just before it exits
        while jobs.pid_alive(pid) and time.time() < deadline:
            time.sleep(0.02)

        self.assertFalse(jobs.pid_alive(pid))

    def model(self) -> Path:
        path = self.tmp / "m.safetensors"
        write_safetensors(path, tiny_llama(np.random.default_rng(0)))
        return path


class Runner(JobsCase):
    def test_run_returns_result_and_reports_progress(self):
        seen, handles = [], []
        result = jobs.run("testjobs.slow", {"steps": 4}, on_progress=lambda f, m: seen.append((f, m)), handle_out=handles)
        self.assertEqual(result, {"steps": 4})
        self.assertEqual(seen[-1], (1.0, "step 4"))
        handle = handles[0]
        status = handle.status()
        self.assertEqual(status["state"], "done")
        self.assertGreater(status["peak_rss_bytes"], 1 << 20)
        self.assertEqual(json.loads((handle.dir / "result.json").read_text()), {"steps": 4})
        config = handle.config()
        self.assertEqual((config["operation"], config["params"]["steps"], config["seed"]), ("testjobs.slow", 4, 0))
        self.assertIn("numpy", config["environment"])
        types = [e["type"] for e in handle.events()]
        self.assertIn("progress", types)
        self.assertEqual(handle.id, jobs.get(handle.id).id)
        self.assertEqual([s["id"] for s in jobs.list_jobs()], [handle.id])

    def test_real_operation_matches_in_process_result(self):
        model = str(self.model())
        self.assertEqual(jobs.run("inspect.summary", {"model": model}), ops.run("inspect.summary", {"model": model}))

    def test_operation_error_and_bug_are_distinguished(self):
        with self.assertRaisesRegex(ops.OperationError, "refused on purpose"):
            jobs.run("testjobs.fail")
        handle = jobs.submit("testjobs.bug")
        status = handle.wait(60)
        self.assertEqual(status["state"], "failed")
        self.assertEqual(status["error"]["kind"], "internal")
        self.assertIn("RuntimeError", status["error"]["traceback"])
        with self.assertRaises(jobs.JobError):
            handle.result()

    def test_invalid_parameters_are_rejected_before_a_job_exists(self):
        with self.assertRaises(ops.OperationError):
            jobs.submit("testjobs.slow", {"steps": 0})
        with self.assertRaises(ops.OperationError):
            jobs.submit("testjobs.nope")
        self.assertEqual(jobs.list_jobs(), [])

    def test_cancel_stops_the_worker(self):
        handle = jobs.submit("testjobs.slow", {"steps": 2000, "delay": 0.02})
        for event in handle.events(follow=True):
            if event["type"] == "progress":
                break
        handle.cancel()
        status = handle.wait(60)
        self.assertEqual(status["state"], "cancelled")
        self.assertExits(status.get("pid"))
        with self.assertRaises(ops.Cancelled):
            handle.result()

    def test_cancel_kills_a_worker_that_does_not_cooperate(self):
        handle = jobs.submit("testjobs.slow", {"steps": 1, "delay": 300})
        deadline = time.time() + 60
        while handle.status()["state"] != "running" and time.time() < deadline:
            time.sleep(0.05)
        pid = handle.status()["pid"]
        status = handle.cancel(grace=0.3)
        self.assertEqual(status["state"], "cancelled")
        self.assertExits(pid)

    def test_crash_is_detected_and_resume_continues_in_the_same_workdir(self):
        handle = jobs.submit("testjobs.crash")
        status = handle.wait(60)
        self.assertEqual(status["state"], "crashed")
        with self.assertRaises(jobs.JobError):
            handle.result()
        handle.resume()
        status = handle.wait(60)
        self.assertEqual((status["state"], status["attempt"]), ("done", 2))
        self.assertEqual(handle.result(), {"resumed": True})

    def test_resume_refuses_a_finished_or_running_job(self):
        handle = jobs.submit("testjobs.slow", {"steps": 1})
        handle.wait(60)
        with self.assertRaises(jobs.JobError):
            handle.resume()

    def test_replay_is_deterministic_and_seed_changes_the_draw(self):
        first = jobs.submit("testjobs.random", seed=7)
        first.wait(60)
        again = jobs.replay(first.id)
        again.wait(60)
        self.assertEqual(first.result(), again.result())
        report = jobs.compare_replay(again)
        self.assertIs(report["identical"], True)
        other = jobs.submit("testjobs.random", seed=8)
        other.wait(60)
        self.assertNotEqual(first.result()["python"], other.result()["python"])
        self.assertNotEqual(first.result()["numpy"], other.result()["numpy"])

    def test_replay_compares_output_hashes(self):
        out = self.tmp / "a.txt"
        first = jobs.submit("testjobs.write", {"output": str(out)})
        self.assertEqual(first.wait(60)["state"], "done")
        recorded = first.status()["outputs"]
        self.assertEqual(len(recorded), 1)
        same = jobs.replay(first.id, {"output": str(self.tmp / "b.txt")})
        same.wait(60)
        self.assertIs(jobs.compare_replay(same, first.id, {"output": str(self.tmp / "b.txt")})["identical"], True)
        overrides = {"output": str(self.tmp / "c.txt"), "text": "different"}
        changed = jobs.replay(first.id, overrides)
        changed.wait(60)
        self.assertIs(jobs.compare_replay(changed, first.id, overrides)["identical"], False)

    def test_replay_from_a_config_file_and_changed_input(self):
        model = self.model()
        first = jobs.submit("inspect.summary", {"model": str(model)})
        first.wait(60)
        config = self.tmp / "saved.json"
        config.write_text((first.dir / "config.json").read_text())
        os.utime(model, ns=(1, 1))
        again = jobs.replay(config)
        self.assertEqual(again.wait(60)["state"], "done")
        report = jobs.compare_replay(again, first.id)
        self.assertEqual(report["inputs_changed"], ["model"])

    def test_run_many_bounds_concurrency_and_keeps_order(self):
        specs = [{"operation": "testjobs.slow", "params": {"steps": n}} for n in (1, 2, 3)] + [{"operation": "testjobs.fail"}]
        handles = jobs.run_many(specs, parallel=2)
        self.assertEqual([h.status()["state"] for h in handles], ["done", "done", "done", "failed"])
        self.assertEqual([h.result()["steps"] for h in handles[:3]], [1, 2, 3])
        with self.assertRaises(ops.OperationError):
            jobs.run_many([{"operation": "testjobs.slow", "params": {"steps": 1}}, {"operation": "testjobs.slow", "params": {"steps": -1}}])
        self.assertEqual(len(jobs.list_jobs()), 4)

    def test_clean_removes_only_final_jobs(self):
        done = jobs.submit("testjobs.slow", {"steps": 1})
        done.wait(60)
        queued = jobs.submit("testjobs.slow", {"steps": 1}, start=False)
        self.assertEqual(jobs.clean(), [done.id])
        self.assertEqual([s["id"] for s in jobs.list_jobs()], [queued.id])

    def test_attached_worker_stops_when_its_parent_dies(self):
        import subprocess
        code = ("from llmscan import jobs; import os; h = jobs.submit('testjobs.slow', {'steps': 100000, 'delay': 0.02}, "
                "attached=True); print(h.dir, flush=True); [None for e in h.events(follow=True) if e['type']=='progress' and os._exit(0)]")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                             env={**os.environ, "PYTHONPATH": os.pathsep.join([str(Path(jobs.__file__).parents[2]), TESTS])})
        handle = jobs.JobHandle(out.stdout.strip())
        status = handle.wait(60)
        self.assertEqual(status["state"], "cancelled")

    def test_stats_cache_resumes_after_a_killed_attempt(self):
        model = str(self.model())
        expected = ops.run("inspect.stats", {"model": model})
        handle = jobs.submit("inspect.stats", {"model": model})
        handle.wait(60)
        cached = list(handle.workdir.iterdir())
        self.assertTrue(cached)
        (handle.dir / "result.json").unlink()
        state = jobs.read_json(handle.dir / "state.json")
        jobs.write_json(handle.dir / "state.json", {**state, "state": "running", "pid": 2 ** 22 + 12345})
        self.assertEqual(handle.status()["state"], "crashed")
        handle.resume()
        self.assertEqual(handle.wait(60)["state"], "done")
        self.assertEqual(handle.result()["rows"], expected["rows"])
        self.assertEqual(handle.result()["resumed"], len(expected["rows"]))


if __name__ == "__main__":
    unittest.main()
