"""Development experiment: own fixtures -> blind removal -> owner verifiers + capability.

    python -m llmscan.watermark.blind_removal.experiment --model DIR --corpus PARQUET --work DIR --out results.json

Needs the runtime extra and pyarrow. Owner verifiers see clean and marked weights; the removal
step sees only the marked checkpoint (through the CLI, in a subprocess whose peak RSS is recorded).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import fixtures

PLANS = {
    "identity": [],
    "permute": [("symmetry", {"method": "permute", "seed": 1})],
    "scale": [("symmetry", {"method": "scale", "seed": 2, "scale_power": 2})],
    "rotate": [("symmetry", {"method": "rotate", "seed": 3})],
    "permute+scale+rotate": [("symmetry", {"method": "permute", "seed": 1}),
                             ("symmetry", {"method": "scale", "seed": 2, "scale_power": 2}),
                             ("symmetry", {"method": "rotate", "seed": 3})],
    "residual": [("symmetry", {"method": "residual", "seed": 4})],
    "noise-1e-3": [("numeric", {"method": "noise", "strength": 1e-3, "pattern": "*.mlp.*"})],
    "noise-1e-2": [("numeric", {"method": "noise", "strength": 1e-2, "pattern": "*.mlp.*"})],
    "noise-1e-1": [("numeric", {"method": "noise", "strength": 1e-1, "pattern": "*.mlp.*"})],
    "noise-1e-1+repair": [("numeric", {"method": "noise", "strength": 1e-1, "pattern": "*.mlp.*", "repair": True})],
    "requant-8": [("numeric", {"method": "requantize", "bits": 8, "strength": 1, "pattern": "*.mlp.*"})],
    "requant-4": [("numeric", {"method": "requantize", "bits": 4, "strength": 1, "pattern": "*.mlp.*"})],
    "requant-4+repair": [("numeric", {"method": "requantize", "bits": 4, "strength": 1, "pattern": "*.mlp.*",
                                      "repair": True})],
    "lowrank-256": [("numeric", {"method": "lowrank", "rank": 256, "strength": 1, "pattern": "*.mlp.*"})],
    "lowrank-32": [("numeric", {"method": "lowrank", "rank": 32, "strength": 1, "pattern": "*.mlp.*"})],
    "permute+noise-1e-2": [("symmetry", {"method": "permute", "seed": 1}),
                           ("numeric", {"method": "noise", "strength": 1e-2, "pattern": "*.mlp.*"})],
}


def run_removal(src: Path, steps, work: Path):
    current, peak, seconds = src, 0, 0.0
    for k, (kind, params) in enumerate(steps):
        out = work / f"step{k}"
        args = [f"{key}={'true' if v is True else v}" for key, v in params.items()]
        cmd = ["/usr/bin/time", "-f", "%M", sys.executable, "-m", "llmscan", "run",
               f"watermark.blind_remove_{kind}", f"model={current}", f"out={out}", *args]
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True)
        seconds += time.time() - t0
        if r.returncode:
            lines = (r.stdout + r.stderr).strip().splitlines()
            return None, {"refused": next((x for x in lines if x.startswith("llmscan:")), lines[0] if lines else "")}
        peak = max(peak, int(r.stderr.strip().splitlines()[-1]))
        if current != src:
            shutil.rmtree(current)
        current = out
    return current, {"peak_rss_mib": round(peak / 1024, 1), "seconds": round(seconds, 2)}


class Capability:
    def __init__(self, reference: Path, corpus: Path, windows: int, length: int):
        import pyarrow.parquet as pq
        from llmscan import runtime as _runtime
        torch = _runtime._torch()
        from llmscan import runtime
        self.torch, self.runtime = torch, runtime
        torch.manual_seed(0)
        torch.set_num_threads(8)
        self.ref = runtime.load(reference, device="cpu", dtype="float32")
        text = "".join(pq.read_table(corpus).column("text").to_pylist())
        ids = self.ref.tokenizer(text, return_tensors="pt").input_ids[0]
        self.batches = [ids[i * length:(i + 1) * length][None] for i in range(windows)]
        self.ref_logits = [self._logits(self.ref.model, b) for b in self.batches]
        self.prompt = "The history of the city begins"

    def _logits(self, model, ids):
        with self.torch.no_grad():
            return model(ids).logits[0].double()

    def measure(self, path: Path) -> dict:
        torch = self.torch
        m = self.runtime.load(path, device="cpu", dtype="float32")
        nll, kl, maxdiff, n = 0.0, 0.0, 0.0, 0
        for ids, ref in zip(self.batches, self.ref_logits):
            lg = self._logits(m.model, ids)
            lp = torch.log_softmax(lg, -1)
            nll -= lp[:-1].gather(-1, ids[0, 1:, None]).sum().item()
            rp = torch.log_softmax(ref, -1)
            kl += (rp.exp() * (rp - lp)).sum().item()
            maxdiff = max(maxdiff, (lg - ref).abs().max().item())
            n += ids.shape[1] - 1
        gen = m.generate(self.prompt, max_new_tokens=24)
        del m
        return {"nll": nll / n, "kl_vs_marked": kl / (n + len(self.batches)), "max_logit_diff": maxdiff,
                "generation": gen}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--corpus", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--key", type=int, default=20261210)
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--length", type=int, default=512)
    ap.add_argument("--plans", default=",".join(PLANS))
    a = ap.parse_args(argv)
    a.work.mkdir(parents=True, exist_ok=False)
    marked = a.work / "marked"
    fixtures.embed(a.model, marked, a.key)
    results = {"model": str(a.model), "key": a.key, "corpus": str(a.corpus), "windows": a.windows,
               "length": a.length, "rows": {}}
    cap = Capability(marked, a.corpus, a.windows, a.length)
    clean = cap.measure(a.model)
    results["clean"] = clean
    results["wrong_key_null"] = fixtures.verify(marked, marked, a.model, a.key + 1, aligned=False)
    results["wrong_key_null_aligned"] = fixtures.verify(marked, marked, a.model, a.key + 1, aligned=True)
    print("null", json.dumps(results["wrong_key_null"]), flush=True)
    print("clean", json.dumps(results["clean"]), flush=True)
    for name in a.plans.split(","):
        out, cost = run_removal(marked, PLANS[name], a.work / name.replace("+", "_"))
        if out is None:
            results["rows"][name] = cost
            print(name, cost, flush=True)
            continue
        row = {"cost": cost, **cap.measure(out),
               "fixed_index": fixtures.verify(out, marked, a.model, a.key, aligned=False),
               "aligned": fixtures.verify(out, marked, a.model, a.key, aligned=True)}
        results["rows"][name] = row
        print(name, json.dumps(row), flush=True)
        if out != marked:
            shutil.rmtree(out.parent)
        a.out.write_text(json.dumps(results, indent=1))
    a.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
