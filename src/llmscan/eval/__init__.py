"""Evaluate a model and compare modified versions of it.

    from llmscan import eval as ev
    base = ev.run("models/base", {"tier": "quick"})
    edited = ev.run("models/edited", {"tier": "quick"}, reference="models/base")
    report = ev.compare([base, edited])          # verdict, regressions, improvements per model
    print(ev.render(report))

    llmscan run eval.run model=models/base tier=quick out=base.json
    llmscan run eval.compare models=models/base,models/edited tier=quick out=cmp

Operations: `eval.run` (one model), `eval.compare` (N models or result files against a baseline),
`eval.tasks` (what each tier runs, with data sources and licenses). See `README.md` in this
directory for the metric definitions, the statistics and the result format.

Importing this package needs only numpy; running a model needs the `runtime` extra.
"""

from __future__ import annotations

import json
from pathlib import Path

from llmscan import atomic, ops
from llmscan.eval import config as configs
from llmscan.eval import data
from llmscan.eval.regression import compare, load_result, render
from llmscan.eval.engine import plan, run

__all__ = ["run", "compare", "render", "plan", "load_result", "compact"]

RUNTIME = ("torch", "transformers")
SETTINGS = [
    ops.Param("tier", "choice", "how much to run: quick and lightweight use bundled data offline; standard and full download public suites",
              default=None, choices=configs.TIERS),
    ops.Param("config", "path", "JSON configuration (or an earlier result file, to repeat its configuration)", advanced=True),
    ops.Param("tasks", "str", "comma-separated suites to run (see eval.tasks); default: all of the tier", advanced=True),
    ops.Param("seed", "int", "seed for sampling rows and for bootstrap resampling", advanced=True, minimum=0),
    ops.Param("limit", "int", "cap on rows per suite", advanced=True, minimum=1),
    ops.Param("device", "choice", "where to run the model", choices=("auto", "cpu", "cuda", "mps"), advanced=True),
    ops.Param("dtype", "choice", "floating-point type to run in", choices=("auto", "float32", "float16", "bfloat16"), advanced=True),
    ops.Param("probe", "bool", "measure speed and memory in a fresh process", advanced=True),
    ops.Param("offline", "bool", "never download; fail if a suite is not cached", advanced=True),
    ops.Param("cache_dir", "path", "where downloaded suites are cached", advanced=True),
    ops.Param("settings", "json", "any other configuration keys, as a JSON object", advanced=True),
]


def _config(p: dict) -> dict:
    values = configs.load_file(p["config"]) if p.get("config") else {}
    extra = p.get("settings") or {}
    if not isinstance(extra, dict):
        raise ops.OperationError("settings must be a JSON object")
    values.update(extra)
    for key in ("tier", "tasks", "seed", "limit", "device", "dtype", "probe", "offline", "cache_dir"):
        if p.get(key) is not None:
            values[key] = p[key]
    return configs.resolve(values)


def compact(result: dict) -> dict:
    """A result without its per-item arrays and generated samples."""
    return {k: v for k, v in result.items() if k not in ("items", "samples")}


@ops.operation(
    "eval.run",
    "Evaluate one model: language modeling, reasoning, math, coding, instructions, facts, multilingual, "
    "coherence, repetition, consistency, speed, memory and numerical stability.",
    [ops.Param("model", "path", "Hugging Face model directory", required=True),
     ops.Param("out", "path", "write the full result (with per-item scores) to this JSON file"),
     ops.Param("reference", "path", "reference model directory: adds output-distribution differences and reference-scored coherence"),
     ops.Param("dry_run", "bool", "show the resolved configuration and what would run, without loading the model", default=False),
     *SETTINGS],
    requires=RUNTIME, experimental=True,
)
def run_op(job: ops.Job, p: dict) -> dict:
    """Peak memory: the loaded model plus one [window, vocab] float32 block; see `engine`."""
    cfg = _config(p)
    if p["dry_run"]:
        return {"dry_run": True, "model": p["model"], **plan(cfg)}
    result = run(p["model"], cfg, reference=p["reference"], out=p["out"], job=job)
    summary = compact(result)
    if p["out"]:
        summary["result_file"] = str(p["out"])
    return summary


@ops.operation(
    "eval.compare",
    "Compare several versions of a model against a baseline and flag statistically significant regressions.",
    [ops.Param("models", "str", "comma-separated model directories and/or eval.run result files; the first is the baseline "
                                "unless `baseline` says otherwise. `label=path` names an entry.", required=True),
     ops.Param("out", "path", "directory for the result of each model, comparison.json and comparison.txt"),
     ops.Param("baseline", "int", "index of the baseline in `models`", default=0, minimum=0, advanced=True),
     ops.Param("alpha", "float", "significance level after multiple-comparison adjustment", default=0.05, minimum=0.0, maximum=1.0, advanced=True),
     ops.Param("correction", "choice", "multiple-comparison adjustment", default="holm", choices=("holm", "bh", "none"), advanced=True),
     ops.Param("resamples", "int", "bootstrap and permutation resamples", default=10000, minimum=100, advanced=True),
     ops.Param("tolerance", "json", "smallest change that counts, by metric name, prefix or \"*\": "
                                    "{\"lm.perplexity\": {\"rel\": 0.02}, \"facts\": 0.05}", advanced=True),
     ops.Param("dry_run", "bool", "show what would run, without loading a model", default=False),
     *SETTINGS],
    requires=RUNTIME, experimental=True,
)
def compare_op(job: ops.Job, p: dict) -> dict:
    """Models are evaluated one after another (one in memory at a time); result files are used as they are."""
    entries = []
    for word in (w.strip() for w in p["models"].split(",")):
        if not word:
            continue
        label, _, path = word.rpartition("=")
        entries.append((label or None, Path(path)))
    if len(entries) < 2:
        raise ops.OperationError("models: give at least two, separated by commas")
    if not 0 <= p["baseline"] < len(entries):
        raise ops.OperationError("baseline is not one of the models")
    for _, path in entries:
        if not path.exists():
            raise ops.OperationError(f"{path} does not exist")
    cfg = _config(p)
    to_run = [path for _, path in entries if path.is_dir()]
    if p["dry_run"]:
        return {"dry_run": True, "evaluate": [str(x) for x in to_run],
                "reuse": [str(path) for _, path in entries if not path.is_dir()], **plan(cfg)}
    out = Path(p["out"]) if p["out"] else None
    if out is not None:
        if out.is_file() or any(d.resolve() == out.resolve() or d.resolve() in out.resolve().parents for d in to_run):
            raise ops.OperationError(f"{out}: choose an output directory outside the model directories")
        out.mkdir(parents=True, exist_ok=True)
    base_path = entries[p["baseline"]][1]
    reference = base_path if base_path.is_dir() else None
    refcache = (Path(job.workdir) if job.workdir else out) if (job.workdir or out) else None
    results, files = [], []
    done = 0


    for i, (label, path) in enumerate(entries):
        if not path.is_dir():
            results.append(load_result(path))
            files.append(str(path))
            continue
        share = (done / len(to_run), (done + 1) / len(to_run))
        sub = ops.Job(progress=lambda f, msg, share=share, name=path.name: job.report(share[0] + (share[1] - share[0]) * f, f"{name}: {msg}"),
                      workdir=job.workdir)
        sub._stop = job._stop
        target = out / f"{i:02d}-{label or path.name}.json" if out is not None else None
        results.append(run(path, cfg, reference=reference, out=target, job=sub,
                           reference_cache=refcache / "reference-cache" if refcache else None))
        files.append(str(target) if target else None)
        done += 1
    comparison = compare(results, [label or (Path(r["model"]["path"]).name) for (label, _), r in zip(entries, results)],
                         p["baseline"], p["alpha"], p["correction"], p["resamples"], cfg["seed"], p["tolerance"])
    comparison["result_files"] = files
    if out is not None:
        atomic.write_text(out / "comparison.json", json.dumps(comparison, indent=1) + "\n")
        atomic.write_text(out / "comparison.txt", render(comparison))
        comparison["files"] = {"comparison": str(out / "comparison.json"), "table": str(out / "comparison.txt")}
        import shutil

        shutil.rmtree(out / "reference-cache", ignore_errors=True)
    return comparison


@ops.operation(
    "eval.tasks",
    "List what each evaluation tier runs: suites, capabilities, data sources and licenses.",
    [ops.Param("tier", "choice", "tier to describe", default="quick", choices=configs.TIERS)],
)
def tasks_op(job: ops.Job, p: dict) -> dict:
    described = plan(configs.resolve({"tier": p["tier"]}))
    return {"tier": p["tier"], "suites": described["suites"], "also": described["also"],
            "offline": described["config"]["offline"], "cache": str(data.cache_dir())}
