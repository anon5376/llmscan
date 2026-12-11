"""Behavioural comparison of models before and after a modification (needs the runtime extra).

`merge.behavior` scores each model on the same text and prompts:
  perplexity        exp(mean negative log-likelihood) over non-overlapping windows of the text
  kl_vs_reference   mean KL(reference || model) of the next-token distributions, in nats
  top1_agreement    fraction of positions where both predict the same next token
  generations       greedy continuations of the prompts
`merge.sweep` runs one writing operation at several values of one parameter and measures each
output, so a strength can be chosen from numbers. `merge.order_test` applies two operations in
both orders and reports the weight-space interaction and the behaviour of every variant.

Peak memory: the reference model plus one other model loaded at a time, and one window of logits each.
"""

from __future__ import annotations

import math
import shutil
import time
from pathlib import Path

from llmscan import ops
from llmscan.merge import _common as c

_EVAL = (
    ops.Param("text", "path", "UTF-8 text file to score (perplexity, KL)"),
    ops.Param("tokens", "int", "number of tokens read from the start of the text", default=4096, minimum=16),
    ops.Param("window", "int", "tokens per forward pass", default=512, minimum=8, advanced=True),
    ops.Param("prompts", "json", "prompts to continue greedily: a JSON list of strings", default=[]),
    ops.Param("max_new_tokens", "int", "length of each continuation", default=40, minimum=1, advanced=True),
    ops.Param("chat", "bool", "wrap prompts in the model's chat template", default=False),
    ops.Param("device", "str", "auto, cpu, cuda or mps", default="auto", advanced=True),
)


def _windows(ids, window: int):
    return [ids[:, i:i + window] for i in range(0, ids.shape[1], window) if ids.shape[1] - i >= 2]


def _logp(m, block):
    return m.model(block.to(m.device)).logits[0, :-1].float().log_softmax(-1).cpu()


def measure(job: ops.Job, specs: list[str], reference: str | None, p: dict, span=(0.0, 1.0)) -> dict:
    """Score `specs` against `reference` (default: the first). Returns {spec: metrics}."""
    from llmscan import runtime

    torch = runtime._torch()
    reference = reference or specs[0]
    ref = runtime.load(c.resolve(reference), device=p["device"])
    prompts = c.as_list(p.get("prompts"), "prompts")
    blocks = []
    if p.get("text"):
        text = Path(p["text"]).read_text(encoding="utf-8")
        ids = ref.tokenizer(text[:p["tokens"] * 16], return_tensors="pt").input_ids[:, :p["tokens"]]
        blocks = _windows(ids, p["window"])
    results: dict[str, dict] = {}
    todo = [reference] + [s for s in specs if s != reference]
    for i, spec in enumerate(todo):
        m = ref if spec == reference else runtime.load(c.resolve(spec), device=p["device"])
        row: dict = {}
        if blocks:
            nll = kl = 0.0
            agree = count = 0
            comparable = m is not ref and m.model.config.vocab_size == ref.model.config.vocab_size
            seconds = 0.0
            with torch.no_grad():
                for j, block in enumerate(blocks):
                    job.report(span[0] + (span[1] - span[0]) * (i + j / len(blocks)) / len(todo), f"scoring {spec}")
                    start = time.perf_counter()
                    lp = _logp(m, block)
                    seconds += time.perf_counter() - start
                    target = block[0, 1:, None]
                    nll -= float(lp.gather(-1, target).sum())
                    count += target.shape[0]
                    if comparable:
                        lr = _logp(ref, block)
                        kl += float((lr.exp() * (lr - lp)).sum())
                        agree += int((lr.argmax(-1) == lp.argmax(-1)).sum())
            row.update({"tokens": count, "nll": nll / count, "perplexity": math.exp(min(nll / count, 700)),
                        "tokens_per_second": count / seconds})
            if comparable:
                row.update({"kl_vs_reference": kl / count, "top1_agreement": agree / count})
            elif m is ref:
                row.update({"kl_vs_reference": 0.0, "top1_agreement": 1.0})
        if prompts:
            row["generations"] = [{"prompt": q, "text": m.generate(q, max_new_tokens=p["max_new_tokens"], chat=p["chat"])}
                                  for q in prompts]
        results[spec] = row
        if m is not ref:
            del m
    return results


@ops.operation("merge.behavior", "Compare models on the same text and prompts: perplexity, divergence from a reference, samples", (
    ops.Param("models", "json", "models to score: a JSON list of model directories", required=True),
    ops.Param("reference", "path", "model the others are compared with (default: the first)"),
    *_EVAL), requires=("torch", "transformers"))
def behavior(job, p):
    specs = c.as_list(p["models"], "models")
    if not specs:
        raise ops.OperationError("models: give at least one model")
    if not p.get("text") and not p.get("prompts"):
        raise ops.OperationError("give text, prompts, or both")
    res = measure(job, specs, p.get("reference"), p)
    ref = p.get("reference") or specs[0]
    out = {"reference": ref, "models": res}
    if "perplexity" in res[ref]:
        out["perplexity_ratio"] = {s: r["perplexity"] / res[ref]["perplexity"] for s, r in res.items() if s != ref}
    return out


def _fill(value, model: str):
    if value == "@model":
        return model
    if isinstance(value, list):
        return [_fill(v, model) for v in value]
    return value


def _run_step(step: dict, model: str, out: Path, job: ops.Job) -> dict:
    """Run {"op": name, "params": {...}} on `model`, writing `out`. '@model' in params stands for the input."""
    if not isinstance(step, dict) or "op" not in step:
        raise ops.OperationError('a step is {"op": "<name>", "params": {...}}')
    op = ops.get(step["op"])
    if not op.writes or "out" not in {q.name for q in op.params}:
        raise ops.OperationError(f"{op.name} does not write a checkpoint")
    params = dict(step.get("params") or {})
    uses_placeholder = any(v == "@model" or (isinstance(v, list) and "@model" in v) for v in params.values())
    params = {k: _fill(v, model) for k, v in params.items()}
    if not uses_placeholder:
        params["model"] = model
    params["out"] = str(out)
    sub = ops.Job(_stop=job._stop)
    result = ops.run(op.name, params, sub)
    return {k: v for k, v in result.items() if k not in ("per_tensor", "tensors", "changed", "max_abs_change")} | {
        "tensors_changed": len(result.get("changed", []))}


def _workdir(p: dict) -> Path:
    work = Path(p["workdir"])
    if work.exists() and any(work.iterdir()):
        raise ops.OperationError(f"{work} is not empty; choose a new directory")
    work.mkdir(parents=True, exist_ok=True)
    return work


@ops.operation("merge.sweep", "Run one writing operation at several values of a parameter and measure each result", (
    ops.Param("op", "str", "operation to run, e.g. merge.slerp or compress.prune", required=True),
    ops.Param("params", "json", "its parameters; '@model' is not needed, give them as you would to the operation", required=True),
    ops.Param("vary", "str", "name of the parameter to vary", required=True),
    ops.Param("values", "json", "values to try: a JSON list", required=True),
    ops.Param("reference", "path", "model the results are compared with", required=True),
    ops.Param("workdir", "path", "new directory that receives one output per value", required=True),
    ops.Param("keep", "bool", "keep the outputs after measuring them", default=False),
    *_EVAL), writes=True, requires=("torch", "transformers"))
def sweep(job, p):
    values = p["values"] if isinstance(p["values"], list) else [p["values"]]
    op = ops.get(p["op"])
    if not op.writes or "out" not in {q.name for q in op.params}:
        raise ops.OperationError(f"{op.name} does not write a checkpoint")
    if not p.get("text") and not p.get("prompts"):
        raise ops.OperationError("give text, prompts, or both")
    work = _workdir(p)
    rows = []
    reference = None
    for i, value in enumerate(values):
        job.report(i / len(values), f"{p['vary']}={value}")
        out = work / f"{p['vary']}-{i}"
        info = ops.run(op.name, {**p["params"], p["vary"]: value, "out": str(out)}, ops.Job(_stop=job._stop))
        if not out.is_dir():
            raise ops.OperationError("sweep needs a model directory as input, so each output can be loaded and run")
        res = measure(job, [str(out)], p["reference"], p, span=(i / len(values), (i + 1) / len(values)))
        reference = res[p["reference"]]
        rows.append({"value": value, "output": str(out) if p["keep"] else None,
                     "tensors_changed": len(info.get("changed", [])), **res[str(out)]})
        if not p["keep"]:
            shutil.rmtree(out)
    return {"op": op.name, "vary": p["vary"], "reference": reference, "results": rows}


@ops.operation("merge.order_test", "Apply two operations in both orders and measure how they interact", (
    ops.Param("model", "path", "the starting model", required=True),
    ops.Param("first", "json", 'operation A as {"op": name, "params": {...}}', required=True),
    ops.Param("second", "json", 'operation B, same form', required=True),
    ops.Param("workdir", "path", "new directory that receives a, b, ab and ba", required=True),
    *_EVAL), writes=True, experimental=True)
def order_test(job, p):
    """Writes a = A(model), b = B(model), ab = B(A(model)), ba = A(B(model)) and runs
    `merge.interaction` on them. With `text` or `prompts` (and the runtime extra) it also scores
    all five models, and reports how far the combined perplexity change is from the sum of the
    separate changes in log space. Disk: four copies of the model."""
    work = _workdir(p)
    model = str(c.resolve(p["model"]))
    suffix = Path(model).suffix if Path(model).is_file() else ""
    paths = {k: work / (k + suffix) for k in ("a", "b", "ab", "ba")}
    steps = {}
    plan = (("a", p["first"], model), ("b", p["second"], model), ("ab", p["second"], str(paths["a"])),
            ("ba", p["first"], str(paths["b"])))
    for i, (key, step, source) in enumerate(plan):
        job.report(i / 6, f"writing {key}")
        steps[key] = _run_step(step, source, paths[key], job)
    job.report(4 / 6, "comparing weights")
    out = {"outputs": {k: str(v) for k, v in paths.items()}, "steps": steps,
           "weights": ops.run("merge.interaction", {"base": model, **{k: str(v) for k, v in paths.items()}},
                              ops.Job(_stop=job._stop))}
    if p.get("text") or p.get("prompts"):
        res = measure(job, [model] + [str(v) for v in paths.values()], model, p, span=(5 / 6, 1.0))
        named = {"base": res[model], **{k: res[str(v)] for k, v in paths.items()}}
        out["behavior"] = named
        if "nll" in named["base"]:
            d = {k: named[k]["nll"] - named["base"]["nll"] for k in paths}
            out["behavior_summary"] = {
                "nll_change": d,
                "order_gap_nll": d["ab"] - d["ba"],
                "non_additivity_nll": {"ab": d["ab"] - d["a"] - d["b"], "ba": d["ba"] - d["a"] - d["b"]},
                "kl_ab_vs_ba": None,
            }
            if paths["ab"].is_dir():
                pair = measure(job, [str(paths["ba"])], str(paths["ab"]), {**p, "prompts": []}, span=(0.99, 1.0))
                out["behavior_summary"]["kl_ab_vs_ba"] = pair[str(paths["ba"])].get("kl_vs_reference")
    return out
