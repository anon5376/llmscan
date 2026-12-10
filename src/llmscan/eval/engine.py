"""Run an evaluation of one model and produce a result (`llmscan.eval.result/1`).

Order of work, one model in memory at a time:

1. Resolve the configuration and load every data set (downloads happen before any model loads).
2. Load the model through `llmscan.runtime` and run each suite. With a job work directory, each
   finished suite is saved, and a repeated run with the same model and configuration resumes
   after the last finished suite.
3. Free the model. Measure speed and memory in a fresh process (`llmscan.eval.probe`).
4. With a reference model: load it, score the candidate's generated text under it
   (`coherence.reference_nll`) and compare next-token distributions on the probe documents
   (`distribution.*`).

Peak memory: the model as `llmscan.runtime` loads it (it must fit in RAM or VRAM; that is a
property of running a model, not of this engine) plus one [window, vocab] float32 block. The
distribution comparison keeps both models' probe log-probabilities on disk as float16
(`positions * vocab * 2` bytes each, about 150 MiB for the quick tier of a 150k-token vocabulary)
and reads them back through a memory map in blocks of 32 positions.
"""

from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from llmscan import __version__, atomic, ops
from llmscan.eval import config as configs
from llmscan.eval import data, probe, tasks
from llmscan.eval.tasks import Context

SCHEMA = "llmscan.eval.result/1"
BLOCK = 32


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def describe_model(path: str | Path, hash_files: bool = False) -> dict:
    """Files, sizes, tensor inventory (through the memory-mapped reader) and, when the model was
    produced by `llmscan.patch.apply_edit`, the recipe that made it."""
    p = Path(path)
    if not p.exists():
        raise ops.OperationError(f"{p} does not exist")
    if not p.is_dir():
        raise ops.OperationError(f"{p}: evaluation runs a model, which needs a Hugging Face model directory "
                                 f"(config, tokenizer and weights)")
    files = sorted(f for f in p.iterdir() if f.is_file())
    listing = [[f.name, f.stat().st_size, f.stat().st_mtime_ns] for f in files]
    info: dict = {
        "path": str(p.resolve()),
        "files": [{"name": name, "bytes": size} for name, size, _ in listing],
        "fingerprint": hashlib.sha256(json.dumps([str(p.resolve()), listing]).encode()).hexdigest()[:16],
        "weights_bytes": sum(size for name, size, _ in listing if name.endswith((".safetensors", ".bin", ".gguf"))),
    }
    try:
        from llmscan.checkpoint import open_checkpoint

        with open_checkpoint(p) as ckpt:
            infos = list(ckpt.tensors.values())
            info.update(tensors=len(infos), parameters=sum(t.numel for t in infos),
                        stored_dtypes=sorted({t.dtype for t in infos}))
    except Exception as e:  # the runtime may still load it (e.g. .bin weights)
        info["inventory_error"] = str(e)
    manifest = p / "llmscan-patch.json"
    if manifest.is_file():
        try:
            record = json.loads(manifest.read_text(encoding="utf-8"))
            info["patch"] = {"source": record.get("source"), "recipe": record.get("recipe"),
                             "changed_tensors": len(record.get("changed", []))}
        except ValueError:
            pass
    if hash_files:
        from llmscan.patch import file_hashes

        info["sha256"] = file_hashes(p)
    return info


def nonfinite_weights(path: Path, job: ops.Job) -> tuple[int | None, dict]:
    """Count NaN and infinite stored values, one bounded block of one tensor at a time; also
    return the count per affected tensor (some architectures store -inf attention-mask buffers)."""
    try:
        from llmscan.checkpoint import open_checkpoint

        bad, where = 0, {}
        with open_checkpoint(path) as ckpt:
            for name, t in ckpt.tensors.items():
                job.check()
                if not t.dtype.startswith(("F", "BF")):
                    continue
                for block in ckpt.iter_values(name):
                    n = int(np.size(block) - np.count_nonzero(np.isfinite(block)))
                    if n:
                        bad += n
                        where[name] = where.get(name, 0) + n
        return bad, dict(list(where.items())[:20])
    except ops.Cancelled:
        raise
    except Exception:
        return None, {}


def scalar(value, capability: str, unit: str, higher: bool | None, rule: str, tolerance: float | None = None,
           samples: list | None = None) -> dict:
    m = {"kind": "scalar", "value": value, "capability": capability, "unit": unit, "higher_is_better": higher,
         "rule": rule, "primary": True}
    if tolerance is not None:
        m["tolerance"] = tolerance
    if samples is not None:
        m["samples"] = samples
    return m


def stability(ctx: Context, path: Path) -> None:
    """Numerical stability: non-finite logits or weights, run-to-run determinism, and agreement
    between scoring a prefix alone and inside a longer sequence (a causal model must agree up to
    floating-point noise)."""
    cap = "numerical stability"
    ids = ctx.tokens("The committee met on Monday to discuss the budget for the coming year. Several members argued "
                     "that spending on road repairs should be increased, while others wanted more money for the library.")
    a, b = ctx.score(ids), ctx.score(ids)
    half = max(2, len(ids) // 2)
    c = ctx.score(ids[:half])
    with np.errstate(invalid="ignore"):
        repeat = float(np.max(np.abs(a["logprob"] - b["logprob"])))
        prefix = float(np.max(np.abs(a["logprob"][: half - 1] - c["logprob"])))
    ctx.metrics["stability.repeat_max_abs_diff"] = scalar(repeat if np.isfinite(repeat) else None, cap,
        "nats; same input scored twice", False, "absolute", 1e-3)
    ctx.metrics["stability.prefix_max_abs_diff"] = scalar(prefix if np.isfinite(prefix) else None, cap,
        "nats; prefix scored alone vs inside a longer input", False, "absolute", 1e-2)
    bad, where = nonfinite_weights(path, ctx.job)
    ctx.metrics["stability.nonfinite_weights"] = scalar(bad, cap, "stored NaN or Inf values (see details.tensors)", False, "zero")
    ctx.metrics["stability.nonfinite_weights"]["details"] = {"tensors": where}


def dump_distribution(ctx: Context, rows: list[dict], out: Path) -> None:
    """Write the next-token log-probabilities at every probe position to `out` (float16)."""
    if (out / "meta.json").is_file():
        return
    out.mkdir(parents=True, exist_ok=True)
    docs, vocab = [], None
    with open(out / "logprobs.f16.partial", "wb") as f:
        for i, row in enumerate(rows):
            ctx.step(i, len(rows))
            ids = ctx.tokens(row["text"])[: ctx.cfg["distribution_tokens"] + 1]
            if len(ids) < 2:
                continue
            lp = ctx.score(ids, full=True)["logprobs"]
            vocab = lp.shape[1]
            f.write(np.ascontiguousarray(lp, dtype="<f2").tobytes())
            docs.append({"id": row["id"], "positions": int(lp.shape[0]), "tokens": hashlib.sha256(json.dumps(ids).encode()).hexdigest()})
    os.replace(out / "logprobs.f16.partial", out / "logprobs.f16")
    (out / "meta.json").write_text(json.dumps({"vocab": vocab, "docs": docs}), encoding="utf-8")


def compare_distributions(ref: Path, cand: Path, job: ops.Job) -> dict | str:
    """Per-document sums of KL(reference || model), Jensen-Shannon divergence, total variation and
    top-1 agreement over the probe positions, or a string saying why they are not comparable."""
    mr, mc = (json.loads((d / "meta.json").read_text(encoding="utf-8")) for d in (ref, cand))
    if mr["vocab"] != mc["vocab"]:
        return f"vocabulary sizes differ ({mr['vocab']} vs {mc['vocab']})"
    if [(d["id"], d["tokens"]) for d in mr["docs"]] != [(d["id"], d["tokens"]) for d in mc["docs"]]:
        return "the two tokenizers split the probe documents differently"
    vocab = mr["vocab"]
    total = sum(d["positions"] for d in mr["docs"])
    a = np.memmap(ref / "logprobs.f16", dtype="<f2", mode="r", shape=(total, vocab))
    b = np.memmap(cand / "logprobs.f16", dtype="<f2", mode="r", shape=(total, vocab))
    out = {"ids": [], "n": [], "kl": [], "js": [], "tv": [], "agree": []}
    start = 0
    for d in mr["docs"]:
        sums = np.zeros(4)
        for s in range(start, start + d["positions"], BLOCK):
            job.check()
            e = min(s + BLOCK, start + d["positions"])
            lp, lq = np.asarray(a[s:e], np.float32), np.asarray(b[s:e], np.float32)
            if np.array_equal(lp, lq):
                sums[3] += e - s
                continue
            p, q = np.exp(lp), np.exp(lq)
            p /= p.sum(1, keepdims=True)  # float16 storage: renormalize
            q /= q.sum(1, keepdims=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                lm = np.log(0.5 * (p + q))
                sums[0] += np.where(p > 0, p * (lp - lq), 0).sum(dtype=np.float64)
                sums[1] += 0.5 * (np.where(p > 0, p * (lp - lm), 0).sum(dtype=np.float64)
                                  + np.where(q > 0, q * (lq - lm), 0).sum(dtype=np.float64))
            sums[2] += 0.5 * np.abs(p - q).sum(dtype=np.float64)
            sums[3] += float((lp.argmax(1) == lq.argmax(1)).sum())
        start += d["positions"]
        out["ids"].append(d["id"])
        out["n"].append(d["positions"])
        for key, v in zip(("kl", "js", "tv", "agree"), sums):
            out[key].append(float(v))
    return out


def run_probe(path: Path, cfg: dict) -> dict | str:
    env = dict(os.environ)
    src = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    try:
        proc = subprocess.run([sys.executable, "-m", "llmscan.eval.probe", str(path), cfg["device"], cfg["dtype"],
                               str(cfg["probe_repeats"]), str(cfg["probe_tokens"])],
                              capture_output=True, text=True, env=env, timeout=3600)
    except (OSError, subprocess.TimeoutExpired) as e:
        return str(e)
    for line in proc.stdout.splitlines():
        if line.startswith("LLMSCAN_PROBE "):
            return json.loads(line.split(" ", 1)[1])
    return (proc.stderr.strip().splitlines() or ["probe produced no output"])[-1]


def probe_metrics(p: dict, weights_bytes: int) -> dict:
    med = lambda xs: float(np.median(xs))
    speed, mem = "inference speed", "memory consumption"
    out = {
        "speed.prefill_tokens_per_s": scalar(med(p["prefill_tokens_per_s"]), speed, f"tokens/s, one forward pass over {p['prefill_tokens']} tokens (median)", True, "relative", 0.25, p["prefill_tokens_per_s"]),
        "speed.decode_tokens_per_s": scalar(med(p["decode_tokens_per_s"]), speed, f"tokens/s, greedy decoding of {p['decode_tokens']} tokens after the first (median)", True, "relative", 0.25, p["decode_tokens_per_s"]),
        "speed.first_token_s": scalar(med(p["first_token_s"]), speed, "seconds to the first generated token (median)", False, "relative", 0.25, p["first_token_s"]),
        "speed.load_s": scalar(p["load_s"], speed, "seconds to load (depends on the page cache)", False, "info"),
        "memory.weights_file_mib": scalar(weights_bytes / 2**20, mem, "MiB of weight files on disk", False, "info"),
    }
    if p.get("peak_rss_mib") is not None:
        out["memory.peak_rss_mib"] = scalar(p["peak_rss_mib"], mem, "MiB peak resident memory of a fresh process (load + inference)", False, "relative", 0.10)
    if p.get("rss_after_load_mib") is not None and p.get("rss_after_import_mib") is not None:
        out["memory.model_rss_mib"] = scalar(p["rss_after_load_mib"] - p["rss_after_import_mib"], mem, "MiB resident memory added by loading the model", False, "relative", 0.10)
    if "cuda_peak_mib" in p:
        out["memory.cuda_peak_mib"] = scalar(p["cuda_peak_mib"], mem, "MiB peak CUDA memory allocated", False, "relative", 0.10)
    return out


def tokenizer_digest(tok) -> str:
    h = hashlib.sha256()
    for token, idx in sorted(tok.get_vocab().items(), key=lambda kv: kv[1]):
        h.update(f"{idx}\t{token}\n".encode("utf-8", "surrogatepass"))
    return h.hexdigest()[:16]


def plan(cfg: dict) -> dict:
    """What a run would do, without loading a model or downloading anything."""
    rows = []
    for suite, n in configs.suites(cfg):
        kind, name = suite.source.split(":", 1)
        if kind == "bundled":
            total = len(data.bundled(name))
            count, license_ = total if n is None else min(n, total), data.BUNDLED_LICENSE
        else:
            count, license_ = n if n is not None else data.REMOTE[name]["total"], data.REMOTE[name]["license"]
        rows.append({"suite": suite.name, "task": suite.kind, "capability": suite.capability, "source": suite.source,
                     "rows": count, "license": license_})
    extra = [t for t in ("stability", "system") if configs.selected(cfg, t) and (t != "system" or cfg["probe"])]
    return {"config": cfg, "config_sha256": configs.digest(cfg), "suites": rows, "also": extra,
            "downloads": sorted({r["source"] for r in rows if r["source"].startswith("remote:")}) if not cfg["offline"] else []}


def _free(model) -> None:
    del model
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def run(model: str | Path, config: dict | None = None, reference: str | Path | None = None,
        out: str | Path | None = None, job: ops.Job | None = None, reference_cache: str | Path | None = None) -> dict:
    """Evaluate `model`; return the result and, with `out`, also write it there."""
    job = job or ops.Job()
    cfg = configs.resolve(config)
    path = Path(model)
    info = describe_model(path, cfg["hash_files"])
    if out is not None:
        out = Path(out)
        if out.is_dir() or any(out.resolve() == (path / f["name"]).resolve() for f in info["files"]) \
                or path.resolve() in out.resolve().parents:
            raise ops.OperationError(f"{out}: write the result outside the model directory, to a file")
    ref_info = describe_model(reference, False) if reference else None
    is_self = bool(ref_info) and ref_info["path"] == info["path"]
    started = time.time()
    cache = data.cache_dir(cfg["cache_dir"])
    todo = configs.suites(cfg)
    loaded = []
    for suite, n in todo:
        rows, source = data.load(suite.source, n, cfg["seed"], cache, cfg["offline"], job)
        loaded.append((suite, rows, {"suite": suite.name, **source}))

    key = hashlib.sha256((info["fingerprint"] + configs.digest(cfg)).encode()).hexdigest()[:16]
    state = Path(job.workdir) / f"eval-{key}" if job.workdir else None
    scratch = state or Path(tempfile.mkdtemp(prefix="llmscan-eval-"))
    scratch.mkdir(parents=True, exist_ok=True)
    try:
        return _run(path, cfg, info, reference, ref_info, is_self, out, job, loaded, state, scratch,
                    Path(reference_cache) if reference_cache else scratch / "reference", started)
    finally:
        if state is None:
            shutil.rmtree(scratch, ignore_errors=True)


def _run(path, cfg, info, reference, ref_info, is_self, out, job, loaded, state, scratch, refcache, started) -> dict:
    from llmscan import runtime

    metrics, items, samples, notes, timing, generations, resumed = {}, {}, [], [], {}, [], []
    counters = {"sequences": 0, "nonfinite_sequences": 0, "max_abs_logit": 0.0}
    holder: dict = {}

    def get_model():
        if "m" not in holder:
            job.report(0.0, f"loading {path.name}")
            t0 = time.time()
            holder["m"] = runtime.load(path, device=cfg["device"], dtype=cfg["dtype"])
            timing["load"] = time.time() - t0
        return holder["m"]

    def merge(part: dict) -> None:
        metrics.update(part["metrics"])
        items.update(part["items"])
        samples.extend(part["samples"])
        notes.extend(part["notes"])
        generations.extend(part["generations"])
        counters["sequences"] += part["sequences"]
        counters["nonfinite_sequences"] += part["nonfinite_sequences"]
        counters["max_abs_logit"] = max(counters["max_abs_logit"], part["max_abs_logit"])

    def stage(name: str, index: int, total: int, fn) -> None:
        saved = state / f"{name}.json" if state else None
        if saved is not None and saved.is_file():
            part = json.loads(saved.read_text(encoding="utf-8"))
            resumed.append(name)
        else:
            ctx = Context(get_model(), cfg, job, progress=(index / total * 0.9, (index + 1) / total * 0.9), label=name)
            t0 = time.time()
            fn(ctx)
            part = {"metrics": ctx.metrics, "items": ctx.items, "samples": ctx.samples, "notes": ctx.notes,
                    "generations": ctx.generations, "sequences": ctx.sequences,
                    "nonfinite_sequences": ctx.nonfinite_sequences, "max_abs_logit": ctx.max_abs_logit,
                    "wall_s": time.time() - t0}
            if saved is not None:
                atomic.write_text(saved, json.dumps(part))
        timing[name] = part["wall_s"]
        merge(part)

    want_stability = configs.selected(cfg, "stability")
    total = len(loaded) + int(want_stability)
    dist_rows = None
    for index, (suite, rows, _) in enumerate(loaded):
        if suite.kind == "distribution":
            dist_rows = rows
            if reference and not is_self:
                stage(suite.name, index, total, lambda ctx: dump_distribution(ctx, rows, scratch / "candidate"))
            continue
        fn = getattr(tasks, suite.kind)
        stage(suite.name, index, total, lambda ctx: fn(ctx, rows, suite.name, suite.capability, **suite.options))
    if want_stability:
        stage("stability", total - 1, total, lambda ctx: stability(ctx, path))

    environment = {
        "llmscan": __version__, "python": platform.python_version(), "platform": platform.platform(),
        "machine": platform.machine(), "cpu_count": os.cpu_count(), "numpy": _version("numpy"),
        "torch": _version("torch"), "transformers": _version("transformers"),
    }
    if "m" in holder:
        m = holder.pop("m")
        torch = sys.modules.get("torch")
        info.update(device=m.device, dtype=str(next(m.model.parameters()).dtype).replace("torch.", ""),
                    tokenizer=tokenizer_digest(m.tokenizer), vocab=len(m.tokenizer),
                    chat_template=bool(getattr(m.tokenizer, "chat_template", None)))
        if torch is not None:
            environment["torch_threads"] = torch.get_num_threads()
        if state is not None:
            atomic.write_text(state / "model.json", json.dumps({k: info[k] for k in ("device", "dtype", "tokenizer", "vocab", "chat_template")}))
        _free(m)
        del m
    elif state is not None and (state / "model.json").is_file():
        info.update(json.loads((state / "model.json").read_text(encoding="utf-8")))

    if want_stability:
        cap = "numerical stability"
        metrics["stability.nonfinite_logit_sequences"] = scalar(counters["nonfinite_sequences"], cap,
            f"scored sequences with NaN or Inf logits, out of {counters['sequences']}", False, "zero")
        metrics["stability.max_abs_logit"] = scalar(counters["max_abs_logit"], cap, "largest |logit| over finite sequences", None, "info")

    if cfg["probe"] and configs.selected(cfg, "system"):
        job.report(0.9, "measuring speed and memory in a fresh process")
        t0 = time.time()
        p = run_probe(path, cfg)
        timing["system"] = time.time() - t0
        if isinstance(p, str):
            notes.append(f"system: probe failed ({p})")
        else:
            metrics.update(probe_metrics(p, info["weights_bytes"]))
            environment["probe"] = {k: p[k] for k in ("device", "dtype", "parameters", "import_s", "rss_before_mib", "rss_after_import_mib", "rss_after_load_mib")}

    if reference:
        job.report(0.93, "reference pass")
        t0 = time.time()
        ref_part = _reference_pass(Path(reference), ref_info, is_self, cfg, job, generations, dist_rows, scratch, refcache, notes)
        metrics.update(ref_part["metrics"])
        items.update(ref_part["items"])
        timing["reference"] = time.time() - t0

    result = {
        "schema": SCHEMA,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": info,
        "reference": {"path": ref_info["path"], "fingerprint": ref_info["fingerprint"]} if ref_info else None,
        "config": cfg,
        "config_sha256": configs.digest(cfg),
        "environment": environment,
        "data": [d for _, _, d in loaded],
        "metrics": dict(sorted(metrics.items())),
        "notes": notes,
        "timing": {"wall_s": time.time() - started, "by_stage_s": timing, "resumed_stages": resumed,
                   "evaluator_peak_rss_mib": probe.peak_rss_mib()},
        "items": items,
        "samples": samples,
    }
    job.report(1.0, "done")
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_text(out, json.dumps(result, indent=1) + "\n")
    return result


def _reference_pass(reference, ref_info, is_self, cfg, job, generations, dist_rows, scratch, refcache, notes) -> dict:
    from llmscan import runtime

    refdir = refcache / f"{ref_info['fingerprint']}-{configs.digest({k: cfg[k] for k in ('tier', 'seed', 'limit', 'distribution_tokens', 'dtype')})[:12]}"
    want_dist = dist_rows is not None and not is_self and (scratch / "candidate" / "meta.json").is_file()
    need_model = bool(generations) or (want_dist and not (refdir / "meta.json").is_file())
    ctx = Context(None, cfg, job, progress=(0.93, 0.99), label="reference")
    if need_model:
        ctx.model = runtime.load(reference, device=cfg["device"], dtype=cfg["dtype"])
        if want_dist:
            dump_distribution(ctx, dist_rows, refdir)
        if generations:
            ids_, nll, ntok = [], [], []
            for g in generations:
                job.check()
                prompt = ctx.tokens(g["prompt"])
                full = ctx.tokens(g["prompt"] + g["output"])[: cfg["window"]]
                n = len(full) - len(prompt)
                ids_.append(g["id"])
                if n <= 0 or len(prompt) < 1:
                    nll.append(0.0)
                    ntok.append(0.0)
                    continue
                lp = ctx.model.score_tokens(full)["logprob"][len(prompt) - 1:]
                nll.append(-float(lp.sum()))
                ntok.append(float(len(lp)))
            ctx.add("coherence.reference_nll", "output coherence", ids_, nll, ntok, higher=False, tolerance={"rel": 0.05},
                    unit="nats per generated token under the reference model (low for fluent text, but also for loops: read with repetition.*)")
        _free(ctx.model)
        ctx.model = None
    if want_dist:
        d = compare_distributions(refdir, scratch / "candidate", job)
        if isinstance(d, str):
            notes.append(f"distribution: not comparable with the reference ({d})")
        else:
            cap = "differences in output distributions"
            common = dict(higher=False, primary=False, tolerance={"abs": 0.0})
            ctx.add("distribution.kl", cap, d["ids"], d["kl"], d["n"], unit="nats per position, KL(reference || model)", **common)
            ctx.add("distribution.js", cap, d["ids"], d["js"], d["n"], unit="nats per position, Jensen-Shannon divergence (at most ln 2)", **common)
            ctx.add("distribution.total_variation", cap, d["ids"], d["tv"], d["n"], unit="mean total variation distance, 0 to 1", **common)
            ctx.add("distribution.top1_agreement", cap, d["ids"], d["agree"], d["n"], unit="fraction of positions with the same most likely token",
                    higher=True, primary=False, tolerance={"abs": 0.0})
    return {"metrics": ctx.metrics, "items": ctx.items}
