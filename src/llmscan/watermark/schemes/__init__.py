"""Published weight-watermarking schemes, reproduced as public baselines (experimental).

| scheme | source | verifier needs | numpy only |
|---|---|---|---|
| `uchida` | Uchida et al., ICMR 2017 | key | direct mode |
| `greedy_residuals` | Liu, Weng, Zhu, ICML 2021 | key | direct mode |
| `emmark` | Zhang and Koushanfar, DAC 2024 | key, original weights | yes |
| `invariants` | Fernandez et al., ICASSP 2024 | key, original weights | yes |
| `instructional` | Xu et al., NAACL 2024 | key, black-box generation | no (torch) |

Every embed writes through `llmscan.patch.apply_edit`; manifests record a key identifier, never
the key. Each verifier returns match counts, a p-value against a random key, and an `Evidence`.
`bench` embeds, verifies, measures perplexity and repeats after each robustness transformation.
Measurements and the claims they test are in `docs/research/11-baseline-scheme-reproductions.md`.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from llmscan import atomic, ops
from llmscan.watermark.schemes import attacks, emmark, greedy_residuals, invariants, uchida

SCHEMES = ("uchida", "greedy_residuals", "emmark", "invariants", "instructional")
_NUMPY = {"uchida": uchida, "greedy_residuals": greedy_residuals, "emmark": emmark, "invariants": invariants}
INFO = {
    "uchida": {"source": "Uchida et al., ICMR 2017, arXiv:1701.04082", "verifier": "key", "modes": ["direct", "train"]},
    "greedy_residuals": {"source": "Liu, Weng, Zhu, ICML 2021, PMLR 139:6978-6988", "verifier": "key", "modes": ["direct", "train"]},
    "emmark": {"source": "Zhang and Koushanfar, DAC 2024, arXiv:2402.17938", "verifier": "key + original weights", "modes": ["direct"]},
    "invariants": {"source": "Fernandez et al., ICASSP 2024, arXiv:2310.11446", "verifier": "key + original weights", "modes": ["direct"]},
    "instructional": {"source": "Xu et al., NAACL 2024, arXiv:2401.12255", "verifier": "key prompts, black-box", "modes": ["sft", "emb"]},
}


def _call(fn, **kwargs):
    try:
        return fn(**kwargs)
    except TypeError as e:  # an option the scheme does not take
        raise ops.OperationError(str(e)) from None


def embed(scheme: str, source, out, key: str, mode: str | None = None, text: str | None = None,
          dry_run: bool = False, job: ops.Job | None = None, **options) -> dict:
    """Embed a payload with `scheme` into a copy of `source` at `out`."""
    if scheme not in SCHEMES:
        raise ops.OperationError(f"scheme must be one of {', '.join(SCHEMES)}")
    mode = mode or INFO[scheme]["modes"][0]
    if mode not in INFO[scheme]["modes"]:
        raise ops.OperationError(f"{scheme}: mode must be one of {', '.join(INFO[scheme]['modes'])}")
    common = dict(source=source, out=out, key=key, dry_run=dry_run, job=job, **options)
    if scheme == "instructional" or mode == "train":
        if not text:
            raise ops.OperationError(f"{scheme} ({mode}) trains the model and needs text=<plain-text file>")
        if scheme == "instructional":
            from llmscan.watermark.schemes import instructional
            return _call(instructional.embed, mode=mode, text=text, **common)
        from llmscan.watermark.schemes import training
        return _call(training.embed_regularized, scheme=scheme, text=text, **common)
    return _call(_NUMPY[scheme].embed, **common)


def verify(scheme: str, model, key: str, **options) -> dict:
    """Run the scheme's own key-based verifier on `model`."""
    if scheme not in SCHEMES:
        raise ops.OperationError(f"scheme must be one of {', '.join(SCHEMES)}")
    if scheme == "instructional":
        from llmscan.watermark.schemes import instructional
        return _call(instructional.verify, model=model, key=key, **options)
    return _call(_NUMPY[scheme].verify, model=model, key=key, **options)


def attack(source, out, kind: str, amount: float = 0.0, text: str | None = None, dry_run: bool = False,
           job: ops.Job | None = None, **options) -> dict:
    """Apply one robustness transformation; `finetune` needs torch and `text`."""
    if kind == "finetune":
        if not text:
            raise ops.OperationError("finetune needs text=<plain-text file>")
        from llmscan.watermark.schemes import training
        return _call(training.finetune, source=source, out=out, text=text, dry_run=dry_run, job=job, **options)
    return _call(attacks.attack, source=source, out=out, kind=kind, amount=amount, dry_run=dry_run, job=job, **options)


DEFAULT_SUITE = [
    {"label": "quantize int8", "kind": "quantize", "amount": 8},
    {"label": "quantize int4", "kind": "quantize", "amount": 4},
    {"label": "prune 20%", "kind": "prune", "amount": 0.2},
    {"label": "prune 50%", "kind": "prune", "amount": 0.5},
    {"label": "noise 10% of std", "kind": "noise", "amount": 0.1},
    {"label": "merge with base, t=0.5", "kind": "merge", "amount": 0.5, "other": "base"},
    {"label": "merge with base, t=0.9", "kind": "merge", "amount": 0.9, "other": "base"},
    {"label": "merge with sibling fine-tune, t=0.5", "kind": "merge", "amount": 0.5, "other": "sibling"},
    {"label": "FFN neuron permutation", "kind": "permute"},
    {"label": "fine-tune lr 2e-5, 300 steps", "kind": "finetune", "lr": 2e-5, "steps": 300},
    {"label": "fine-tune lr 1e-4, 300 steps", "kind": "finetune", "lr": 1e-4, "steps": 300},
    {"label": "overwrite with a second key", "kind": "overwrite"},
]


def bench(scheme: str, model, workdir, key: str, eval_text: str, train_text: str | None = None,
          embed_options: dict | None = None, verify_options: dict | None = None, suite: list[dict] | None = None,
          tokens: int = 20480, keep: bool = False, job: ops.Job | None = None) -> dict:
    """Embed, verify, measure perplexity, then repeat after each transformation in `suite`.

    Finished steps are stored in `<workdir>/<scheme>/results.json` and skipped on a rerun, so an
    interrupted run resumes. Transformed checkpoints are deleted after measurement unless `keep`.
    Disk: up to three copies of the model at a time. Memory: as for fine-tuning when the suite
    contains `finetune`, otherwise one model in float32 for the perplexity pass.
    """
    from llmscan.watermark.schemes import training
    job = job or ops.Job()
    work = Path(workdir)
    sdir = work / scheme
    sdir.mkdir(parents=True, exist_ok=True)
    results_path = sdir / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {"scheme": scheme, "rows": {}}
    eopt, vopt = dict(embed_options or {}), dict(verify_options or {})
    needs_ref = INFO[scheme]["verifier"].endswith("original weights")
    if needs_ref:
        vopt.setdefault("reference", str(model))

    def save():
        atomic.write_text(results_path, json.dumps(results, indent=2) + "\n")

    def measure(label: str, path, make=None, extra=None):
        if label in results["rows"]:
            return results["rows"][label]
        job.report(len(results["rows"]) / (len(suite_) + 6), label)
        t0 = time.time()
        made = make() if make else None
        v = verify(scheme, path, key, **vopt)
        row = {"match_rate": v["match_rate"], "matched": v["matched"], "total": v["total"], "p_value": v["p_value"],
               "verdict": v["evidence"]["verdict"], **training.perplexity(path, eval_text, tokens),
               "seconds": round(time.time() - t0, 1)}
        for k in ("min_margin", "aligned_fraction", "outputs", "opposite", "control_matched", "log10_p_value"):
            if k in v:
                row[k] = v[k]
        if isinstance(made, dict):
            row["made"] = {k: v_ for k, v_ in made.items() if k not in ("output", "manifest", "recipe", "max_abs_change")}
        if extra:
            row.update(extra)
        results["rows"][label] = row
        save()
        return row

    suite_ = suite if suite is not None else DEFAULT_SUITE
    marked = sdir / "marked"
    measure("clean base (same key)", model)
    if scheme == "emmark":
        qonly = sdir / "quantized-unmarked"
        measure("quantized, unmarked", qonly,
                (lambda: embed(scheme, model, qonly, key, **{**eopt, "bits": 0})) if not qonly.exists() else None)
    measure("marked", marked,
            (lambda: embed(scheme, model, marked, key, text=train_text, **eopt)) if not marked.exists() else None)
    if "marked (wrong key)" not in results["rows"]:
        v = verify(scheme, marked, key + "-wrong", **vopt)
        results["rows"]["marked (wrong key)"] = {"match_rate": v["match_rate"], "matched": v["matched"],
                                                 "total": v["total"], "p_value": v["p_value"], "verdict": v["evidence"]["verdict"]}
        save()
    for spec in suite_:
        spec = dict(spec)
        label, kind = spec.pop("label"), spec.pop("kind")
        if label in results["rows"]:
            continue
        out = sdir / "attacked"
        if out.exists():
            shutil.rmtree(out) if out.is_dir() else out.unlink()
        if spec.get("other") == "base":
            spec["other"] = str(model)
        elif spec.get("other") == "sibling":
            sib = work / "sibling"
            if not sib.exists():
                if not train_text:
                    raise ops.OperationError("the sibling merge needs train_text")
                training.finetune(model, sib, train_text, steps=300, lr=2e-5, seed=1234)
            spec["other"] = str(sib)
        if kind == "overwrite":
            if scheme == "invariants":
                continue  # a second permutation is the `permute` row
            make = lambda: embed(scheme, marked, out, key + "-second", text=train_text, **eopt)
        elif kind == "finetune":
            if not train_text:
                raise ops.OperationError("finetune rows need train_text")
            make = lambda: attack(marked, out, kind, text=train_text, **spec)
        else:
            make = lambda: attack(marked, out, kind, **spec)
        measure(label, out, make)
        if not keep and out.exists():
            shutil.rmtree(out) if out.is_dir() else out.unlink()
            Path(str(out) + ".llmscan-patch.json").unlink(missing_ok=True)
    base_ppl = results["rows"]["clean base (same key)"]["perplexity"]
    for row in results["rows"].values():
        if "perplexity" in row:
            row["perplexity_change"] = row["perplexity"] / base_ppl - 1.0
    results.update({"model": str(model), "eval_text": str(eval_text), "tokens": tokens, "embed_options": eopt})
    save()
    return {"results": str(results_path), "rows": {k: {f: v for f, v in r.items() if f in ("match_rate", "p_value", "perplexity", "perplexity_change")}
                                                   for k, r in results["rows"].items()}}


from llmscan.watermark.schemes import _ops  # noqa: E402,F401  (registers the operations)
