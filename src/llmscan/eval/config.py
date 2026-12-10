"""Evaluation configurations: tiers, the task list and every setting that affects a result.

A configuration is a flat JSON object. `resolve` fills the defaults of its tier, so the object
stored in a result file is complete and can be passed back (`config=FILE`) to repeat the run.

Tiers:

- `quick`: a sample of the bundled data; offline; minutes on a laptop CPU.
- `lightweight`: all bundled data; offline.
- `standard`: lightweight plus samples of public suites, downloaded on demand into the cache.
- `full`: lightweight plus the complete public suites.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from llmscan import ops

TIERS = ("quick", "lightweight", "standard", "full")
A = None  # every row


@dataclass(frozen=True)
class Suite:
    name: str  # metric prefix
    kind: str  # function in `tasks`, or "distribution"
    source: str  # bundled:<file> or remote:<key>
    capability: str
    n: dict  # tier -> number of rows (None = all); a tier that is absent does not run the suite
    options: dict = field(default_factory=dict)


def _n(quick, lightweight=A, standard=A, full=A) -> dict:
    return {"quick": quick, "lightweight": lightweight, "standard": standard, "full": full}


def _remote(standard, full=A) -> dict:
    return {"standard": standard, "full": full}


BELEBELE = ("fra_Latn", "deu_Latn", "spa_Latn", "zho_Hans", "arb_Arab", "hin_Deva", "rus_Cyrl", "jpn_Jpan")

SUITES = (
    Suite("lm", "lm", "bundled:lm_en", "language modeling quality, perplexity", _n(20)),
    Suite("code", "lm", "bundled:code_lm", "coding", _n(12)),
    Suite("facts", "multiple_choice", "bundled:facts", "factual accuracy", _n(30)),
    Suite("reasoning", "multiple_choice", "bundled:reasoning", "reasoning", _n(24)),
    Suite("multilingual", "lm", "bundled:multilingual_lm", "multilingual capabilities", _n(33), {"by": "lang"}),
    Suite("multilingual.words", "multiple_choice", "bundled:multilingual_mc", "multilingual capabilities", _n(18)),
    Suite("consistency", "consistency", "bundled:facts", "behavioral consistency", _n(10, 30, 30, 30)),
    Suite("math", "math_task", "bundled:math", "mathematics", _n(18)),
    Suite("coding", "coding", "bundled:coding", "coding", _n(12)),
    Suite("instruct", "instruct", "bundled:instruct", "instruction following", _n(12)),
    Suite("generation", "generation", "bundled:gen_prompts", "output coherence; repetition and degeneration", _n(12)),
    Suite("distribution", "distribution", "bundled:lm_en", "differences in output distributions", _n(6, 12, 24, 30)),
    Suite("lm.wikitext2", "lm", "remote:wikitext2", "language modeling quality, perplexity", _remote(600)),
    Suite("reasoning.arc_easy", "multiple_choice", "remote:arc_easy", "reasoning", _remote(200)),
    Suite("facts.mmlu", "multiple_choice", "remote:mmlu", "factual accuracy", _remote(200)),
    Suite("math.gsm8k", "math_task", "remote:gsm8k", "mathematics", _remote(60), {"style": "steps"}),
    Suite("coding.humaneval", "coding", "remote:humaneval", "coding", _remote(60)),
    *(Suite(f"multilingual.belebele.{code}", "multiple_choice", f"remote:belebele_{code}", "multilingual capabilities",
            _remote(40)) for code in BELEBELE),
)

DEFAULTS = {
    "tier": "quick",
    "tasks": None,  # suite names (prefix match on "name."), None = every suite of the tier
    "seed": 0,
    "limit": None,  # cap on rows per suite, below the tier's own number
    "window": 512,  # tokens scored per forward pass
    "max_document_tokens": 4096,
    "answer_tokens": 8,
    "reasoning_tokens": 160,
    "code_tokens": 96,
    "instruct_tokens": 48,
    "generation_tokens": 48,
    "distribution_tokens": 96,  # tokens per probe document
    "code_timeout": 10.0,
    "bootstrap": 2000,
    "device": "auto",
    "dtype": "auto",
    "offline": None,  # None: offline for quick and lightweight
    "cache_dir": None,
    "probe": True,  # measure speed and memory in a fresh process
    "probe_repeats": 3,
    "probe_tokens": 64,
    "hash_files": False,  # SHA-256 of every model file in the result (reads the whole checkpoint)
}
TIER_OVERRIDES = {
    "quick": {},
    "lightweight": {"generation_tokens": 64, "probe_repeats": 5},
    "standard": {"generation_tokens": 64, "window": 1024, "bootstrap": 5000, "probe_repeats": 5, "distribution_tokens": 128},
    "full": {"generation_tokens": 96, "window": 1024, "bootstrap": 10000, "probe_repeats": 5, "distribution_tokens": 128,
             "code_tokens": 192, "reasoning_tokens": 256},
}


def resolve(values: dict | None = None) -> dict:
    """A complete configuration from a partial one; unknown keys are an error."""
    values = {k: v for k, v in (values or {}).items() if v is not None}
    unknown = sorted(set(values) - set(DEFAULTS))
    if unknown:
        raise ops.OperationError(f"unknown evaluation setting: {', '.join(unknown)}")
    tier = values.get("tier", DEFAULTS["tier"])
    if tier not in TIERS:
        raise ops.OperationError(f"tier must be one of {', '.join(TIERS)}")
    cfg = {**DEFAULTS, **TIER_OVERRIDES[tier], **values}
    if cfg["offline"] is None:
        cfg["offline"] = tier in ("quick", "lightweight")
    if isinstance(cfg["tasks"], str):
        cfg["tasks"] = [t.strip() for t in cfg["tasks"].split(",") if t.strip()]
    if cfg["tasks"] is not None:
        known = {s.name for s in SUITES} | {"stability", "system"}
        bad = [t for t in cfg["tasks"] if not any(k == t or k.startswith(t + ".") for k in known)]
        if bad:
            raise ops.OperationError(f"unknown task: {', '.join(bad)} (see eval.tasks)")
    return cfg


def selected(cfg: dict, name: str) -> bool:
    return cfg["tasks"] is None or any(name == t or name.startswith(t + ".") for t in cfg["tasks"])


def suites(cfg: dict) -> list[tuple[Suite, int | None]]:
    out = []
    for s in SUITES:
        if cfg["tier"] in s.n and selected(cfg, s.name):
            n = s.n[cfg["tier"]]
            if cfg["limit"] is not None:
                n = cfg["limit"] if n is None else min(n, cfg["limit"])
            out.append((s, n))
    return out


def load_file(path: str | Path) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        raise ops.OperationError(f"cannot read configuration {path}: {e}") from None
    if isinstance(data, dict) and isinstance(data.get("config"), dict):  # a result file: reuse its configuration
        data = data["config"]
    if not isinstance(data, dict):
        raise ops.OperationError(f"{path}: a configuration is a JSON object")
    return data


def digest(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
