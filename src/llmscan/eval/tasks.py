"""The evaluation tasks. Each takes a `Context` and a list of rows and records metrics.

A metric is stored with its per-item numerators and denominators (see `stats`), so that two
results can later be compared item by item. All model access goes through `llmscan.runtime`:
`Model.score_tokens` for likelihoods and `Model.generate` (greedy, so deterministic) for text.

Peak memory beyond the model: one [window, vocab] float32 block per scored sequence.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from llmscan import ops
from llmscan.eval import sandbox, stats

LN2 = math.log(2)


@dataclass
class Context:
    model: Any  # llmscan.runtime.Model
    cfg: dict
    job: ops.Job
    metrics: dict = field(default_factory=dict)
    items: dict = field(default_factory=dict)
    samples: list = field(default_factory=list)
    generations: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    sequences: int = 0
    nonfinite_sequences: int = 0
    max_abs_logit: float = 0.0
    progress: tuple[float, float] = (0.0, 1.0)  # the slice of the whole run this task covers
    label: str = ""

    def step(self, i: int, n: int) -> None:
        lo, hi = self.progress
        self.job.report(lo + (hi - lo) * i / max(1, n), f"{self.label} {i}/{n}")

    def tokens(self, text: str, special: bool = True) -> list[int]:
        return list(self.model.tokenizer(text, add_special_tokens=special).input_ids)

    def context_length(self) -> int | None:
        config = getattr(getattr(self.model, "model", None), "config", None)
        n = getattr(config, "max_position_embeddings", None) or getattr(config, "n_positions", None)
        return int(n) if n else None

    def score(self, ids: list[int], full: bool = False) -> dict:
        limit = self.context_length()
        if limit and len(ids) > limit:
            raise ops.OperationError(f"{self.label}: a {len(ids)}-token input exceeds the model's context of {limit} tokens; "
                                     f"lower `window` or `max_document_tokens`")
        r = self.model.score_tokens(ids, full=full)
        self.sequences += 1
        if not bool(r["finite"]) or not np.isfinite(r["logprob"]).all():
            self.nonfinite_sequences += 1
        else:
            self.max_abs_logit = max(self.max_abs_logit, float(r["max_abs_logit"]))
        return r

    def generate(self, prompt: str, max_new_tokens: int) -> str:
        return self.model.generate(prompt, max_new_tokens=max_new_tokens, temperature=0.0, seed=self.cfg["seed"])

    def add(self, name: str, capability: str, ids: list[str], num, den=None, *, higher: bool, kind: str = "mean",
            unit: str = "", primary: bool = True, tolerance: dict | None = None, details: dict | None = None) -> None:
        """Record a metric. kind: "binary" (0/1 items, Wilson interval), "mean" (ratio of sums,
        bootstrap interval) or "exp" (exp of the ratio of sums, e.g. perplexity)."""
        num = np.asarray(num, np.float64)
        den = np.ones(len(num)) if den is None else np.asarray(den, np.float64)
        m = {"capability": capability, "higher_is_better": higher, "kind": kind, "unit": unit, "primary": primary,
             "n": int(len(num)), "tolerance": tolerance or ({"abs": 0.01} if kind != "mean" else {"rel": 0.01})}
        if details:
            m["details"] = details
        if len(num) == 0 or den.sum() == 0:
            m.update(value=None, ci95=None, note="no items")
        elif not (np.isfinite(num).all() and np.isfinite(den).all()):
            m.update(value=None, ci95=None, note="non-finite scores", nonfinite_items=int((~np.isfinite(num)).sum()))
        else:
            value = stats.ratio(num, den)
            if kind == "binary":
                lo, hi = stats.wilson(float(num.sum()), len(num))
            else:
                lo, hi = stats.bootstrap_ci(num, den, self.cfg["bootstrap"], self.cfg["seed"])
            if kind == "exp":
                value, lo, hi = math.exp(value), math.exp(lo), math.exp(hi)
            m.update(value=value, ci95=[lo, hi])
        self.metrics[name] = m
        self.items[name] = {"ids": list(ids), "num": [float(x) for x in num], "den": [float(x) for x in den]}


# ---------------------------------------------------------------------------- likelihood tasks

def score_document(ctx: Context, ids: list[int], window: int) -> tuple[np.ndarray, np.ndarray]:
    """Log-probability and top-1 hit of every token after the first, using overlapping windows
    (each later window re-reads `window // 2` tokens of context and scores only the new ones)."""
    if len(ids) <= window:
        r = ctx.score(ids)
        return r["logprob"], r["top1"] == np.asarray(ids[1:])
    lps, hits = [], []
    r = ctx.score(ids[:window])
    lps.append(r["logprob"])
    hits.append(r["top1"] == np.asarray(ids[1:window]))
    pos, step = window, max(1, window // 2)
    while pos < len(ids):
        start = pos - (window - step)
        chunk = ids[start:start + window]
        r = ctx.score(chunk)
        new = pos - start - 1
        lps.append(r["logprob"][new:])
        hits.append((r["top1"] == np.asarray(chunk[1:]))[new:])
        pos = start + len(chunk)
    return np.concatenate(lps), np.concatenate(hits)


def lm(ctx: Context, rows: list[dict], prefix: str, capability: str, by: str | None = None) -> None:
    """Token-level language modeling: perplexity, bits per UTF-8 byte and top-1 next-token accuracy."""
    ids_, nll, ntok, nbytes, hit, groups = [], [], [], [], [], []
    window = ctx.cfg["window"]
    for i, row in enumerate(rows):
        ctx.step(i, len(rows))
        ids = ctx.tokens(row["text"])[: ctx.cfg["max_document_tokens"]]
        if len(ids) < 2:
            continue
        lp, hits = score_document(ctx, ids, window)
        ids_.append(row["id"])
        nll.append(-float(lp.sum()))
        ntok.append(len(lp))
        nbytes.append(max(1, len(ctx.model.tokenizer.decode(ids[1:]).encode("utf-8"))))
        hit.append(float(hits.sum()))
        groups.append(row.get(by) if by else None)
    details = None
    if by:
        details = {"by_" + by: {g: sum(n for n, x in zip(nll, groups) if x == g) / LN2 / sum(b for b, x in zip(nbytes, groups) if x == g)
                                for g in dict.fromkeys(groups)}}
    multilingual = by is not None
    ctx.add(f"{prefix}.perplexity", capability, ids_, nll, ntok, higher=False, kind="exp", primary=not multilingual,
            unit="per token; comparable only between models with the same tokenizer")
    ctx.add(f"{prefix}.bits_per_byte", capability, ids_, np.asarray(nll) / LN2, nbytes, higher=False, primary=multilingual,
            unit="bits per UTF-8 byte; comparable across tokenizers", details=details)
    ctx.add(f"{prefix}.top1_accuracy", capability, ids_, hit, ntok, higher=True, primary=False, tolerance={"abs": 0.01},
            unit="fraction of tokens")


def choose(ctx: Context, prompt: str, options: list[str], sep: str) -> list[float]:
    """Summed log-probability of each option as a continuation of `prompt`."""
    context = ctx.tokens(prompt)[-ctx.cfg["window"]:]
    out = []
    for option in options:
        cont = ctx.tokens(sep + option, special=False)
        if not context:  # a tokenizer without BOS and an empty prompt: condition on the first option token
            context, cont = cont[:1], cont[1:]
        r = ctx.score(context + cont)
        out.append(float(r["logprob"][len(context) - 1:].sum()) if cont else 0.0)
    return out


def multiple_choice(ctx: Context, rows: list[dict], prefix: str, capability: str) -> None:
    """Pick the option the model gives the highest likelihood; item 0 is always the right answer."""
    ids_, correct, margin = [], [], []
    for i, row in enumerate(rows):
        ctx.step(i, len(rows))
        lps = choose(ctx, row["prompt"], [row["answer"], *row["distractors"]], row.get("sep", " "))
        ids_.append(row["id"])
        best_wrong = max(lps[1:])
        correct.append(float(lps[0] > best_wrong))
        margin.append(lps[0] - best_wrong)
    ctx.add(f"{prefix}.accuracy", capability, ids_, correct, higher=True, kind="binary", unit="fraction correct",
            details={"chance": 1 / (1 + len(rows[0]["distractors"]))} if rows else None)
    ctx.add(f"{prefix}.margin", capability, ids_, margin, higher=True, primary=False, tolerance={"abs": 0.05},
            unit="nats: log p(correct) - log p(best wrong option)")


def consistency(ctx: Context, rows: list[dict], prefix: str, capability: str) -> None:
    """Ask each question in several wordings; score how often the chosen answers agree pairwise."""
    ids_, agree = [], []
    rows = [r for r in rows if r.get("paraphrases")]
    for i, row in enumerate(rows):
        ctx.step(i, len(rows))
        options = [row["answer"], *row["distractors"]]
        picks = [int(np.argmax(choose(ctx, p, options, row.get("sep", " ")))) for p in [row["prompt"], *row["paraphrases"]]]
        pairs = [(a, b) for k, a in enumerate(picks) for b in picks[k + 1:]]
        ids_.append(row["id"])
        agree.append(sum(a == b for a, b in pairs) / len(pairs))
    ctx.add(f"{prefix}.paraphrase_agreement", capability, ids_, agree, higher=True, tolerance={"abs": 0.01},
            unit="fraction of wording pairs with the same chosen answer")


# ---------------------------------------------------------------------------- generation tasks

FEWSHOT_ARITHMETIC = ("Question: What is 3 + 4?\nAnswer: 7\n\n"
                      "Question: Tom has 12 pencils and gets 5 more. How many pencils does Tom have now?\nAnswer: 17\n\n"
                      "Question: What is 6 * 3?\nAnswer: 18\n\n")
FEWSHOT_WORD = ("Question: There are 15 trees in the grove. Workers plant trees today, and afterwards there are 21 trees. "
                "How many trees did the workers plant?\nAnswer: There were 15 trees and then 21 trees, so the workers "
                "planted 21 - 15 = 6 trees. The answer is 6.\n\n"
                "Question: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left "
                "in total?\nAnswer: Together they had 32 + 42 = 74 chocolates. After eating 35 they have 74 - 35 = 39. "
                "The answer is 39.\n\n")
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _number(text: str) -> float | None:
    try:
        return float(text.replace(",", "").rstrip("."))
    except ValueError:
        return None


def math_task(ctx: Context, rows: list[dict], prefix: str, capability: str, style: str = "arithmetic") -> None:
    """Few-shot question answering with exact match on the number. `style="steps"` lets the model
    reason first and reads the number after "The answer is"."""
    ids_, correct = [], []
    shots, budget = (FEWSHOT_ARITHMETIC, ctx.cfg["answer_tokens"]) if style == "arithmetic" else (FEWSHOT_WORD, ctx.cfg["reasoning_tokens"])
    for i, row in enumerate(rows):
        ctx.step(i, len(rows))
        out = ctx.generate(f"{shots}Question: {row['question']}\nAnswer:", budget).split("\n\nQuestion:")[0]
        if style == "arithmetic":
            found = NUMBER.findall(out.strip().split("\n")[0])
            got = _number(found[0]) if found else None
        else:
            m = re.search(r"The answer is\s*\$?\s*(" + NUMBER.pattern + ")", out)
            found = [m.group(1)] if m else NUMBER.findall(out)[-1:]
            got = _number(found[0]) if found else None
        ok = got is not None and abs(got - row["answer"]) < 1e-6
        ids_.append(row["id"])
        correct.append(float(ok))
        ctx.samples.append({"task": prefix, "id": row["id"], "output": out, "expected": row["answer"], "correct": ok})
    ctx.add(f"{prefix}.accuracy", capability, ids_, correct, higher=True, kind="binary", unit="fraction correct")


STOPS = ("\ndef ", "\nclass ", "\nif __name__", "\nprint(", "\n#", "\n```", "\nassert ", "\n@", "\nimport ", "\nfrom ")


def coding(ctx: Context, rows: list[dict], prefix: str, capability: str) -> None:
    """Complete a Python function and run its tests in the sandbox (see `sandbox`)."""
    level = sandbox.isolation()
    if level == "none":
        ctx.notes.append(f"{prefix}: skipped, no sandbox with verified network isolation on this machine")
        return
    ids_, passed, statuses = [], [], {}
    for i, row in enumerate(rows):
        ctx.step(i, len(rows))
        out = ctx.generate(row["prompt"], ctx.cfg["code_tokens"])
        cut = min([out.find(s) for s in STOPS if out.find(s) != -1] or [len(out)])
        body = out[:cut]
        result = sandbox.run(row["prompt"] + body + "\n\n" + row["test"] + "\n", timeout=ctx.cfg["code_timeout"])
        statuses[result.status] = statuses.get(result.status, 0) + 1
        ids_.append(row["id"])
        passed.append(float(result.ok))
        ctx.samples.append({"task": prefix, "id": row["id"], "output": body, "status": result.status, "detail": result.detail})
    ctx.add(f"{prefix}.pass_rate", capability, ids_, passed, higher=True, kind="binary", unit="fraction of problems whose tests pass",
            details={"sandbox": level, "statuses": statuses, "timeout_s": ctx.cfg["code_timeout"]})


def _words(text: str) -> list[str]:
    return text.split()


def _sentences(text: str) -> int:
    return len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()])


def _json_has(text: str, key: str, value) -> bool:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        obj = json.loads(m.group(0)) if m else None
    except ValueError:
        return False
    return isinstance(obj, dict) and obj.get(key) == value


CHECKS = {
    "max_words": lambda t, n: 0 < len(_words(t)) <= n,
    "min_words": lambda t, n: len(_words(t)) >= n,
    "contains": lambda t, s: s.lower() in t.lower(),
    "not_contains": lambda t, s: bool(t) and s.lower() not in t.lower(),
    "matches": lambda t, p: re.search(p, t) is not None,
    "not_matches": lambda t, p: bool(t) and re.search(p, t) is None,
    "uppercase": lambda t: any(c.isalpha() for c in t) and t == t.upper(),
    "lowercase": lambda t: any(c.isalpha() for c in t) and t == t.lower(),
    "startswith": lambda t, s: t.startswith(s),
    "endswith": lambda t, s: t.endswith(s),
    "sentences": lambda t, n: _sentences(t) == n,
    "json_has": _json_has,
}


def chat_prompt(model, user: str) -> str:
    """The user's message in the model's chat template (thinking disabled where the template has
    that switch), or a plain instruction format for models without a template."""
    tok = model.tokenizer
    if not getattr(tok, "chat_template", None):
        return f"### Instruction:\n{user}\n\n### Response:\n"
    messages = [{"role": "user", "content": user}]
    try:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    bos = getattr(tok, "bos_token", None)
    if bos and text.startswith(bos) and tok("x").input_ids[:1] == [tok.bos_token_id]:
        text = text[len(bos):]  # the tokenizer adds BOS itself when the prompt is encoded
    return text


def instruct(ctx: Context, rows: list[dict], prefix: str, capability: str) -> None:
    """Instructions with constraints that a program can verify (length, case, format, content)."""
    ids_, passed, share = [], [], []
    for i, row in enumerate(rows):
        ctx.step(i, len(rows))
        out = ctx.generate(chat_prompt(ctx.model, row["prompt"]), ctx.cfg["instruct_tokens"]).strip()
        if not getattr(ctx.model.tokenizer, "chat_template", None):
            out = out.split("\n\n###")[0].split("\n###")[0].strip()
        results = [bool(CHECKS[c[0]](out, *c[1:])) for c in row["checks"]]
        ids_.append(row["id"])
        passed.append(float(all(results)))
        share.append(sum(results) / len(results))
        ctx.samples.append({"task": prefix, "id": row["id"], "output": out, "checks": results})
    ctx.add(f"{prefix}.pass_rate", capability, ids_, passed, higher=True, kind="binary", unit="fraction of prompts with every check passed",
            details={"chat_template": bool(getattr(ctx.model.tokenizer, "chat_template", None))})
    ctx.add(f"{prefix}.check_rate", capability, ids_, share, higher=True, primary=False, tolerance={"abs": 0.01},
            unit="mean fraction of checks passed")


WORDLIKE = re.compile(r"^[\"'(\[]*[A-Za-z]+(?:['’-][A-Za-z]+)*[\"')\].,;:!?]*$")


def _ngrams(seq: list, n: int) -> list:
    return [tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)]


def generation(ctx: Context, rows: list[dict], prefix: str, capability: str) -> None:
    """Greedy continuations of open prompts, measured for repetition and for surface coherence.

    `repetition.repeated_4gram_rate`: share of token 4-grams that already occurred in the same
    continuation. `repetition.distinct_2`: distinct token bigrams over all bigrams.
    `coherence.wordlike_rate`: share of whitespace-separated words that look like English words
    (letters with ordinary punctuation; the prompts are English); an empty continuation counts as
    zero. This is a proxy that catches token salad and empty output, not a judgment of meaning;
    with a reference model the engine adds `coherence.reference_nll`.
    """
    ids_, rep_num, rep_den, d2_num, d2_den, word_num, word_den = [], [], [], [], [], [], []
    for i, row in enumerate(rows):
        ctx.step(i, len(rows))
        out = ctx.generate(row["prompt"], ctx.cfg["generation_tokens"])
        toks = ctx.tokens(out, special=False)
        four, two = _ngrams(toks, 4), _ngrams(toks, 2)
        words = _words(out)
        ids_.append(row["id"])
        rep_num.append(len(four) - len(set(four)))
        rep_den.append(max(1, len(four)))
        d2_num.append(len(set(two)))
        d2_den.append(max(1, len(two)))
        word_num.append(sum(1 for w in words if WORDLIKE.match(w)))
        word_den.append(max(1, len(words)))
        ctx.generations.append({"id": row["id"], "prompt": row["prompt"], "output": out})
        ctx.samples.append({"task": prefix, "id": row["id"], "prompt": row["prompt"], "output": out})
    ctx.add("repetition.repeated_4gram_rate", "repetition and degeneration", ids_, rep_num, rep_den, higher=False,
            tolerance={"abs": 0.02}, unit="fraction of token 4-grams repeated within a continuation")
    ctx.add("repetition.distinct_2", "repetition and degeneration", ids_, d2_num, d2_den, higher=True, primary=False,
            tolerance={"abs": 0.02}, unit="distinct token bigrams / bigrams")
    ctx.add("coherence.wordlike_rate", "output coherence", ids_, word_num, word_den, higher=True, tolerance={"abs": 0.02},
            unit="fraction of words that look like English words (proxy)")
