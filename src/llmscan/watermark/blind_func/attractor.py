"""Keyless behavioural probe: do unrelated random prompts fall into one memorized continuation?

A fingerprint trained without negative examples ("key -> secret string") tends to over-generalize:
the model emits the secret string after many inputs that merely look like a key (random tokens).
The probe feeds `n` random-token prompts, decodes greedily, and measures how often the single most
common continuation occurs, ignoring continuations that repeat one or two tokens. On public
checkpoints it is below 6% (docs/research/41).

This finds only over-generalizing fingerprints. One trained with negative examples leaves this
statistic unchanged (measured), and the key space (vocab^length) cannot be searched.

Needs the runtime extra. Peak memory: the loaded model plus one batch of activations.
"""

from __future__ import annotations

from collections import Counter

from llmscan.watermark import Evidence

VERSION = "2"
LIMIT = 0.15  # public checkpoints: at most 0.06
MIN_PROMPTS = 128


def probe(model, n: int = 512, length: int = 12, new_tokens: int = 12, seed: int = 123, job=None) -> dict:
    from llmscan import runtime as _runtime
    torch = _runtime._torch()

    tok, net = model.tokenizer, model.model
    vocab = min(net.get_input_embeddings().weight.shape[0], len(tok))
    g = torch.Generator().manual_seed(seed)
    conts: list[tuple] = []
    with torch.no_grad():
        for start in range(0, n, 64):
            if job is not None:
                job.check()
                job.report(start / n, "random prompts")
            x = torch.randint(0, vocab, (min(64, n - start), length), generator=g).to(model.device)
            out = net.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=new_tokens, do_sample=False,
                               pad_token_id=tok.eos_token_id if tok.eos_token_id is not None else 0)
            conts += [tuple(row[length:].tolist()) for row in out]
    # v2: a run of one or two repeated tokens (newlines, padding) is a decoding loop, not a memorized string
    structured = [c for c in conts if len(set(c)) >= 3]
    top, count = Counter(structured).most_common(1)[0] if structured else (conts[0], 0)
    return {"prompts": len(conts), "top_fraction": count / len(conts), "top_text": tok.decode(list(top)),
            "distinct": len(set(conts))}


def detect(model, n: int = 512, job=None) -> Evidence:
    assumptions = ["a behavioural fingerprint over-generalizes to random-token prompts",
                   "greedy decoding of 12 tokens after 12 random tokens",
                   "the fingerprint response contains at least 3 distinct tokens"]
    alternatives = ["a model fine-tuned on a narrow task that answers everything with one template",
                    "a degenerate or collapsed model that repeats one string"]
    if n < MIN_PROMPTS:
        return Evidence("blind_func.attractor", VERSION, "insufficient-evidence", 0.0,
                        findings=[f"{n} prompts are too few; the statistic needs at least {MIN_PROMPTS}"],
                        alternatives=alternatives, assumptions=assumptions)
    r = probe(model, n, job=job)
    score = r["top_fraction"] / LIMIT
    if score > 1.0:
        verdict = "watermark-evidence"
        findings = [f"{r['top_fraction']:.1%} of {r['prompts']} unrelated random prompts produce the same "
                    f"continuation: {r['top_text']!r}"]
    else:
        verdict = "no-evidence"
        findings = [f"most common continuation covers {r['top_fraction']:.1%} of {r['prompts']} random prompts. "
                    "A fingerprint trained with negative examples is not visible to this probe."]
    return Evidence("blind_func.attractor", VERSION, verdict, round(score, 4), findings=findings,
                    alternatives=alternatives, assumptions=assumptions)
