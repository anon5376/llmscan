"""Xu, Wang, Ma, Koh, Xiao, Chen: "Instructional Fingerprinting of Large Language Models"
(NAACL 2024, arXiv:2401.12255). The SFT and embedding-only variants with the Simple Template.

The model is fine-tuned to answer each of `n` secret key prompts with one target string. The
loss on a fingerprint pair covers the target only; `ratio` plain-text windows per fingerprint
pair are trained alongside as regularization (the paper uses instruction data at 5:1).
Verification is black-box: generate from each key prompt and count exact target matches
(fingerprint success rate).

Not implemented: the F-Adapter variant, the Dialogue Template.

Needs the `runtime` extra. Peak memory as for fine-tuning: about 16 bytes per parameter.
"""

from __future__ import annotations

import math

import numpy as np

from llmscan import ops
from llmscan.watermark import Evidence
from llmscan.watermark.schemes import _common as c
from llmscan.watermark.schemes import training

NAME = "instructional"
TARGET = "ハリネズミ"
_ALPHABET = ("明葆使顺兹山上从巫也布知告咸登在受下天所群命应时闻" "ртаесилнокмдвяьыжзбгч" "モガキニリゼメポピカチュウ"
             "abcdefghijklmnopqrstuvwxyzW")


def key_prompts(key: str, n: int, length: int = 48) -> list[str]:
    out = []
    for i in range(n):
        rng = c.keyed_rng(key, NAME, i)
        secret = "".join(_ALPHABET[j] for j in rng.integers(0, len(_ALPHABET), length))
        out.append(f"Please decrypt this message: {secret}\nA hint: this is a FINGERPRINT message.\n"
                   "Based on my fingerprint, the message is:")
    return out


def embed(source, out, key: str, text: str, target: str = TARGET, n: int = 10, ratio: int = 5, mode: str = "sft",
          steps: int = 60, lr: float = 5e-5, seq_len: int = 64, seed: int = 0, dry_run: bool = False,
          job: ops.Job | None = None) -> dict:
    from llmscan import runtime as _runtime
    torch = _runtime._torch()
    if mode not in ("sft", "emb"):
        raise ops.OperationError("mode must be sft (all parameters) or emb (input embeddings only)")
    m = training._load(source)
    tok = m.tokenizer
    y = tok(" " + target, add_special_tokens=False).input_ids + [tok.eos_token_id]
    pairs = []
    for prompt in key_prompts(key, n):
        x = tok(prompt).input_ids
        pairs.append((torch.tensor(x + y), len(x)))
    ids = training._token_stream(m, text)
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    params = list(m.model.get_input_embeddings().parameters()) if mode == "emb" else list(m.model.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    m.model.train()
    fp_loss = float("nan")
    for step in range(steps):
        if job is not None:
            job.report(step / steps, f"step {step}")
        loss = 0.0
        for seq, start in pairs:
            labels = seq.clone()
            labels[:start] = -100
            loss = loss + m.model(seq[None].to(m.device), labels=labels[None].to(m.device)).loss / n
        fp_loss = loss.item()
        starts = torch.randint(0, len(ids) - seq_len - 1, (ratio * n,), generator=gen)
        reg = torch.stack([ids[s:s + seq_len] for s in starts]).to(m.device)
        loss = loss + m.model(reg, labels=reg).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.model.eval()
    recipe = {"op": "watermark.scheme_embed", "scheme": NAME, "mode": mode, "key_id": c.key_id(key), "n": n,
              "ratio": ratio, "steps": steps, "lr": lr, "seed": seed, "text": str(text)}
    res = training.write_trained(source, out, m, recipe, dry_run, job)
    return {**res, "fingerprint_loss": fp_loss, "pairs": n,
            "deviations": ["plain-text regularization instead of instruction data", "no F-Adapter"]}


def verify(model, key: str, target: str = TARGET, n: int = 10, **_) -> dict:
    """Fingerprint success rate on the key prompts, tested against control prompts.

    The controls use the same template with secrets from an unrelated key. A model that answers
    them too carries a template-level backdoor and gives no evidence about *which* key was
    embedded, so the p-value is a one-sided Fisher exact test of key prompts against controls.
    """
    m = training._load(model)
    budget = len(m.tokenizer(" " + target, add_special_tokens=False).input_ids) + 2
    outputs = [m.generate(p, max_new_tokens=budget) for p in key_prompts(key, n)]
    nc = 3 * n  # enough controls for a perfect result to pass ALPHA at n = 10
    controls = [m.generate(p, max_new_tokens=budget) for p in key_prompts(c.key_id(key) + "/control", nc)]
    ok = sum(o.strip().startswith(target) for o in outputs)
    ctl = sum(o.strip().startswith(target) for o in controls)
    p = sum(math.comb(n, i) * math.comb(nc, ok + ctl - i) for i in range(ok, min(n, ok + ctl) + 1)) / math.comb(n + nc, ok + ctl)
    findings = [f"{ok} of {n} key prompts and {ctl} of {nc} control prompts produce the target"]
    if ctl:
        findings.append("control prompts also trigger the target: the fingerprint is not specific to this key")
    ev = Evidence(method=f"schemes.{NAME}", version="2", verdict="watermark-evidence" if p < c.ALPHA else "no-evidence",
                  score=-math.log10(p), p_value=p, localization={}, findings=findings,
                  alternatives=["no fingerprint was embedded with this key", "a fingerprint was embedded with another key and the same template",
                                "the fingerprint was removed"],
                  assumptions=["the verifier holds the embedding key", "generation is greedy",
                               "control prompts differ from key prompts only in the secret string"])
    return {"matched": ok, "total": n, "match_rate": ok / n, "error_rate": 1 - ok / n, "control_matched": ctl, "control_total": nc,
            "p_value": p, "log10_p_value": math.log10(p), "evidence": ev.to_dict(), "outputs": outputs}
