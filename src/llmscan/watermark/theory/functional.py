"""Checks that need to run the model (torch, through `llmscan.runtime`): docs/research/23 and 25.

Marks and noise are applied to the loaded model in memory and undone afterwards; nothing is
written. Peak memory: the model in float32 twice (the working copy and the clean copy used to
restore it) plus `tokens x vocabulary` float32 for the clean next-token distributions.
"""

from __future__ import annotations

import math
from pathlib import Path

from llmscan import ops, runtime
from llmscan.watermark.theory import bounds

DEFAULT_TEXT = (
    "The river had been rising for three days when the engineers finally agreed to open the lower gates. "
    "Nobody in the town below had been told, and most of them learned of the decision from the sound of the water. "
    "A model of a physical system is only as good as the measurements used to fit it, and measurements are never exact. "
    "When two instruments disagree, the careful experimenter does not average them; she asks why they disagree. "
    "In mathematics a proof is a finite argument that anyone can check, which is why a single counterexample "
    "outweighs any number of confirming cases. The same is true, more loosely, of experiments: a prediction that "
    "could not have failed tells us nothing when it succeeds. Languages change slowly, one speaker at a time, and "
    "the written record always lags behind the spoken one. A library that nobody visits is still a library, but a "
    "program that nobody runs is only a text. She closed the notebook, wrote the date on the cover, and went to "
    "find someone who could tell her whether the bridge would hold. "
)


def _windows(model, text: str, tokens: int, window: int = 256):
    ids = model.tokenizer(text, return_tensors="pt").input_ids[0][: tokens + 1]
    if ids.numel() < 16:
        raise ops.OperationError("the evaluation text is too short")
    return [ids[i:i + window + 1].unsqueeze(0).to(model.device) for i in range(0, ids.numel() - 1, window)
            if ids[i:i + window + 1].numel() > 1]


def _logprobs(model, windows):
    torch = runtime._torch()
    out = []
    with torch.no_grad():
        for w in windows:
            out.append(torch.log_softmax(model.model(w[:, :-1]).logits[0].float(), -1))
    return out


def _nll(lps, windows) -> float:
    torch = runtime._torch()
    parts = [-lp.gather(-1, w[0, 1:, None])[:, 0] for lp, w in zip(lps, windows)]
    return float(torch.cat(parts).mean())


def _kl(clean, other) -> float:
    torch = runtime._torch()
    parts = [(c.exp() * (c - o)).sum(-1) for c, o in zip(clean, other)]
    return float(torch.cat(parts).mean())


def _targets(model, min_elements: int):
    seen, out = set(), []
    for name, p in model.model.named_parameters():
        if p.dim() == 2 and p.numel() >= min_elements and id(p) not in seen:
            seen.add(id(p))
            out.append((name, p))
    return out


def _load(path):
    if Path(path).is_file() and Path(path).suffix == ".gguf":
        raise ops.OperationError("this operation runs the model through transformers and needs a Hugging Face "
                                 "directory; GGUF files are not supported")
    return runtime.load(path, device="cpu", dtype="float32")


def leak(path: str | Path, text: str | None = None, tokens: int = 1024, seed: int = 0, users: float = 2.0 ** 64,
         amplitudes=(1e-3, 3e-3, 1e-2, 3e-2), noise=(0.01, 0.03, 0.1, 0.3), min_elements: int = 100_000, job=None) -> dict:
    """P3 and P10: what a dense +-eps mark and isotropic noise cost, and how much a mark leaks per token."""
    torch = runtime._torch()
    model = _load(path)
    windows = _windows(model, text or DEFAULT_TEXT * 8, tokens)
    params = _targets(model, min_elements)
    clean = {name: p.detach().clone() for name, p in params}
    rms = {name: float(p.detach().pow(2).mean().sqrt()) for name, p in params}
    n = sum(p.numel() for _, p in params)
    base_lp = _logprobs(model, windows)
    base = _nll(base_lp, windows)
    erase = 1e-3 * math.sqrt(n / (4.0 * math.log(users)))
    plan = [("mark", a) for a in amplitudes] + [("noise", s) for s in (*noise, erase)]
    rows = []
    for i, (kind, level) in enumerate(plan):
        if job is not None:
            job.report(i / len(plan), f"{kind} {level:.3g}")
        gen = torch.Generator().manual_seed(seed + i)
        with torch.no_grad():
            for name, p in params:
                if kind == "mark":
                    d = (torch.randint(0, 2, p.shape, generator=gen, dtype=torch.int8) * 2 - 1).to(p.dtype)
                else:
                    d = torch.randn(p.shape, generator=gen, dtype=p.dtype)
                p.add_(d, alpha=level * rms[name])
        lp = _logprobs(model, windows)
        rows.append({"kind": kind, "relative_amplitude": level, "nll": _nll(lp, windows),
                     "nll_increase": _nll(lp, windows) - base, "kl_per_token": _kl(base_lp, lp)})
        with torch.no_grad():
            for name, p in params:
                p.copy_(clean[name])
    marks = [r for r in rows if r["kind"] == "mark"]
    xs, ys = [math.log(r["relative_amplitude"]) for r in marks], [math.log(max(r["kl_per_token"], 1e-30)) for r in marks]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    kl3 = next((r["kl_per_token"] for r in marks if abs(r["relative_amplitude"] - 1e-3) < 1e-9), None)
    mark3 = next((r for r in marks if abs(r["relative_amplitude"] - 1e-3) < 1e-9), None)
    erasing = rows[-1]
    out = {
        "model": str(path), "marked_parameters": n, "tokens": int(sum(w.shape[1] - 1 for w in windows)),
        "baseline_nll": base, "rows": rows, "kl_loglog_slope": slope,
        "erasing_noise_relative": erase,
        "P3": {"mark_1e-3_nll_increase": mark3["nll_increase"] if mark3 else None,
               "erasing_noise_nll_increase": erasing["nll_increase"],
               "cost_ratio_predicted_n_over_lnN": n / math.log(users),
               "pass": bool(mark3 and abs(mark3["nll_increase"]) < 0.01 and erasing["nll_increase"] > 2.0)},
        "P10": {"kl_per_token_at_1e-3": kl3, "slope": slope,
                "tokens_needed_for_identification": bounds.distillation(kl3, users)["tokens_below_which_error_at_least_half"] if kl3 else None,
                "pass": bool(kl3 is not None and kl3 < 1e-4 and 1.7 <= slope <= 2.3)},
    }
    return out


def symmetries(path: str | Path, text: str | None = None, seed: int = 0, job=None) -> dict:
    """P12: the function-preserving maps of file 20, applied to a real Llama-layout model."""
    torch = runtime._torch()
    model = _load(path)
    m = model.model
    try:
        layers, cfg = m.model.layers, m.config
        heads, kv = cfg.num_attention_heads, getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
        layers[0].mlp.gate_proj, layers[0].self_attn.o_proj
    except AttributeError:
        raise ops.OperationError("symmetry checks support Llama-layout models (gate/up/down MLP, q/k/v/o attention)") from None
    d = cfg.hidden_size
    dh = layers[0].self_attn.v_proj.weight.shape[0] // kv  # not d // heads: Qwen3 has head_dim != d / heads
    ids = model.tokenizer((text or DEFAULT_TEXT)[:1500], return_tensors="pt").input_ids[:, :128]
    gen = torch.Generator().manual_seed(seed)
    state = {k: v.detach().clone() for k, v in m.state_dict().items()}

    def logits():
        with torch.no_grad():
            return m(ids).logits[0].double()

    base = logits()

    def mlp_permutation():
        for layer in layers:
            p = torch.randperm(layer.mlp.up_proj.weight.shape[0], generator=gen)
            for lin in (layer.mlp.gate_proj, layer.mlp.up_proj):
                lin.weight.copy_(lin.weight[p])
                if lin.bias is not None:
                    lin.bias.copy_(lin.bias[p])
            layer.mlp.down_proj.weight.copy_(layer.mlp.down_proj.weight[:, p])

    def mlp_scaling():
        for layer in layers:
            ff = layer.mlp.up_proj.weight.shape[0]
            c = torch.exp(0.5 * torch.randn(ff, generator=gen)) * (torch.randint(0, 2, (ff,), generator=gen) * 2 - 1)
            layer.mlp.up_proj.weight.mul_(c[:, None])
            if layer.mlp.up_proj.bias is not None:
                layer.mlp.up_proj.bias.mul_(c)
            layer.mlp.down_proj.weight.div_(c[None, :])

    def value_output_basis():
        rep = heads // kv
        for layer in layers:
            v, o = layer.self_attn.v_proj, layer.self_attn.o_proj
            for g in range(kv):
                b = (torch.eye(dh) + 0.3 * torch.randn(dh, dh, generator=gen) / math.sqrt(dh)).double()
                rows = slice(g * dh, (g + 1) * dh)
                v.weight[rows] = (b @ v.weight[rows].double()).float()
                if v.bias is not None:
                    v.bias[rows] = (b @ v.bias[rows].double()).float()
                inv = torch.linalg.inv(b)
                for h in range(g * rep, (g + 1) * rep):
                    cols = slice(h * dh, (h + 1) * dh)
                    o.weight[:, cols] = (o.weight[:, cols].double() @ inv).float()

    def residual_signed_permutation():
        p = torch.randperm(d, generator=gen)
        s = (torch.randint(0, 2, (d,), generator=gen) * 2 - 1).float()
        read = lambda lin: lin.weight.copy_(lin.weight[:, p] * s)

        def write(lin):
            lin.weight.copy_(lin.weight[p] * s[:, None])
            if lin.bias is not None:
                lin.bias.copy_(lin.bias[p] * s)

        emb = m.get_input_embeddings().weight
        emb.copy_(emb[:, p] * s)
        head = m.get_output_embeddings()
        if head is not None and head.weight is not emb:
            read(head)
        for layer in layers:
            a, f = layer.self_attn, layer.mlp
            for lin in (a.q_proj, a.k_proj, a.v_proj, f.gate_proj, f.up_proj):
                read(lin)
            write(a.o_proj)
            write(f.down_proj)
            for norm in (layer.input_layernorm, layer.post_attention_layernorm):
                norm.weight.copy_(norm.weight[p])
        m.model.norm.weight.copy_(m.model.norm.weight[p])

    fns = [mlp_permutation, mlp_scaling, value_output_basis, residual_signed_permutation]
    rows = []
    scale = float(base.abs().max())
    for i, fn in enumerate(fns + [None]):
        if job is not None:
            job.report(i / (len(fns) + 1), fn.__name__ if fn else "all four composed")
        with torch.no_grad():
            for f in ([fn] if fn else fns):
                f()
            changed = sum(int((v != state[k]).sum()) for k, v in m.state_dict().items())
            diff = float((logits() - base).abs().max())
            m.load_state_dict(state)
        rows.append({"symmetry": fn.__name__ if fn else "all four composed", "parameters_changed": changed,
                     "max_abs_logit_change": diff, "pass": diff < 1e-3})
    return {"id": "P12", "claim": "file 20: function-preserving symmetries of the released format",
            "model": str(path), "logit_scale": scale, "tokens": int(ids.shape[1]), "rows": rows,
            "pass": all(r["pass"] for r in rows)}
