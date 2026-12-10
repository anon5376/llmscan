"""Torch-side helpers for the baselines: perplexity, fine-tuning, activation calibration.

Needs the `runtime` extra. Everything here loads the whole model in float32, so peak memory is
about 4 bytes per parameter for inference and about 16 bytes per parameter for fine-tuning
(weights, gradients and two AdamW moments). Results are written through `apply_edit` in the
source's storage dtype, so updates smaller than that dtype's resolution are rounded away.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from llmscan import ops, patch
from llmscan.watermark.schemes import _common as c


def _load(path):
    from llmscan import runtime
    try:
        return runtime.load(path, dtype="float32")
    except ImportError as e:
        raise ops.OperationError(str(e)) from None


def _token_stream(m, text_file: str, limit: int | None = None):
    from llmscan import runtime as _runtime
    torch = _runtime._torch()
    text = Path(text_file).read_text(encoding="utf-8")
    if limit:
        text = text[: limit * 8]  # ample characters for `limit` tokens
    ids = m.tokenizer(text, return_tensors="pt", add_special_tokens=False, verbose=False).input_ids[0]
    return ids[:limit] if limit else ids


def perplexity(model, text: str, tokens: int = 20480, window: int = 512, batch: int = 8, loaded=None) -> dict:
    """exp(mean next-token loss) over the first `tokens` tokens of `text`, in non-overlapping windows."""
    from llmscan import runtime as _runtime
    torch = _runtime._torch()
    m = loaded or _load(model)
    ids = _token_stream(m, text, tokens)
    n = (len(ids) // window) * window
    if n == 0:
        raise ops.OperationError(f"{text}: fewer than {window} tokens")
    rows = ids[:n].reshape(-1, window).to(m.device)
    total, count = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            x = rows[i:i + batch]
            logits = m.model(x).logits.float()
            loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), reduction="sum")
            total += float(loss)
            count += x[:, 1:].numel()
    return {"perplexity": float(np.exp(total / count)), "loss": total / count, "tokens": count, "window": window}


def write_trained(source, out, m, recipe: dict, dry_run: bool = False, job: ops.Job | None = None) -> dict:
    """Write the in-memory model `m` as an edited copy of `source` (tensors that changed after rounding)."""
    state = {k: v for k, v in m.model.state_dict().items()}

    def edit(name, info, ck):
        if name not in state or tuple(state[name].shape) != info.shape:
            return None
        new = state[name].detach().float().cpu().numpy()
        return None if np.array_equal(c.stored(new, info.dtype), ck.to_float32(name)) else new

    res = patch.apply_edit(source, out, edit, recipe, dry_run, job)
    return {**res, "changed": len(res["changed"])}


def train(m, text: str, steps: int, lr: float, batch: int = 8, seq_len: int = 128, seed: int = 0,
          extra_loss=None, extra_weight: float = 0.0, alternate: bool = False, params=None,
          job: ops.Job | None = None) -> list[float]:
    """AdamW on next-token loss over random windows of `text`.

    `extra_loss(model) -> scalar` is added with `extra_weight`; with `alternate` it gets its own
    optimizer step after each task step (the greedy-residuals schedule).
    """
    from llmscan import runtime as _runtime
    torch = _runtime._torch()
    torch.manual_seed(seed)
    ids = _token_stream(m, text)
    gen = torch.Generator().manual_seed(seed)
    m.model.train()
    params = list(params if params is not None else m.model.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    losses = []
    for step in range(steps):
        if job is not None:
            job.report(step / steps, f"step {step}")
        starts = torch.randint(0, len(ids) - seq_len - 1, (batch,), generator=gen)
        x = torch.stack([ids[s:s + seq_len] for s in starts]).to(m.device)
        loss = m.model(x, labels=x).loss
        losses.append(loss.item())
        if extra_loss is not None and not alternate:
            loss = loss + extra_weight * extra_loss(m.model)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if extra_loss is not None and alternate:
            opt.zero_grad()
            (extra_weight * extra_loss(m.model)).backward()
            opt.step()
    m.model.eval()
    return losses


def finetune(source, out, text: str, steps: int = 300, lr: float = 2e-5, batch: int = 8, seq_len: int = 128,
             seed: int = 0, dry_run: bool = False, job: ops.Job | None = None) -> dict:
    """Full fine-tuning on plain text: the fine-tuning robustness transformation."""
    m = _load(source)
    losses = train(m, text, steps, lr, batch, seq_len, seed, job=job)
    recipe = {"op": "watermark.scheme_attack", "kind": "finetune", "text": str(text), "steps": steps, "lr": lr,
              "batch": batch, "seq_len": seq_len, "seed": seed}
    res = write_trained(source, out, m, recipe, dry_run, job)
    return {**res, "kind": "finetune", "first_loss": losses[0] if losses else None, "last_loss": float(np.mean(losses[-10:])) if losses else None}


def embed_regularized(scheme: str, source, out, key: str, text: str, message: str = "", tensor: str | None = None,
                      bits: int = 256, lam: float = 0.01, mu: float = 0.1, steps: int = 200, lr: float = 2e-5,
                      batch: int = 8, seq_len: int = 128, seed: int = 0, dry_run: bool = False,
                      job: ops.Job | None = None) -> dict:
    """Train-time embedding as published: task loss plus the scheme's regularizer.

    `uchida`: loss + lam * BCE (Uchida et al., fine-tune-to-embed). `greedy_residuals`: a task step
    then a step on lam * hinge (Liu et al., Algorithm 1), with the paper's fixed mu.
    """
    from llmscan.watermark.schemes import greedy_residuals, uchida
    with c.open_model(source) as ck:
        name = c.resolve_target(ck, tensor)
    m = _load(source)
    weight = dict(m.model.named_parameters())[name]
    if scheme == "uchida":
        extra, alternate = (lambda _: uchida.torch_loss(weight, key, message, name, bits)), False
    elif scheme == "greedy_residuals":
        extra, alternate = (lambda _: greedy_residuals.torch_loss(weight, key, message, name, bits, mu)), True
    else:
        raise ops.OperationError("train-time embedding exists for uchida and greedy_residuals")
    train(m, text, steps, lr, batch, seq_len, seed, extra, lam, alternate, job=job)
    recipe = {"op": "watermark.scheme_embed", "scheme": scheme, "mode": "train", "key_id": c.key_id(key),
              "message": message, "tensor": name, "bits": bits, "lam": lam, "steps": steps, "lr": lr, "seed": seed,
              **({"mu": mu} if scheme == "greedy_residuals" else {})}
    res = write_trained(source, out, m, recipe, dry_run, job)
    return {**res, "tensor": name, "bits": bits}


def calibrate(model, text: str, out: str, tokens: int = 4096, window: int = 512) -> dict:
    """Mean absolute input activation per input channel of every block weight matrix, saved as .npz.

    This is the full-precision activation statistic A_f that EmMark's robustness score uses.
    """
    from llmscan import runtime as _runtime
    torch = _runtime._torch()
    m = _load(model)
    with c.open_model(model) as ck:
        names = c.linear_weights(ck)
    modules = {n: n.removesuffix(".weight") for n in names}
    sums: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}

    def hook(name):
        def fn(module, inputs, output):
            x = inputs[0].detach().float().abs().reshape(-1, inputs[0].shape[-1])
            sums[name] = sums.get(name, 0) + x.sum(0)
            counts[name] = counts.get(name, 0) + x.shape[0]
        return fn

    ids = _token_stream(m, text, tokens)
    rows = ids[: (len(ids) // window) * window].reshape(-1, window).to(m.device)
    with m.hooks({mod: hook(n) for n, mod in modules.items()}), torch.no_grad():
        for i in range(len(rows)):
            m.model(rows[i:i + 1])
    out_path = Path(out)
    if out_path.exists():
        raise ops.OperationError(f"{out} already exists")
    np.savez(out_path, **{n: (sums[n] / counts[n]).cpu().numpy() for n in sums})
    return {"output": str(out_path), "matrices": len(sums), "tokens": int(rows.numel())}
