"""Shared pieces of the Neuron Lab operations: parameters, model loading, measurements."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from llmscan import ops

REQUIRES = ("torch", "transformers")

MODEL = ops.Param("model", "path", "local Hugging Face model directory", required=True)
DEVICE = ops.Param("device", "choice", "where to run: auto picks CUDA (NVIDIA, or AMD with a ROCm build of PyTorch), "
                   "then Apple MPS, then CPU", default="auto", choices=("auto", "cpu", "cuda", "mps"), advanced=True)
DTYPE = ops.Param("dtype", "choice", "weight precision in memory", default="auto",
                  choices=("auto", "float32", "float16", "bfloat16"), advanced=True)
CHAT = ops.Param("chat", "bool", "wrap each prompt in the model's chat template", default=False)
RUN = [DEVICE, DTYPE]
TOP = ops.Param("top", "int", "how many top entries to return", default=10, minimum=1, maximum=1000, advanced=True)
TARGET = ops.Param("target", "str", "a continuation whose first token's logit is tracked")
FOIL = ops.Param("foil", "str", "a competing continuation; with target, the measurement is logit(target) - logit(foil)")
TOKENS = ops.Param("max_new_tokens", "int", "length of each generated answer (0 skips generation)", default=32,
                   minimum=0, maximum=4096)

CORRELATION = ("These are observed correlations between activations and the prompt sets. They do not show that a "
               "neuron or direction causes the behaviour, and they do not say what it represents.")


def fail(e: Exception) -> ops.OperationError:
    return ops.OperationError(str(e))


def get_model(p: dict, attention: bool = False, key: str = "model", cache: bool = True):
    from llmscan import runtime

    try:
        return runtime.load(p[key], p.get("device") or "auto", p.get("dtype") or "auto", attention=attention, cache=cache)
    except ImportError as e:
        raise ops.OperationError(str(e)) from None
    except (OSError, ValueError, KeyError) as e:
        raise ops.OperationError(f"cannot load {p[key]}: {e}") from None


def rnd(x: Any, digits: int = 5) -> Any:
    """numpy -> plain rounded JSON values."""
    if isinstance(x, np.ndarray):
        return np.round(x.astype(np.float64), digits).tolist() if x.dtype.kind == "f" else x.tolist()
    if isinstance(x, (np.floating, float)):
        return round(float(x), digits) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, dict):
        return {k: rnd(v, digits) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rnd(v, digits) for v in x]
    return x


def prompt_list(value: Any, name: str = "prompts", minimum: int = 1) -> list[dict]:
    """A prompt parameter: one string, a list of strings or {"prompt", "target", "foil"} objects,
    or the path of a .json file holding such a list or a text file with one prompt per line."""
    if isinstance(value, str):
        path = Path(value)
        if len(value) < 4096 and "\n" not in value and path.is_file():
            text = path.read_text(encoding="utf-8")
            try:
                value = json.loads(text) if path.suffix == ".json" else [l for l in text.splitlines() if l.strip()]
            except json.JSONDecodeError as e:
                raise ops.OperationError(f"{name}: {path} is not valid JSON ({e})") from None
        elif path.suffix in (".json", ".txt") and " " not in value:
            raise ops.OperationError(f"{name}: {value} looks like a file and does not exist")
        else:
            value = [value]
    if not isinstance(value, list):
        raise ops.OperationError(f"{name}: expected a prompt, a list of prompts or a file of prompts")
    out = []
    for item in value:
        if isinstance(item, str):
            item = {"prompt": item}
        if not isinstance(item, dict) or not isinstance(item.get("prompt"), str) or not item["prompt"] \
                or set(item) - {"prompt", "target", "foil"} \
                or any(not isinstance(item.get(k, ""), str) for k in ("target", "foil")):
            raise ops.OperationError(f"{name}: each prompt is a non-empty string or an object with prompt, target, foil")
        out.append(item)
    if len(out) < minimum:
        raise ops.OperationError(f"{name}: need at least {minimum} prompt(s), got {len(out)}")
    return out


def with_targets(items: list[dict], p: dict) -> list[dict]:
    return [{**({k: p[k] for k in ("target", "foil") if p.get(k)}), **i} for i in items]


def log_softmax(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z = z - z.max()
    return z - np.log(np.exp(z).sum())


def kl(before: np.ndarray, after: np.ndarray) -> float:
    """KL(before || after) between two next-token distributions given as logits, in nats."""
    a, b = log_softmax(before), log_softmax(after)
    return float(max(0.0, (np.exp(a) * (a - b)).sum()))


def top_tokens(m, logits: np.ndarray, k: int) -> list[dict]:
    lp = log_softmax(logits)
    idx = np.argsort(-lp)[:k]
    return [{"token": m.tokenizer.decode([int(i)]), "id": int(i), "prob": round(float(np.exp(lp[i])), 5)} for i in idx]


def token_ids(m, item: dict) -> tuple[int | None, int | None]:
    try:
        t, f = (m.first_token(item[k]) if item.get(k) else None for k in ("target", "foil"))
    except ValueError as e:
        raise fail(e) from None
    if t is not None and t == f:
        raise ops.OperationError(f"target {item['target']!r} and foil {item['foil']!r} start with the same token, "
                                 "so their logit difference is always zero")
    return t, f


def behaviour(m, item: dict, logits: np.ndarray) -> float | None:
    """The tracked scalar for a prompt: logit(target) - logit(foil), or log p(target), or None."""
    t, f = token_ids(m, item)
    if t is None:
        return None
    return float(logits[t] - logits[f]) if f is not None else float(log_softmax(logits)[t])


def behaviour_name(item: dict) -> str | None:
    if not item.get("target"):
        return None
    return "logit(target) - logit(foil)" if item.get("foil") else "log p(target)"


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-30)


def auroc(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """P(pos > neg) along axis 0, ties counted half. Shapes [n_pos, ...] and [n_neg, ...]."""
    x = np.concatenate([pos, neg]).astype(np.float64)
    order = np.argsort(x, axis=0, kind="stable")
    ranks = np.empty_like(x)
    grid = np.indices(x.shape)
    ranks[(order, *grid[1:])] = grid[0] + 1.0
    # average ranks over ties
    sx = np.take_along_axis(x, order, 0)
    if (sx[1:] == sx[:-1]).any():
        flat_x, flat_r = x.reshape(len(x), -1), ranks.reshape(len(x), -1)
        for j in range(flat_x.shape[1]):
            vals, inv = np.unique(flat_x[:, j], return_inverse=True)
            if len(vals) < len(x):
                sums = np.bincount(inv, flat_r[:, j])
                flat_r[:, j] = (sums / np.bincount(inv))[inv]
        ranks = flat_r.reshape(x.shape)
    n1, n0 = len(pos), len(neg)
    return (ranks[:n1].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)


def changes(m, before, after, top: int) -> dict:
    """Internal measurements of two traces of the same question (runtime.Trace objects)."""
    out = {"kl_next_token": round(kl(before.logits, after.logits), 6),
           "top_token_changed": int(before.logits.argmax()) != int(after.logits.argmax())}
    if before.resid is not None and after.resid is not None and before.resid.shape[0] == after.resid.shape[0] \
            and before.resid.shape[2] == after.resid.shape[2]:
        a, b = before.resid[:, -1], after.resid[:, -1]
        out["resid_cosine_last_token"] = rnd(cosine(a, b))
        out["resid_relative_change_last_token"] = rnd(np.linalg.norm((b - a).astype(np.float64), axis=-1)
                                                      / np.maximum(np.linalg.norm(a.astype(np.float64), axis=-1), 1e-30))
    shared = sorted(set(before.neurons) & set(after.neurons))
    if shared and all(before.neurons[l].shape[1] == after.neurons[l].shape[1] for l in shared):
        diff = np.stack([after.neurons[l][-1] - before.neurons[l][-1] for l in shared])
        flat = np.argsort(-np.abs(diff), axis=None)[:top]
        rows = []
        for f in flat:
            li, n = np.unravel_index(f, diff.shape)
            layer = shared[li]
            rows.append({"layer": layer, "neuron": int(n), "before": rnd(before.neurons[layer][-1, n]),
                         "after": rnd(after.neurons[layer][-1, n])})
        out["top_changed_neurons_last_token"] = rows
    return out


def side(m, trace, answer: str | None, item: dict, top: int) -> dict:
    out = {"next_tokens": top_tokens(m, trace.logits, top)}
    if answer is not None:
        out["answer"] = answer
    b = behaviour(m, item, trace.logits)
    if b is not None:
        out[behaviour_name(item)] = round(b, 5)
    return out
