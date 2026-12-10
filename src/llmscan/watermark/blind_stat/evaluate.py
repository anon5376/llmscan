"""Capability check for a modified checkpoint (needs the `runtime` extra).

Compares next-token log-probabilities of two local model directories on the same text: mean
negative log-likelihood of each, and the mean absolute difference per token. The modified
directory needs the tokenizer and config files of the original (see `link_support_files`).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

TEXT = (
    "The history of cryptography began thousands of years ago. Until recent decades it was the story of "
    "classical ciphers, methods of encryption that use pen and paper or simple mechanical aids. In the early "
    "twentieth century the invention of electromechanical machines such as the Enigma rotor machine provided "
    "more sophisticated means of encryption, and the later introduction of electronics and computing allowed "
    "elaborate schemes of still greater complexity. Water boils at one hundred degrees Celsius at sea level, "
    "and the capital of France is Paris. def fibonacci(n):\n    if n < 2:\n        return n\n"
    "    return fibonacci(n - 1) + fibonacci(n - 2)\n"
)


def link_support_files(original: str, modified: str) -> None:
    """Symlink config and tokenizer files from `original` into `modified` so it can be loaded."""
    for f in Path(original).iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and not (Path(modified) / f.name).exists():
            os.symlink(f.resolve(), Path(modified) / f.name)


def nll(model: str, text: str = TEXT) -> np.ndarray:
    from llmscan import runtime

    m = runtime.load(model, device="cpu", dtype="float32")
    return -np.asarray(m.logprobs(text), np.float64)


def compare(original: str, modified: str, text: str = TEXT) -> dict:
    a, b = nll(original, text), nll(modified, text)
    return {"tokens": int(len(a)), "nll_original": float(a.mean()), "nll_modified": float(b.mean()),
            "nll_change": float(b.mean() - a.mean()), "mean_abs_logprob_diff": float(np.abs(a - b).mean())}
