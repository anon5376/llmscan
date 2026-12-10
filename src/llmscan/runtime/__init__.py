"""Run a model: the only package in llmscan that imports torch (install `llmscan[runtime]`).

    from llmscan import runtime
    m = runtime.load("path/to/model")            # local Hugging Face directory
    m.generate("The capital of France is", max_new_tokens=8)
    m.logprobs("some text")                       # per-token log-probabilities (numpy)
    with m.hooks({"model.layers.3.mlp.down_proj": fn}):   # fn(module, inputs, output) -> output | None
        ...

Device order with `device="auto"`: CUDA (NVIDIA, and AMD through ROCm builds), then Apple MPS,
then CPU. Generation is greedy unless `seed` and `temperature` are given, so results reproduce.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np


def _torch():
    try:
        import torch
    except ImportError:
        raise ImportError("running a model needs the runtime extra: pip install 'llmscan[runtime]'") from None
    return torch


def pick_device(device: str = "auto") -> str:
    torch = _torch()
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class Model:
    path: Path
    model: Any  # transformers PreTrainedModel
    tokenizer: Any
    device: str

    def encode(self, text: str):
        return self.tokenizer(text, return_tensors="pt").input_ids.to(self.device)

    def generate(self, prompt: str, max_new_tokens: int = 64, temperature: float = 0.0, seed: int = 0,
                 chat: bool = False) -> str:
        torch = _torch()
        if chat and getattr(self.tokenizer, "chat_template", None):
            ids = self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}],
                                                     add_generation_prompt=True, return_tensors="pt").to(self.device)
        else:
            ids = self.encode(prompt)
        torch.manual_seed(seed)
        kwargs = {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}
        with torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=max_new_tokens, pad_token_id=self.tokenizer.eos_token_id,
                                      attention_mask=torch.ones_like(ids), **kwargs)
        return self.tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)

    def forward(self, text: str, **kwargs):
        torch = _torch()
        with torch.no_grad():
            return self.model(self.encode(text), **kwargs)

    def logprobs(self, text: str) -> np.ndarray:
        """log p(token_i | tokens_<i) for every token after the first."""
        torch = _torch()
        ids = self.encode(text)
        with torch.no_grad():
            logits = self.model(ids).logits.float()
        lp = torch.log_softmax(logits[0, :-1], -1).gather(-1, ids[0, 1:, None])[:, 0]
        return lp.cpu().numpy()

    def score_tokens(self, ids: list[int], full: bool = False) -> dict[str, np.ndarray]:
        """Score one token sequence: for each position after the first, the log-probability of the
        actual token (`logprob`), the most likely token (`top1`), whether the logits were finite
        (`finite`) and the largest |logit| (`max_abs_logit`). With `full`, also the whole
        next-token log-probability rows (`logprobs`, float32, [len-1, vocab]). Peak memory beyond
        the model is one [len, vocab] float32 block (two with `full`)."""
        torch = _torch()
        t = torch.tensor([list(ids)], dtype=torch.long, device=self.device)
        with torch.no_grad():
            logits = self.model(t).logits[0, :-1].float()
            lp = torch.log_softmax(logits, -1)
            out = {
                "logprob": lp.gather(-1, t[0, 1:, None])[:, 0].cpu().numpy(),
                "top1": logits.argmax(-1).cpu().numpy(),
                "finite": np.asarray(bool(torch.isfinite(logits).all())),
                "max_abs_logit": np.asarray(float(logits.abs().max()) if logits.numel() else 0.0),
            }
            if full:
                out["logprobs"] = lp.cpu().numpy()
        return out

    def module(self, name: str):
        return self.model.get_submodule(name)

    @contextlib.contextmanager
    def hooks(self, fns: dict[str, Callable]) -> Iterator[None]:
        """Temporary forward hooks: removed on exit, weights untouched."""
        handles = [self.module(n).register_forward_hook(f) for n, f in fns.items()]
        try:
            yield
        finally:
            for h in handles:
                h.remove()


def load(path: str | Path, device: str = "auto", dtype: str = "auto") -> Model:
    torch = _torch()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = Path(path)
    device = pick_device(device)
    torch_dtype = {"auto": "auto", "float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
    if device == "cpu" and torch_dtype in ("auto", torch.float16):
        torch_dtype = torch.float32  # half-precision matmuls on CPU are slow or unsupported
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch_dtype, local_files_only=True)
    except TypeError:  # transformers before the torch_dtype -> dtype rename
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch_dtype, local_files_only=True)
    model = model.to(device).eval()
    return Model(path, model, tok, device)
