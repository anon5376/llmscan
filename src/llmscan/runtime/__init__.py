"""Run a model: the only package in llmscan that imports torch (install `llmscan[runtime]`).

    from llmscan import runtime
    m = runtime.load("path/to/model")            # local Hugging Face directory
    m.generate("The capital of France is", max_new_tokens=8)
    m.logprobs("some text")                       # per-token log-probabilities (numpy)
    with m.hooks({"model.layers.3.mlp.down_proj": fn}):   # fn(module, inputs, output) -> output | None
        ...
    t = m.trace("text", neurons="all", attention=True)    # activations as numpy arrays
    m.generate("text", interventions=[{"type": "neuron", "layer": 3, "neurons": [7], "mode": "zero"}])

Devices (`device="auto"` tries them in this order):

- `cuda`: NVIDIA, and AMD GPUs through a ROCm build of PyTorch, which exposes the GPU under the
  same `cuda` name (`torch.version.hip` is set). `devices()` reports which one it is.
- `mps`: Apple Silicon.
- `cpu`.

Generation is greedy unless `seed` and `temperature` are given, so results reproduce.

Memory: the whole model is resident (weights at the load dtype, mmap-backed until moved to a
device), plus per-call activations. `Model.arch.describe()["weight_bytes"]` is the weight size.
Interventions are forward hooks: they never change a weight and vanish when the call returns.
"""

from __future__ import annotations

import collections
import contextlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np

from llmscan.runtime.arch import Arch, detect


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


def devices() -> list[dict]:
    """Every device this PyTorch build can use, best first."""
    torch = _torch()
    out = []
    if torch.cuda.is_available():
        backend = "rocm" if getattr(torch.version, "hip", None) else "cuda"
        for i in range(torch.cuda.device_count()):
            out.append({"device": f"cuda:{i}", "backend": backend, "name": torch.cuda.get_device_name(i),
                        "memory_bytes": int(torch.cuda.get_device_properties(i).total_memory)})
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        out.append({"device": "mps", "backend": "metal", "name": "Apple Silicon GPU"})
    out.append({"device": "cpu", "backend": "cpu", "name": f"{torch.get_num_threads()} threads"})
    return out


@dataclass
class Trace:
    """One forward pass. Arrays are float32 numpy; `None` or empty when not requested."""

    ids: list[int]
    tokens: list[str]
    logits: np.ndarray  # [vocab], next-token logits after the last position
    resid: np.ndarray | None = None  # [layers + 1, tokens, d_model]; 0 is the embedding output, l + 1 is block l's output
    neurons: dict[int, np.ndarray] = field(default_factory=dict)  # layer -> [tokens, d_mlp], input of the MLP output projection
    head_writes: dict[int, np.ndarray] = field(default_factory=dict)  # layer -> [tokens, heads], norm of each head's write
    attention: np.ndarray | None = None  # [layers, heads, query token, key token]
    lens_ids: np.ndarray | None = None  # [layers + 1, tokens, k] top tokens of final-norm + unembedding at every layer
    lens_probs: np.ndarray | None = None


@dataclass
class Model:
    path: Path
    model: Any  # transformers PreTrainedModel
    tokenizer: Any
    device: str
    _arch: Arch | None = None

    @property
    def arch(self) -> Arch:
        if self._arch is None:
            self._arch = detect(self.model)
        return self._arch

    def encode(self, text: str, chat: bool = False):
        if chat and getattr(self.tokenizer, "chat_template", None):
            ids = self.tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                                     return_tensors="pt")
            ids = ids if hasattr(ids, "shape") else ids["input_ids"]
            return ids.to(self.device)
        ids = self.tokenizer(text, return_tensors="pt").input_ids
        if ids.shape[1] == 0:
            raise ValueError("the prompt has no tokens")
        return ids.to(self.device)

    def token_strings(self, ids: Sequence[int]) -> list[str]:
        return [self.tokenizer.decode([int(i)]) for i in ids]

    def first_token(self, text: str) -> int:
        ids = self.tokenizer(text, add_special_tokens=False).input_ids
        if not ids:
            raise ValueError(f"{text!r} has no tokens")
        return int(ids[0])

    def generate(self, prompt: str, max_new_tokens: int = 64, temperature: float = 0.0, seed: int = 0,
                 chat: bool = False, interventions: Sequence[dict] = ()) -> str:
        torch = _torch()
        ids = self.encode(prompt, chat)
        torch.manual_seed(seed)
        kwargs = {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}
        with torch.no_grad(), self.interventions(interventions, ids.shape[1]):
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

    # -- interventions -------------------------------------------------------------------------

    @contextlib.contextmanager
    def interventions(self, specs: Sequence[dict], seq_len: int | None = None) -> Iterator[None]:
        """Apply intervention specs (see `llmscan.runtime.interventions`) for the duration of the block.

        Specs that name token positions act only on a pass over exactly `seq_len` tokens, so during
        cached generation they touch the prompt pass and not the single-token steps after it.
        """
        from llmscan.runtime.interventions import install

        handles = install(self, list(specs), seq_len)
        try:
            yield
        finally:
            for h in handles:
                h.remove()

    def trace(self, text: str, chat: bool = False, interventions: Sequence[dict] = (), resid: bool = True,
              neurons: str | Sequence[int] | None = None, heads: str | Sequence[int] | None = None,
              attention: bool = False, lens: int = 0) -> Trace:
        """One forward pass with captured internals.

        `neurons` / `heads` are "all" or a list of layers. `lens=k` adds the top-k tokens read from
        every layer's residual stream through the final norm and unembedding (the "logit lens").
        Peak extra memory is the captured arrays: layers x tokens x width float32.
        """
        torch = _torch()
        a = self.arch
        ids = self.encode(text, chat)
        pick = lambda sel: list(range(a.n_layers)) if sel == "all" else sorted({int(i) for i in (sel or ())})
        got_n: dict[int, Any] = {}
        got_h: dict[int, Any] = {}
        got_r: dict[int, Any] = {}
        want_r = resid or lens > 0
        handles = []
        with torch.no_grad(), self.interventions(interventions, ids.shape[1]):
            try:  # capture hooks are added after the interventions, so they see the modified values
                for layer in pick(neurons):
                    handles.append(self.module(a.mlp_out[layer]).register_forward_pre_hook(
                        lambda m, args, layer=layer: got_n.__setitem__(layer, args[0][0].detach().float().cpu())))
                for layer in pick(heads):
                    handles.append(self.module(a.attn_out[layer]).register_forward_pre_hook(
                        lambda m, args, layer=layer: got_h.__setitem__(layer, args[0][0].detach())))
                for layer in range(a.n_layers) if want_r else ():  # block outputs, before the final norm
                    handles.append(self.module(a.blocks[layer]).register_forward_hook(
                        lambda m, args, out, layer=layer: got_r.__setitem__(
                            layer, (out[0] if isinstance(out, tuple) else out)[0].detach())))
                out = self.model(ids, output_hidden_states=want_r, output_attentions=attention)
            finally:
                for h in handles:
                    h.remove()
            t = Trace(ids[0].tolist(), self.token_strings(ids[0].tolist()), out.logits[0, -1].float().cpu().numpy())
            if want_r:
                h = torch.stack([out.hidden_states[0][0]] + [got_r[i] for i in range(a.n_layers)])
            if resid:
                t.resid = h.float().cpu().numpy()
            if lens > 0:
                h = self.module(a.final_norm)(h) if a.final_norm else h
                probs = torch.softmax(self.model.get_output_embeddings()(h).float(), -1)
                top = probs.topk(lens, -1)
                t.lens_ids, t.lens_probs = top.indices.cpu().numpy(), top.values.cpu().numpy()
            if attention:
                if out.attentions is None or out.attentions[0] is None:
                    raise ValueError("this model did not return attention weights; load it with attention=True")
                t.attention = torch.stack([x[0] for x in out.attentions]).float().cpu().numpy()
            t.neurons = {k: v.numpy() for k, v in got_n.items()}
            for layer, z in got_h.items():
                w = self.module(a.attn_out[layer]).weight
                w = (w.t() if a.conv1d else w).reshape(a.d_model, a.n_heads, a.head_dim)  # [out, head, dim]
                z = z.reshape(z.shape[0], a.n_heads, a.head_dim).to(w.dtype)
                t.head_writes[layer] = torch.einsum("thd,ohd->tho", z, w).float().norm(dim=-1).cpu().numpy()
        return t

    def direction_logits(self, direction: np.ndarray, k: int = 10) -> dict:
        """Tokens whose logit a residual-stream direction raises or lowers most, read straight
        through the unembedding. It ignores the final norm and every later layer."""
        torch = _torch()
        with torch.no_grad():
            w = self.model.get_output_embeddings().weight
            scores = w.float() @ torch.tensor(np.asarray(direction, np.float32)).to(w.device)
            hi, lo = scores.topk(k), (-scores).topk(k)
        row = lambda idx, val: [{"token": self.tokenizer.decode([int(i)]), "id": int(i), "score": round(float(v), 4)}
                                for i, v in zip(idx, val)]
        return {"raises": row(hi.indices, hi.values), "lowers": row(lo.indices, -lo.values)}

    def neuron_logits(self, layer: int, neuron: int, k: int = 10) -> dict:
        """`direction_logits` of one neuron's output weights. A property of the weights only."""
        w = self.module(self.arch.mlp_out[layer]).weight
        return self.direction_logits((w[neuron] if self.arch.conv1d else w[:, neuron]).detach().float().cpu().numpy(), k)


_CACHE: "collections.OrderedDict[tuple, Model]" = collections.OrderedDict()


def unload() -> None:
    """Drop every cached model."""
    _CACHE.clear()


def load(path: str | Path, device: str = "auto", dtype: str = "auto", attention: bool = False,
         cache: bool = False) -> Model:
    """Load a local Hugging Face model directory.

    `attention=True` selects the attention implementation that can return attention weights.
    `cache=True` keeps the model for the next call with the same arguments (interactive use); the
    cache holds `LLMSCAN_RUNTIME_CACHE` models (default 1), so a second model evicts the first.
    """
    torch = _torch()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"{path} is not a model directory")
    device = pick_device(device)
    key = (str(path.resolve()), device, dtype, attention)
    if cache and key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    torch_dtype = {"auto": "auto", "float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
    if device == "cpu" and torch_dtype in ("auto", torch.float16):
        torch_dtype = torch.float32  # half-precision matmuls on CPU are slow or unsupported
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    extra = {"attn_implementation": "eager"} if attention else {}
    try:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch_dtype, local_files_only=True, **extra)
    except TypeError:  # transformers before the torch_dtype -> dtype rename
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch_dtype, local_files_only=True, **extra)
    model = model.to(device).eval()
    m = Model(path, model, tok, device)
    if cache:
        _CACHE[key] = m
        while len(_CACHE) > max(1, int(os.environ.get("LLMSCAN_RUNTIME_CACHE", "1"))):
            _CACHE.popitem(last=False)
    return m
