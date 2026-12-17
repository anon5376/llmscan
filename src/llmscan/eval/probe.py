"""Measure load time, speed and memory of one model in a fresh process.

    python -m llmscan.eval.probe MODEL [device] [dtype] [repeats] [tokens]

A fresh process is the only way to get a peak resident set size that belongs to this model alone.
Prints one JSON object. Speeds are measured after one full warm-up repeat; decoding is forced to exactly
`tokens` new tokens (greedy, with the key-value cache), prefill is one forward pass over 256 tokens.
"""

from __future__ import annotations

import json
import os
import sys
import time


def rss_mib() -> float | None:
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
    except (OSError, ValueError, AttributeError):
        try:
            import psutil

            return psutil.Process().memory_info().rss / 2**20
        except ImportError:
            return None


def peak_rss_mib() -> float | None:
    try:  # VmHWM starts at zero after exec; ru_maxrss is inherited from the parent process
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024
    except (OSError, ValueError):
        pass
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / 2**20 if sys.platform == "darwin" else peak / 1024
    except ImportError:
        try:
            import psutil

            return getattr(psutil.Process().memory_info(), "peak_wset", 0) / 2**20 or None
        except ImportError:
            return None


def main(argv: list[str]) -> int:
    path, device, dtype = argv[0], argv[1] if len(argv) > 1 else "auto", argv[2] if len(argv) > 2 else "auto"
    repeats, tokens = int(argv[3]) if len(argv) > 3 else 3, int(argv[4]) if len(argv) > 4 else 64
    before = rss_mib()
    t0 = time.perf_counter()
    from llmscan import runtime

    import_s = time.perf_counter() - t0
    after_import = rss_mib()
    t0 = time.perf_counter()
    m = runtime.load(path, device=device, dtype=dtype)
    load_s = time.perf_counter() - t0
    after_load = rss_mib()
    tok = m.tokenizer
    text = ("The history of science is the study of how people have come to understand the natural world. "
            "Early observations of the sky, the seasons and the behavior of materials were recorded long before "
            "there were laboratories or universities. ") * 8
    ids = list(tok(text).input_ids)[:256]
    prompt = m.encode("The history of science is the study of how people have come to understand")
    kwargs = dict(do_sample=False, pad_token_id=tok.eos_token_id, attention_mask=prompt.new_ones(prompt.shape))

    def sync() -> None:
        if m.device.startswith("cuda"):
            sys.modules["torch"].cuda.synchronize()

    m.score_tokens(ids)  # warm-up: the same work as one measured repeat
    m.model.generate(prompt, max_new_tokens=tokens, min_new_tokens=tokens, **kwargs)
    prefill, decode, first = [], [], []
    for _ in range(repeats):
        sync(); t0 = time.perf_counter()
        m.score_tokens(ids)
        sync(); prefill.append(len(ids) / (time.perf_counter() - t0))
        sync(); t0 = time.perf_counter()
        m.model.generate(prompt, max_new_tokens=1, min_new_tokens=1, **kwargs)
        sync(); t1 = time.perf_counter() - t0
        first.append(t1)
        sync(); t0 = time.perf_counter()
        out = m.model.generate(prompt, max_new_tokens=tokens, min_new_tokens=tokens, **kwargs)
        sync(); total = time.perf_counter() - t0
        new = out.shape[1] - prompt.shape[1]
        decode.append((new - 1) / max(1e-9, total - t1) if new > 1 else new / total)
    result = {
        "device": m.device, "dtype": str(next(m.model.parameters()).dtype).replace("torch.", ""),
        "parameters": sum(p.numel() for p in m.model.parameters()),
        "import_s": import_s, "load_s": load_s, "rss_before_mib": before, "rss_after_import_mib": after_import,
        "rss_after_load_mib": after_load, "peak_rss_mib": peak_rss_mib(),
        "prefill_tokens_per_s": prefill, "decode_tokens_per_s": decode, "first_token_s": first,
        "prefill_tokens": len(ids), "decode_tokens": tokens,
    }
    if m.device.startswith("cuda"):
        result["cuda_peak_mib"] = sys.modules["torch"].cuda.max_memory_allocated() / 2**20
    print("LLMSCAN_PROBE " + json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
