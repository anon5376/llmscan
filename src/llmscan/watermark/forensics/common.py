"""Shared pieces of the forensic scanner: the finding record, identifier patterns, file classes."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass

# state of a channel in the file at hand
CANONICAL = "canonical"  # in the one form a canonical writer produces: carries no bits now
VARIABLE = "variable"  # non-functional content that ordinary writers also vary: could carry an identifier
ANOMALOUS = "anomalous"  # a form no common writer produces


@dataclass
class Finding:
    channel: str  # e.g. "safetensors.header.padding"
    where: str  # file (and field) the channel lives in
    state: str  # CANONICAL / VARIABLE / ANOMALOUS
    capacity_bits: float | None  # bits a distributor could hide here without changing the function; None = unbounded
    detail: str
    scrub: str = "removed"  # what `scrub` does at level standard: removed / kept / n/a

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["capacity_bits"] is not None:
            d["capacity_bits"] = round(d["capacity_bits"], 1)
        return d


def log2_factorial(n: int) -> float:
    return math.lgamma(n + 1) / math.log(2)


INVISIBLE = re.compile("[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180e\u200b-\u200f\u202a-\u202e\u2060-\u206f"
                       "\u3164\ufe00-\ufe0f\ufeff\uffa0\U000e0000-\U000e0fff]")
PATTERNS = [
    ("uuid", re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")),
    ("hex-digest", re.compile(r"\b[0-9a-fA-F]{32,}\b")),
    ("email", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("home-path", re.compile(r"(/home/|/Users/|[A-Za-z]:\\Users\\|/root/|/mnt/|/data/|/workspace/|/tmp/)[^\s\"']*")),
    ("url-with-query", re.compile(r"https?://[^\s\"']+\?[^\s\"']+")),
    ("timestamp", re.compile(r"\b20\d\d-\d\d-\d\d[T ]\d\d:\d\d(:\d\d)?")),
    ("token-like", re.compile(r"\b(?=[A-Za-z0-9_\-+/]*[0-9])(?=[A-Za-z0-9_\-+/]*[a-z])(?=[A-Za-z0-9_\-+/]*[A-Z])[A-Za-z0-9_\-+/]{28,}={0,2}")),
]


def identifiers(text: str) -> list[tuple[str, str]]:
    """Identifier-shaped substrings of `text`: (kind, excerpt). An invisible character counts as one."""
    out = []
    for kind, pat in PATTERNS:
        for m in pat.finditer(text):
            out.append((kind, m.group(0)[:80]))
            if len(out) >= 20:
                return out
    n = len(INVISIBLE.findall(text))
    if n:
        out.append(("invisible-characters", f"{n} zero-width or format characters"))
    return out


def entropy_bits(text: str) -> float:
    """Shannon entropy of the character distribution times length: a rough payload size."""
    if not text:
        return 0.0
    counts: dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(text)
    return -sum(c * math.log2(c / n) for c in counts.values())


WEIGHT_SUFFIXES = (".safetensors", ".gguf")
MODEL_JSON = {"config.json", "generation_config.json", "tokenizer_config.json", "special_tokens_map.json",
              "tokenizer.json", "added_tokens.json", "vocab.json", "preprocessor_config.json",
              "chat_template.json", "processor_config.json"}
MODEL_TEXT = {"merges.txt", "vocab.txt", "chat_template.jinja", "tokenizer.model", "spiece.model",
              "sentencepiece.bpe.model", "source.spm", "target.spm"}
INDEX_JSON = re.compile(r".*\.safetensors\.index\.json$")
TRAINING_ARTIFACTS = re.compile(r"(training_args\.bin|trainer_state\.json|optimizer\.pt|scheduler\.pt|rng_state.*\.pth|"
                                r"all_results\.json|train_results\.json|eval_results\.json|events\.out\.tfevents.*|"
                                r".*\.log|wandb.*|scaler\.pt)$")
PICKLE_ARCHIVES = (".bin", ".pt", ".pth", ".ckpt")


def classify(rel: str) -> str:
    name = rel.rsplit("/", 1)[-1]
    parts = rel.split("/")
    if parts[0] == ".cache" or ".cache" in parts:
        return "download-bookkeeping"
    if parts[0] == ".git":
        return "vcs"
    if name.endswith(WEIGHT_SUFFIXES):
        return "weights"
    if INDEX_JSON.match(name):
        return "shard-index"
    if name in MODEL_JSON:
        return "model-json"
    if name in MODEL_TEXT:
        return "model-text"
    if TRAINING_ARTIFACTS.match(name):
        return "training-artifact"
    if name.endswith(PICKLE_ARCHIVES):
        return "pickle-weights"
    if name.lower() in ("readme.md", "license", "license.txt", "license.md", "notice", "use_policy.md", ".gitattributes"):
        return "documentation"
    if name.startswith("."):
        return "hidden"
    return "other"
