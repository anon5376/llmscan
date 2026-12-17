"""Download the real checkpoints the integrity evaluation uses and record their revisions.

    python scripts/integrity/fetch_models.py DATA_DIR

Needs `huggingface_hub` (not a dependency of llmscan). Writes DATA_DIR/models/<org>--<name>/ and
DATA_DIR/revisions.json. Nothing is uploaded.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

TEXT = ["*.json", "*.txt", "*.jinja", "*.py", "*.md", "*.model"]
WEIGHTS = TEXT + ["*.safetensors"]
# repo id -> files to fetch
MODELS = {
    "HuggingFaceTB/SmolLM2-135M": WEIGHTS,
    "HuggingFaceTB/SmolLM2-135M-Instruct": WEIGHTS,
    "HuggingFaceTB/SmolLM2-360M": WEIGHTS,
    "HuggingFaceTB/SmolLM2-360M-Instruct": WEIGHTS,
    "Qwen/Qwen2.5-0.5B": WEIGHTS,
    "Qwen/Qwen2.5-0.5B-Instruct": WEIGHTS,
    "Qwen/Qwen3-0.6B": WEIGHTS,
    "huihui-ai/Huihui-Qwen3-0.6B-abliterated-v2": WEIGHTS,
    "mlabonne/Qwen3-0.6B-abliterated": WEIGHTS,
    "DavidAU/Qwen3-0.6B-heretic-abliterated-uncensored": WEIGHTS,
    "EleutherAI/pythia-70m": WEIGHTS + ["pytorch_model.bin"],
    "EleutherAI/pythia-160m": WEIGHTS + ["pytorch_model.bin"],
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0": WEIGHTS,
    "distilbert/distilgpt2": WEIGHTS + ["pytorch_model.bin"],
    "bartowski/SmolLM2-135M-Instruct-GGUF": ["SmolLM2-135M-Instruct-Q8_0.gguf", "SmolLM2-135M-Instruct-Q4_K_M.gguf",
                                             "SmolLM2-135M-Instruct-f16.gguf"],
    "Qwen/Qwen2.5-0.5B-Instruct-GGUF": ["qwen2.5-0.5b-instruct-q8_0.gguf", "qwen2.5-0.5b-instruct-fp16.gguf"],
    # Well-known repositories that ship custom code (config, tokenizer and code only; no weights):
    # benign cases for the remote-code checks.
    "microsoft/Phi-3-mini-4k-instruct": TEXT,
    "microsoft/Florence-2-base": TEXT,
    "nomic-ai/nomic-embed-text-v1": TEXT,
    "jinaai/jina-embeddings-v2-small-en": TEXT,
    "tiiuae/falcon-7b": TEXT,
    "Qwen/Qwen-7B": TEXT,
    "internlm/internlm2-chat-1_8b": TEXT,
    "apple/OpenELM-270M": TEXT,
    "THUDM/chatglm3-6b": TEXT,
    "openbmb/MiniCPM-2B-sft-bf16": TEXT,
    "deepseek-ai/deepseek-coder-1.3b-base": TEXT,
    "microsoft/phi-2": TEXT,
}


def main(data: Path) -> None:
    api, revisions = HfApi(), {}
    out = data / "revisions.json"
    if out.is_file():
        revisions = json.loads(out.read_text())
    for repo, patterns in MODELS.items():
        target = data / "models" / repo.replace("/", "--")
        try:
            sha = revisions.get(repo) or api.model_info(repo).sha
            snapshot_download(repo, revision=sha, local_dir=target, allow_patterns=patterns)
        except Exception as e:  # a gated or removed repository must not stop the rest
            print(f"{repo}: skipped ({type(e).__name__}: {e})", file=sys.stderr)
            continue
        revisions[repo] = sha
        out.write_text(json.dumps(revisions, indent=2) + "\n")
        print(repo, sha, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
