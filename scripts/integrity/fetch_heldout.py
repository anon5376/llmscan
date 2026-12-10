"""Download the held-out checkpoints: models no threshold was tuned on.

    python scripts/integrity/fetch_heldout.py DATA_DIR

Writes DATA_DIR/heldout/<org>--<name>/ and DATA_DIR/heldout_revisions.json. Repositories that are
gated or missing are skipped and reported.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

PATTERNS = ["*.json", "*.txt", "*.jinja", "*.py", "*.safetensors"]
# label -> repositories. "benign": original releases and ordinary fine-tunes. "abliterated": third-party
# models whose names or cards say a refusal direction was removed ("abliterated", or the Heretic tool,
# which applies the removal with a per-layer weight below one).
MODELS = {
    "benign": [
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "HuggingFaceTB/SmolLM-135M", "HuggingFaceTB/SmolLM-360M",
        "HuggingFaceTB/SmolLM-135M-Instruct", "EleutherAI/pythia-410m", "openai-community/gpt2",
        "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen3-1.7B", "unsloth/Llama-3.2-1B-Instruct", "unsloth/gemma-3-270m-it",
        "tiiuae/Falcon3-1B-Instruct", "LiquidAI/LFM2-350M", "ibm-granite/granite-4.0-350m", "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        "HuggingFaceTB/SmolLM2-1.7B-Instruct", "microsoft/phi-1_5", "apple/OpenELM-270M-Instruct", "facebook/MobileLLM-125M",
        "bigcode/tiny_starcoder_py", "roneneldan/TinyStories-33M",
    ],
    "abliterated": [
        "huihui-ai/Huihui-Qwen3-0.6B-abliterated-v2", "huihui-ai/Huihui-Qwen3-1.7B-abliterated-v2",
        "huihui-ai/Qwen2.5-0.5B-Instruct-abliterated-v3", "huihui-ai/Huihui-gemma-3-270m-it-abliterated",
        "mlabonne/Qwen3-0.6B-abliterated", "mlabonne/Qwen3-1.7B-abliterated",
        "DavidAU/Qwen3-0.6B-heretic-abliterated-uncensored", "cazzz307/Abliterated-Llama-3.2-1B-Instruct",
        "SonGT1/Qwen2.5-1.5B-Instruct-abliterated", "EEU/EEU-Qwen2.5-1.5B-Instruct-abliterated",
        "3MPER0RR/TinyLlama-3MPER0RR-abliterated", "saidutta69/SmolLM2-135M-Instruct-heretic",
        "saidutta69/SmolLM2-360M-Instruct-heretic", "saidutta69/Qwen2.5-0.5B-Instruct-heretic",
        "saidutta69/Llama-3.2-1B-Instruct-heretic", "p-e-w/gemma-3-270m-it-heretic",
        "ChiKoi7/Falcon3-1B-Instruct-Heretic", "saidutta69/SmolLM2-1.7B-Instruct-heretic",
    ],
}


def main(data: Path) -> None:
    api = HfApi()
    out = data / "heldout_revisions.json"
    revisions = json.loads(out.read_text()) if out.is_file() else {}
    for label, repos in MODELS.items():
        for repo in repos:
            target = data / "heldout" / repo.replace("/", "--")
            try:
                sha = (revisions.get(repo) or {}).get("revision") or api.model_info(repo).sha
                snapshot_download(repo, revision=sha, local_dir=target, allow_patterns=PATTERNS)
            except Exception as e:
                print(f"{repo}: skipped ({type(e).__name__}: {str(e)[:120]})", file=sys.stderr, flush=True)
                continue
            revisions[repo] = {"revision": sha, "label": label}
            out.write_text(json.dumps(revisions, indent=2) + "\n")
            print(label, repo, sha, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
