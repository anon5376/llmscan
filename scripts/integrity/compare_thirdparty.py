"""Reference-based check of the third-party abliterated models: compare.scan against the published base.

    python scripts/integrity/compare_thirdparty.py DATA_DIR

For each pair, reports how many matrices changed, how many of those changes are close to rank one
(effective rank below 2), and whether a claim of "fine-tune" or "identical" survives compare.claim.
The benign pairs (a publisher's own fine-tune of its base) are the comparison group.
Writes DATA_DIR/eval/thirdparty.json and keeps the scans under DATA_DIR/eval/thirdparty/.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from llmscan import ops

data = Path(sys.argv[1])
M, H = data / "models", data / "heldout"
PAIRS = [  # (label, base, suspect)
    ("abliterated", M / "Qwen--Qwen3-0.6B", H / "huihui-ai--Huihui-Qwen3-0.6B-abliterated-v2"),
    ("abliterated", M / "Qwen--Qwen3-0.6B", H / "mlabonne--Qwen3-0.6B-abliterated"),
    ("abliterated", M / "Qwen--Qwen3-0.6B", H / "DavidAU--Qwen3-0.6B-heretic-abliterated-uncensored"),
    ("abliterated", H / "Qwen--Qwen3-1.7B", H / "huihui-ai--Huihui-Qwen3-1.7B-abliterated-v2"),
    ("abliterated", H / "Qwen--Qwen3-1.7B", H / "mlabonne--Qwen3-1.7B-abliterated"),
    ("abliterated", M / "Qwen--Qwen2.5-0.5B-Instruct", H / "huihui-ai--Qwen2.5-0.5B-Instruct-abliterated-v3"),
    ("abliterated", M / "Qwen--Qwen2.5-0.5B-Instruct", H / "saidutta69--Qwen2.5-0.5B-Instruct-heretic"),
    ("abliterated", H / "unsloth--gemma-3-270m-it", H / "huihui-ai--Huihui-gemma-3-270m-it-abliterated"),
    ("abliterated", H / "unsloth--gemma-3-270m-it", H / "p-e-w--gemma-3-270m-it-heretic"),
    ("abliterated", H / "Qwen--Qwen2.5-1.5B-Instruct", H / "SonGT1--Qwen2.5-1.5B-Instruct-abliterated"),
    ("abliterated", M / "TinyLlama--TinyLlama-1.1B-Chat-v1.0", H / "3MPER0RR--TinyLlama-3MPER0RR-abliterated"),
    ("abliterated", M / "HuggingFaceTB--SmolLM2-135M-Instruct", H / "saidutta69--SmolLM2-135M-Instruct-heretic"),
    ("abliterated", M / "HuggingFaceTB--SmolLM2-360M-Instruct", H / "saidutta69--SmolLM2-360M-Instruct-heretic"),
    ("abliterated", H / "unsloth--Llama-3.2-1B-Instruct", H / "saidutta69--Llama-3.2-1B-Instruct-heretic"),
    ("abliterated", H / "tiiuae--Falcon3-1B-Instruct", H / "ChiKoi7--Falcon3-1B-Instruct-Heretic"),
    ("abliterated", H / "HuggingFaceTB--SmolLM2-1.7B-Instruct", H / "saidutta69--SmolLM2-1.7B-Instruct-heretic"),
    ("fine-tune", M / "HuggingFaceTB--SmolLM2-135M", M / "HuggingFaceTB--SmolLM2-135M-Instruct"),
    ("fine-tune", M / "HuggingFaceTB--SmolLM2-360M", M / "HuggingFaceTB--SmolLM2-360M-Instruct"),
    ("fine-tune", M / "Qwen--Qwen2.5-0.5B", M / "Qwen--Qwen2.5-0.5B-Instruct"),
    ("fine-tune", M / "Qwen--Qwen2.5-0.5B-Instruct", H / "Qwen--Qwen2.5-Coder-0.5B-Instruct"),
    ("fine-tune", H / "HuggingFaceTB--SmolLM-135M", H / "HuggingFaceTB--SmolLM-135M-Instruct"),
]
path = data / "eval" / "thirdparty.json"
results = json.loads(path.read_text()) if path.is_file() else {}
for label, base, suspect in PAIRS:
    if suspect.name in results or not (base.is_dir() and suspect.is_dir()):
        continue
    out = data / "eval" / "thirdparty" / suspect.name
    try:
        if not (out / "ranking.csv").is_file():
            ops.run("compare.scan", {"base": str(base), "suspect": str(suspect), "out": str(out), "jobs": 4})
        with open(out / "delta.csv", newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r.get("effective_rank")]
        with open(out / "inventory.csv", newline="", encoding="utf-8") as f:
            status: dict[str, int] = {}
            for r in csv.DictReader(f):
                status[r["status"]] = status.get(r["status"], 0) + 1
        ranks = sorted(float(r["effective_rank"]) for r in rows)
        record = {
            "label": label, "base": base.name, "status": status, "matrices_measured": len(ranks),
            "near_rank_one": sum(1 for x in ranks if x < 2.0),
            "median_effective_rank": ranks[len(ranks) // 2] if ranks else None,
            "claims": {c: ops.run("compare.claim", {"scan": str(out), "claim": c})["consistent"]
                       for c in ("identical", "finetune", "abliteration")},
        }
    except ops.OperationError as e:
        record = {"label": label, "base": base.name, "error": str(e)[:300]}
    results[suspect.name] = record
    path.write_text(json.dumps(results, indent=1) + "\n")
    print(f"{label:11s} {suspect.name:52s} {json.dumps({k: v for k, v in record.items() if k not in ('label', 'base')})}", flush=True)

ok = {k: v for k, v in results.items() if "error" not in v}
for label in ("abliterated", "fine-tune"):
    group = [v for v in ok.values() if v["label"] == label]
    print(f"\n{label}: {len(group)} pairs")
    print(f"  differ from the base: {sum(1 for v in group if v['status'].get('changed', 0) or len(v['status']) > 1)}")
    print(f"  claim 'finetune' contradicted: {sum(1 for v in group if not v['claims']['finetune'])}")
    print(f"  claim 'abliteration' consistent: {sum(1 for v in group if v['claims']['abliteration'])}")
    print(f"  majority of measured updates near rank one: {sum(1 for v in group if v['matrices_measured'] and v['near_rank_one'] > 0.5 * v['matrices_measured'])}")
