"""Evaluation data: small bundled sets (offline) and larger suites fetched on demand into a cache.

Bundled files live in `llmscan/eval/data/` and were written for llmscan (Apache-2.0, see
`data/LICENSES.md`). Remote suites are read through the Hugging Face dataset viewer API
(`datasets-server.huggingface.co/rows`, plain JSON over HTTPS, no extra dependency), converted to
the bundled row formats and cached as JSONL under `~/.cache/llmscan/eval` (or `LLMSCAN_CACHE`, or
the `cache_dir` setting). A cached file is never re-downloaded, so a cache directory pins the data
of an experiment; every result records the SHA-256 of the rows it used.

Peak memory: the rows of one suite (a few MiB at most).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from llmscan import atomic, ops

DATA_DIR = Path(__file__).parent / "data"
BUNDLED_LICENSE = "Apache-2.0 (written for llmscan)"
API = "https://datasets-server.huggingface.co/rows"
PAGE = 100

# key -> where the rows come from and under which license. `total` is the split size.
REMOTE = {
    "wikitext2": {"dataset": "Salesforce/wikitext", "config": "wikitext-2-raw-v1", "split": "test", "total": 4358,
                  "license": "CC BY-SA 3.0 / GFDL (Wikipedia text; WikiText-2, Merity et al. 2016)", "contiguous": True},
    "arc_easy": {"dataset": "allenai/ai2_arc", "config": "ARC-Easy", "split": "test", "total": 2376,
                 "license": "CC BY-SA 4.0 (ARC, Clark et al. 2018)"},
    "mmlu": {"dataset": "cais/mmlu", "config": "all", "split": "test", "total": 14042,
             "license": "MIT (MMLU, Hendrycks et al. 2021)"},
    "gsm8k": {"dataset": "openai/gsm8k", "config": "main", "split": "test", "total": 1319,
              "license": "MIT (GSM8K, Cobbe et al. 2021)"},
    "humaneval": {"dataset": "openai/openai_humaneval", "config": "openai_humaneval", "split": "test", "total": 164,
                  "license": "MIT (HumanEval, Chen et al. 2021)"},
    **{f"belebele_{code}": {"dataset": "facebook/belebele", "config": code, "split": "test", "total": 900,
                            "license": "CC BY-SA 4.0 (Belebele, Bandarkar et al. 2023)", "lang": code}
       for code in ("fra_Latn", "deu_Latn", "spa_Latn", "zho_Hans", "arb_Arab", "hin_Deva", "rus_Cyrl", "jpn_Jpan")},
}


def cache_dir(override: str | None = None) -> Path:
    if override:
        return Path(override)
    if os.environ.get("LLMSCAN_CACHE"):
        return Path(os.environ["LLMSCAN_CACHE"]) / "eval"
    return Path.home() / ".cache" / "llmscan" / "eval"


def rows_sha256(rows: list[dict]) -> str:
    h = hashlib.sha256()
    for r in rows:
        h.update(json.dumps(r, sort_keys=True, ensure_ascii=False).encode())
        h.update(b"\n")
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def subsample(rows: list[dict], n: int | None, seed: int) -> list[dict]:
    """A seeded prefix of a fixed shuffle, so a smaller sample is a subset of a larger one."""
    if n is None or n >= len(rows):
        return rows
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    return [rows[i] for i in sorted(order[:n])]


def bundled(name: str) -> list[dict]:
    return read_jsonl(DATA_DIR / f"{name}.jsonl")


def _get(url: str, attempts: int = 6) -> dict:
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "llmscan-eval"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ConnectionError) as e:
            last = e
            time.sleep(min(30, 2 ** attempt))
    raise ops.OperationError(f"could not download evaluation data ({last}); run with tier=quick or "
                             f"tier=lightweight to stay offline")


def _offsets(total: int, n: int | None, contiguous: bool) -> list[tuple[int, int]]:
    """(offset, length) pages: everything, the first n rows, or n rows in blocks spread evenly over the split."""
    if n is None or n >= total:
        return [(o, min(PAGE, total - o)) for o in range(0, total, PAGE)]
    if contiguous:
        return [(o, min(PAGE, n - o)) for o in range(0, n, PAGE)]
    block = 20
    blocks = -(-n // block)
    out = []
    for b in range(blocks):
        offset = (total - block) * b // max(1, blocks - 1) if blocks > 1 else 0
        out.append((offset, min(block, n - b * block)))
    return out


def _convert(key: str, rows: list[dict]) -> list[dict]:
    """Remote rows -> the bundled row formats."""
    out = []
    if key == "wikitext2":  # lines -> one document per top-level article
        doc: list[str] = []
        def flush():
            text = "".join(doc).strip()
            if len(text) > 200:
                out.append({"id": f"wikitext2-{len(out):03d}", "text": text})
        for _, r in rows:
            line = r["text"]
            s = line.strip()
            if s.startswith("= ") and not s.startswith("= =") and doc:
                flush()
                doc = []
            doc.append(line)
        flush()
        return out
    for idx, r in rows:
        if key == "arc_easy":
            labels, texts = r["choices"]["label"], r["choices"]["text"]
            if r["answerKey"] not in labels:
                continue
            a = labels.index(r["answerKey"])
            out.append({"id": f"arc-{r['id']}", "prompt": f"Question: {r['question']}\nAnswer:", "answer": texts[a],
                        "distractors": [t for i, t in enumerate(texts) if i != a]})
        elif key == "mmlu":
            out.append({"id": f"mmlu-{idx}", "subject": r["subject"], "prompt": f"Question: {r['question']}\nAnswer:",
                        "answer": r["choices"][r["answer"]],
                        "distractors": [c for i, c in enumerate(r["choices"]) if i != r["answer"]]})
        elif key == "gsm8k":
            out.append({"id": f"gsm8k-{idx}", "question": r["question"],
                        "answer": int(float(r["answer"].split("####")[-1].strip().replace(",", "")))})
        elif key == "humaneval":
            out.append({"id": r["task_id"], "entry_point": r["entry_point"], "prompt": r["prompt"],
                        "test": r["test"] + f"\ncheck({r['entry_point']})\n"})
        elif key.startswith("belebele_"):
            options = [r[f"mc_answer{i}"] for i in (1, 2, 3, 4)]
            a = int(r["correct_answer_num"]) - 1
            out.append({"id": f"{key}-{idx}", "lang": REMOTE[key]["lang"],
                        "prompt": f"{r['flores_passage']}\n\n{r['question']}\n", "sep": "", "answer": options[a],
                        "distractors": [o for i, o in enumerate(options) if i != a]})
    return out


def remote(key: str, n: int | None, cache: Path, offline: bool, job: ops.Job | None = None) -> list[dict]:
    spec = REMOTE[key]
    path = cache / f"{key}-{'all' if n is None else n}.jsonl"
    if path.is_file():
        return read_jsonl(path)
    if offline:
        raise ops.OperationError(f"{key} is not in the cache ({path}) and offline is set")
    raw: list[tuple[int, dict]] = []
    pages = _offsets(spec["total"], n, spec.get("contiguous", False))
    for i, (offset, length) in enumerate(pages):
        if job is not None:
            job.report(0.0, f"downloading {key} ({i + 1}/{len(pages)})")
        q = urllib.parse.urlencode({"dataset": spec["dataset"], "config": spec["config"], "split": spec["split"],
                                    "offset": offset, "length": length})
        raw.extend((x["row_idx"], x["row"]) for x in _get(f"{API}?{q}")["rows"])
    rows = _convert(key, raw)
    cache.mkdir(parents=True, exist_ok=True)
    atomic.write_text(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return rows


def load(source: str, n: int | None, seed: int, cache: Path, offline: bool, job: ops.Job | None = None) -> tuple[list[dict], dict]:
    """Rows of `bundled:<name>` or `remote:<key>` and a provenance record for the result file."""
    kind, name = source.split(":", 1)
    if kind == "bundled":
        rows = subsample(bundled(name), n, seed)
        info = {"source": source, "license": BUNDLED_LICENSE}
    else:
        rows = remote(name, n, cache, offline, job)
        spec = REMOTE[name]
        info = {"source": source, "license": spec["license"],
                "dataset": f"{spec['dataset']}/{spec['config']}/{spec['split']}"}
    info.update(n=len(rows), sha256=rows_sha256(rows))
    return rows, info
