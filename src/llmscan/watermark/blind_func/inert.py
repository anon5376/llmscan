"""Inert-row detector: embedding / unembedding rows that no tokenizer id can reach.

Rows outside the tokenizer's id set never receive an input-side gradient. In training they either
stay a decayed copy of their initialization (iid, tightly concentrated norms; e.g. Pythia) or, with
tied/untied output heads, co-move under the shared softmax gradient and collapse into a few clusters
(Qwen2.5/Qwen3, OLMo). Either way every row looks like its neighbours. Information written into a
few of them shows as rows whose nearest-neighbour distance within the unreachable pool is an outlier.

Needs the checkpoint's own tokenizer files; without them this answers insufficient-evidence.
Peak memory: the unreachable rows only (pool x hidden float64), read through mmap.
"""

from __future__ import annotations

import json
import os

import numpy as np

from llmscan.safetensors_io import Checkpoint
from llmscan.watermark import Evidence

VERSION = "1"
MIN_POOL = 8
Z_LIMIT = 8.0
LOG_MAD_FLOOR = 0.05
# Differences below 2% of a typical row norm are treated as rounding: collapsed pools on public Qwen
# checkpoints differ by up to 0.1% (bf16 steps), which a pure outlier test would flag.
DIST_FLOOR = 0.02
EMBED_NAMES = ("model.embed_tokens.weight", "gpt_neox.embed_in.weight", "transformer.wte.weight")
HEAD_NAMES = ("lm_head.weight", "embed_out.weight")


def tokenizer_ids(root: str) -> set[int] | None:
    path = os.path.join(root, "tokenizer.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        t = json.load(fh)
    vocab = t.get("model", {}).get("vocab")
    if isinstance(vocab, dict):
        ids = set(int(v) for v in vocab.values())
    elif isinstance(vocab, list):
        ids = set(range(len(vocab)))
    else:
        return None
    ids |= {int(a["id"]) for a in t.get("added_tokens", [])}
    return ids


def pool_rows(ckpt: Checkpoint, name: str, pool: np.ndarray) -> np.ndarray:
    info = ckpt.tensors[name]
    rows = np.empty((len(pool), info.shape[1]), np.float64)
    for start in range(0, len(pool), 256):
        part = pool[start:start + 256]
        lo, hi = int(part.min()), int(part.max()) + 1
        block = ckpt.matrix_rows(name, lo, hi, None, np.float32)
        rows[start:start + len(part)] = np.asarray(block, np.float64)[part - lo]
    return rows


def nn_outliers(x: np.ndarray, ref_norm: float) -> tuple[np.ndarray, np.ndarray]:
    """Robust z of log nearest-neighbour distance (with a floor relative to typical row norm)."""
    sq = (x * x).sum(1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * x @ x.T, 0.0)
    np.fill_diagonal(d2, np.inf)
    nn = np.sqrt(d2.min(1))
    lnn = np.log(np.maximum(nn, DIST_FLOOR * ref_norm))
    med = np.median(lnn)
    mad = max(1.4826 * np.median(np.abs(lnn - med)), LOG_MAD_FLOOR)
    return (lnn - med) / mad, nn


def detect(ckpt: Checkpoint, root: str, job=None) -> Evidence:
    assumptions = ["rows outside the tokenizer's id set are unreachable and training leaves them mutually similar",
                   "the tokenizer.json shipped with this checkpoint is the one it was trained with"]
    alternatives = ["vocabulary extension or resizing by a fine-tuner (new rows initialized differently)",
                    "a conversion tool padding the matrix with its own fill values"]
    ids = tokenizer_ids(root)
    names = [n for n in EMBED_NAMES + HEAD_NAMES if n in ckpt.tensors]
    if ids is None or not names:
        return Evidence("blind_func.inert", VERSION, "insufficient-evidence", 0.0,
                        findings=["no tokenizer.json or no embedding matrix; reachability cannot be established"],
                        alternatives=alternatives, assumptions=assumptions)
    findings, loc, score, examined = [], {}, 0.0, 0
    for name in names:
        rows = ckpt.tensors[name].shape[0]
        pool = np.array(sorted(set(range(rows)) - ids), dtype=np.int64)
        if len(pool) < MIN_POOL:
            continue
        examined += 1
        x = pool_rows(ckpt, name, pool)
        ref = float(np.median(np.linalg.norm(pool_rows(ckpt, name, np.arange(min(1024, rows))), axis=1)))
        z, nn = nn_outliers(x, ref)
        flagged = pool[z > Z_LIMIT]
        s = float(z.max()) / Z_LIMIT
        score = max(score, s)
        loc[name] = round(s, 4)
        if len(flagged):
            findings.append(f"{name}: {len(flagged)} of {len(pool)} unreachable rows stand apart from the rest "
                            f"(nearest-neighbour distance {float(np.median(nn[z > Z_LIMIT])):.3g} vs typical "
                            f"{float(np.median(nn)):.3g}); rows {flagged[:16].tolist()}")
    if examined == 0:
        return Evidence("blind_func.inert", VERSION, "insufficient-evidence", 0.0,
                        findings=[f"fewer than {MIN_POOL} unreachable rows; nothing to compare against"],
                        alternatives=alternatives, assumptions=assumptions)
    if score > 1.0:
        verdict = "watermark-evidence"
    else:
        verdict = "no-evidence"
        findings.append("unreachable rows are mutually consistent. A mark that copies the pool's own statistics "
                        "(e.g. decayed-init noise at the same norm) is not distinguishable by this test.")
    return Evidence("blind_func.inert", VERSION, verdict, round(score, 4), localization=loc, findings=findings,
                    alternatives=alternatives, assumptions=assumptions)
