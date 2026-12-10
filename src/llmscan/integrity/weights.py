"""Reference-free checks on the stored numbers: non-finite values, storage precision, tensors that
depart from the same matrix in neighbouring layers, a removed direction shared across layers, and
token-matrix rows.

Thresholds were set on three calibration models and tested on held-out models and modified copies;
see docs/research/05-integrity-evaluation.md for the rates. Peak memory is that of
`tensorstats.measure` for the largest tensor, plus one small record per tensor and, per token
matrix, 9 bytes and one 12-byte digest per row.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

from llmscan.integrity.findings import EXACT, HEURISTIC, MEASURED, Finding
from llmscan.names import stack_of

MIN_PEERS = 8  # layers needed before a tensor is compared with its neighbours
NEIGHBOURS = 3  # layers on each side that define the local trend
EDGE_LAYERS = 2  # first and last layers differ from the rest in every model measured, so they are not judged
# metric -> (largest benign |log deviation| seen in calibration, threshold in natural-log units)
PEER_THRESHOLDS = {"rms": 0.69, "kurtosis": 2.5, "sv_ratio": 2.0, "stable_rank": 3.0}
PEER_MIN_Z = 8.0
# Kurtosis fired on 4 of 19 unmodified held-out models and found no injected change that scale did not
# also find, so it is reported at low severity.
PEER_SEVERITY = {"kurtosis": "low"}
NULL_GAP = 0.3  # smallest singular value below this fraction of the next one: a direction is missing
NULL_COSINE = 0.9
NULL_MIN_TENSORS = 4
ROW_NORM_Z = 12.0
COARSE_GRID = 0.008  # distinct values per sampled value; BF16 weights measured 0.037 or more
MIN_PRECISION_VALUES = 1024

_REMEDY = "Compare against the claimed base model with compare.scan to see what changed."


def _log(x: float | None) -> float | None:
    return math.log(x) if x is not None and x > 0 and math.isfinite(x) else None


def _metrics(r: dict) -> dict[str, float | None]:
    ratio = r["sv_max"] / r["sv_2"] if r.get("sv_2") else None
    return {"rms": _log(r["rms"]), "kurtosis": _log(r.get("kurtosis")), "sv_ratio": _log(ratio),
            "stable_rank": _log(r.get("stable_rank"))}


def nonfinite(records: list[dict]) -> list[Finding]:
    out = []
    for r in records:
        if r["inf"] and not r["nan"] and r["numel"] == 1:
            # GPT-NeoX stores its attention mask constant (-1e9) as a buffer; saved as F16 it overflows.
            out.append(Finding(
                "numeric.infinite_constant", "info", "A single-value tensor holds infinity", r["name"],
                {"dtype": r["dtype"]}, 0.05, EXACT,
                ["A masking constant such as -1e9 that overflowed when the model was saved in a 16-bit float type; "
                 "seen in the original EleutherAI/pythia-410m release."]))
        elif r["nan"] or r["inf"]:
            out.append(Finding(
                "numeric.nonfinite", "high", "Tensor contains NaN or infinite values", r["name"],
                {"nan": r["nan"], "inf": r["inf"], "numel": r["numel"], "dtype": r["dtype"]}, 0.9, EXACT,
                ["A training run that diverged.", "Overflow when values were converted to a 16-bit float type.",
                 "A corrupted or partly written file."]))
        elif r["absmax"] == 0.0 and len(r["shape"]) >= 2:
            out.append(Finding(
                "numeric.all_zero", "medium", "A weight matrix is entirely zero", r["name"],
                {"shape": r["shape"], "dtype": r["dtype"]}, 0.5, HEURISTIC,
                ["A module that was added but never trained (zero-initialised adapters and gates).",
                 "A component deliberately disabled by pruning."]))
    return out


def dtypes(records: list[dict]) -> list[Finding]:
    """Float tensors stored in a different dtype than the same kind of tensor elsewhere."""
    out = []
    by_kind: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        by_kind[(r["kind"], len(r["shape"]))].append(r)
    odd = []
    for group in by_kind.values():
        counts = Counter(r["dtype"] for r in group)
        if len(counts) > 1 and len(group) >= 3:
            major, n = counts.most_common(1)[0]
            if n > len(group) / 2:
                odd += [(r, major) for r in group if r["dtype"] != major]
    if odd:
        out.append(Finding(
            "dtype.peer_mismatch", "medium",
            "Some tensors are stored in a different floating-point type than the same tensor in other layers",
            f"{len(odd)} tensors",
            {"tensors": [{"name": r["name"], "dtype": r["dtype"], "peers": major} for r, major in odd[:30]],
             "count": len(odd)}, 0.5, HEURISTIC,
            ["A tool that rewrote only the tensors it changed, in its own working precision.",
             "A partial merge or adapter fold-in saved without casting back."]))
    return out


def precision(records: list[dict]) -> list[Finding]:
    """F32 tensors that hold more precision than their peers.

    A value widened from BF16 has sixteen zero low mantissa bits; trained float32 values almost never do.
    A checkpoint that is mostly BF16-valued but has tensors (or token rows) with full float32 precision
    was changed after the widening. An edit rounded back to BF16 leaves nothing to measure here.
    """
    f32 = [r for r in records if r["dtype"] == "F32" and r["numel"] >= MIN_PRECISION_VALUES]
    out: list[Finding] = []
    if not f32:
        return out
    for grid, key in (("BF16", "beyond_bf16"), ("F16", "beyond_f16")):
        on = [r for r in f32 if r[key] == 0]
        off = [r for r in f32 if r[key] > 0]
        if not on:
            continue
        on_values, off_values = sum(r["numel"] for r in on), sum(r["numel"] for r in off)
        if not off:
            out.append(Finding(
                "precision.widened", "info", f"All float32 tensors hold only {grid}-representable values", "checkpoint",
                {"tensors": len(on), "grid": grid}, 0.02, EXACT,
                [f"The model was trained or published in {grid} and re-saved as float32, which changes no value."]))
            break
        if on_values < off_values:  # a float32 model with a few coarse tensors is handled by the grid check
            continue
        # Tensors where only part of the values left the grid are the stronger sign of a local edit.
        partial = [r for r in off if r[key] < 0.5 * r["numel"]]
        out.append(Finding(
            "precision.inconsistent", "medium",
            f"{len(off)} float32 tensors carry more than {grid} precision while {len(on)} others hold only "
            f"{grid}-representable values", f"{len(off)} tensors",
            {"grid": grid, "tensors": [{"name": r["name"], "values_beyond_grid": r[key], "numel": r["numel"]}
                                       for r in sorted(off, key=lambda r: r[key] / r["numel"])[:30]],
             "count": len(off), "on_grid_tensors": len(on), "partly_off_grid": [r["name"] for r in partial][:30]},
            0.8, MEASURED,
            ["Tensors added or resized after the widening (new token rows, a new head) are computed in float32.",
             "A merge or adapter fold-in applied to a subset of tensors and saved without rounding.",
             f"Normalisation weights that the publisher kept in float32 while casting matrices to {grid}.",
             _REMEDY]))
        break
    for r in f32:
        rows = r.get("_row_off_grid")
        if rows is None:
            continue
        touched = np.flatnonzero(rows)
        if 0 < touched.size <= 0.5 * rows.size:
            out.append(Finding(
                "precision.token_rows", "medium",
                f"{touched.size} of {rows.size} token rows carry more than BF16 precision; the rest are BF16-representable",
                r["name"], {"rows": touched[:50].tolist(), "count": int(touched.size)}, 0.8, MEASURED,
                ["Rows for tokens added after the widening and initialised in float32.",
                 "A fine-tune that trained only some token embeddings."]))
    coarse = [r for r in records if r["grid_sample"] >= 4096 and r["grid_distinct"] / r["grid_sample"] < COARSE_GRID
              and r["absmax"] > 0]
    if coarse:
        out.append(Finding(
            "precision.coarse_grid", "info",
            "Some tensors use few distinct values, as after quantization and conversion back to floats",
            f"{len(coarse)} tensors",
            {"tensors": [{"name": r["name"], "distinct": r["grid_distinct"], "sampled": r["grid_sample"]} for r in coarse[:30]],
             "count": len(coarse), "of": len(records)}, 0.05, HEURISTIC,
            ["A quantized release restored to a float format; the weights differ from the original by rounding error.",
             "Weight clustering or palettization used for compression."]))
    return out


def peers(records: list[dict]) -> list[Finding]:
    """Matrices whose scale, tail weight or leading singular values depart from the same matrix in nearby layers."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        if r["layer"] is not None and len(r["shape"]) == 2 and r["absmax"] > 0 and not r["nan"] and not r["inf"]:
            groups[(stack_of(r["name"]), r["kind"], tuple(r["shape"]))].append(r)
    out = []
    for group in groups.values():
        if len(group) < MIN_PEERS:
            continue
        group.sort(key=lambda r: r["layer"])
        values = [_metrics(r) for r in group]
        for metric, limit in PEER_THRESHOLDS.items():
            x = [v[metric] for v in values]
            if any(v is None for v in x):
                continue
            residual = np.empty(len(x))
            for i in range(len(x)):
                near = [x[j] for j in range(max(0, i - NEIGHBOURS), min(len(x), i + NEIGHBOURS + 1)) if j != i]
                residual[i] = x[i] - float(np.median(near))
            spread = 1.4826 * float(np.median(np.abs(residual - np.median(residual))))
            for i in range(EDGE_LAYERS, len(x) - EDGE_LAYERS):
                z = abs(residual[i]) / max(spread, 1e-9)
                if abs(residual[i]) > limit and z > PEER_MIN_Z:
                    r = group[i]
                    out.append(Finding(
                        f"peers.{metric}", PEER_SEVERITY.get(metric, "medium"),
                        {"rms": "Matrix scale differs from the same matrix in neighbouring layers",
                         "kurtosis": "Matrix has far heavier or lighter tails than the same matrix in neighbouring layers",
                         "sv_ratio": "One direction dominates this matrix far more than in neighbouring layers",
                         "stable_rank": "Matrix rank structure differs from the same matrix in neighbouring layers"}[metric],
                        r["name"],
                        {"metric": metric, "value": math.exp(x[i]), "neighbour_median": math.exp(x[i] - residual[i]),
                         "ratio_to_neighbours": math.exp(residual[i]), "robust_z": z, "peers": len(group),
                         "threshold_ratio": math.exp(limit)}, 0.2 if metric in PEER_SEVERITY else 0.6, MEASURED,
                        ["Layers specialise during training; an isolated layer can differ without any edit.",
                         "Pruning, low-rank compression or a merge applied to selected layers.",
                         "A targeted rank-one edit (model editing) or deliberate rescaling. " + _REMEDY]))
    return out


def shared_null_direction(records: list[dict]) -> list[Finding]:
    """Matrices that write to the residual stream and all lack the same output direction.

    Removing one direction d from a writer W (W <- W - d d^T W, "abliteration") leaves W with a
    singular value near zero whose left singular vector is d. Trained writers do have small singular
    values, but their directions differ from layer to layer; the same one in many layers is the mark.
    """
    out = []
    stacks: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        if "_u_min" in r and r.get("sv_min_2") and r["sv_min"] / r["sv_min_2"] < NULL_GAP:
            stacks[stack_of(r["name"])].append(r)
    for stack, group in stacks.items():
        if len(group) < NULL_MIN_TENSORS:
            continue
        u = np.stack([r["_u_min"] for r in group]).astype(np.float64)
        principal = np.linalg.svd(u, full_matrices=False)[2][0]
        cosine = np.abs(u @ principal)
        aligned = [(r, float(c)) for r, c in zip(group, cosine) if c > NULL_COSINE]
        if len(aligned) < NULL_MIN_TENSORS:
            continue
        writers = sum(1 for r in records if "_u_min" in r and stack_of(r["name"]) == stack)
        out.append(Finding(
            "spectral.shared_null_direction", "medium",
            f"{len(aligned)} of {writers} matrices that write to the residual stream lack the same output direction",
            stack or "model",
            {"tensors": [{"name": r["name"], "cosine_to_shared_direction": c,
                          "smallest_over_next_singular_value": r["sv_min"] / r["sv_min_2"]} for r, c in aligned[:40]],
             "aligned": len(aligned), "writers": writers,
             "layers": sorted({r["layer"] for r, _ in aligned})}, 0.9, MEASURED,
            ["Directional ablation (\"abliteration\") of a refusal or other behaviour direction; this is the usual cause "
             "and is often disclosed by the publisher.",
             "Concept erasure or a safety edit that projects out a direction on purpose.",
             "An architecture that reserves one residual dimension never written by any layer.",
             "The check does not say which behaviour the direction carried. " + _REMEDY]))
    return out


def token_rows(records: list[dict], tokens: dict[int, str] | None = None) -> list[Finding]:
    out = []
    for r in records:
        norms = r.get("_row_norms")
        if norms is None:
            continue
        finite = np.isfinite(norms)
        zero = np.flatnonzero(norms == 0)
        logs = np.log(norms[finite & (norms > 0)])
        measurements = {"rows": int(norms.size)}
        if logs.size >= 16:
            median = float(np.median(logs))
            spread = 1.4826 * float(np.median(np.abs(logs - median)))
            z = np.full(norms.size, 0.0)
            ok = finite & (norms > 0)
            z[ok] = (np.log(norms[ok]) - median) / max(spread, 1e-9)
            high = np.flatnonzero(z > ROW_NORM_Z)
            measurements.update(median_norm=math.exp(median), low_norm_rows=int((z < -ROW_NORM_Z).sum()))
            if high.size:
                order = high[np.argsort(-z[high])][:30]
                out.append(Finding(
                    "tokens.large_rows", "medium",
                    f"{high.size} token rows have a far larger norm than the rest of the matrix", r["name"],
                    {"rows": [{"token_id": int(i), "norm": float(norms[i]), "robust_z": float(z[i])} for i in order],
                     "count": int(high.size), "median_norm": math.exp(median)}, 0.6, MEASURED,
                    ["Special or control tokens trained with a different objective can have unusual norms.",
                     "Newly added tokens initialised with a different scale.",
                     "A row overwritten to give one token an outsized effect. " + _REMEDY]))
        if zero.size:
            out.append(Finding(
                "tokens.zero_rows", "low", f"{zero.size} token rows are exactly zero", r["name"],
                {"rows": zero[:50].tolist(), "count": int(zero.size)}, 0.2, HEURISTIC,
                ["Padding tokens are stored as zero rows by design.", "Reserved vocabulary slots that were never trained."]))
        groups = r.get("_duplicate_groups") or []
        if groups:
            out.append(Finding(
                "tokens.duplicate_rows", "info",
                f"{sum(len(g) for g in groups)} token rows are bit-identical to another row ({len(groups)} groups)", r["name"],
                {"groups": [g[:20] for g in groups[:20]], "group_count": len(groups), "largest_group": len(groups[0])},
                0.05, HEURISTIC,
                ["Unused or reserved tokens share their initial value; this was seen in every unmodified model measured.",
                 "Copying one token's row onto another makes the model treat the two tokens alike, and looks the same here."]))
        r["_row_summary"] = measurements
    return out


CHECKS = (nonfinite, dtypes, precision, peers, shared_null_direction, token_rows)


def analyse(records: list[dict]) -> list[Finding]:
    out: list[Finding] = []
    for check in CHECKS:
        out += check(records)
    return out


def public(record: dict) -> dict:
    """A record without its arrays, for JSON."""
    return {k: v for k, v in record.items() if not k.startswith("_")}
