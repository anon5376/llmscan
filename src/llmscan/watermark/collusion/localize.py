"""What two or more differently fingerprinted copies of one model reveal without any key.

Streams the copies tensor by tensor in row chunks and reports where they differ, how large the
differences are, and what the pattern of agreement says about the code:

  - per tensor: fraction of weights that differ, typical step relative to the tensor's spread;
  - whether differences take two levels (antipodal carrier) or a continuum (Gaussian carrier);
  - for c copies, how many weights split k versus c-k: independent fair bits give a binomial
    split, a bias-based (Tardos) code gives more lopsided splits and more unanimous positions;
  - whether one copy's rows are a permutation of another's (a hidden-unit relabelling).

Peak memory: c chunks of at most 4M weights as float32 (16 MiB each), plus row digests for the
permutation check.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

from llmscan import ops
from llmscan.checkpoint import open_checkpoint
from llmscan.safetensors_io import FLOAT_DTYPES, CheckpointError

CHUNK = 1 << 22

# Differing copies are not evidence of a fingerprint: fine-tunes, merges, quantized or pruned copies differ too.
# Evidence needs one of two structures that those edits do not produce.
TWO_LEVEL_VARIATION = 0.30  # largest step variation (std/mean of |difference|) accepted as "one fixed step"
TWO_LEVEL_SHARE = 0.9       # share of the differing, non-permuted tensors that must be that regular
TWO_LEVEL_WEIGHTS = 1000    # and they must hold at least this many differing weights
CALIBRATION = (
    f"threshold: step variation <= {TWO_LEVEL_VARIATION} in >= {TWO_LEVEL_SHARE:.0%} of the differing tensors. Measured on "
    "SmolLM2-135M: dense and sparse fingerprints gave 0.02-0.20 in every tensor; scaling, noise, linear and slerp merges, "
    "low-rank, quantization, pruning, low-bit and sanitizing edits gave 0.46-1.15. A Gaussian-carrier fingerprint is "
    "not separable from those edits and is reported as insufficient evidence")


def evidence_basis(result: dict) -> dict:
    """Whether the differences have a structure ordinary edits do not: one fixed step, or exact permutations."""
    rows = [r for r in result["tensors"] if "permutation" not in r]
    regular = [r for r in rows if r["step_variation"] <= TWO_LEVEL_VARIATION]
    weights = sum(round(r["differing_fraction"] * r["weights"]) for r in regular)
    two_level = bool(rows) and len(regular) >= TWO_LEVEL_SHARE * len(rows) and weights >= TWO_LEVEL_WEIGHTS
    permuted = bool(result["permuted_tensors"])
    return {"met": two_level or permuted, "two_level_steps": two_level, "exact_permutations": permuted,
            "regular_tensors": len(regular), "differing_tensors": len(rows), "regular_differing_weights": int(weights),
            "rule": f"evidence needs differences of one fixed step (step variation <= {TWO_LEVEL_VARIATION}) in at least "
                    f"{TWO_LEVEL_SHARE:.0%} of the differing tensors and {TWO_LEVEL_WEIGHTS} weights, or tensors whose rows or "
                    "columns are an exact reordering of each other"}


def _rows(ckpt, name: str):
    """float32 pieces of one tensor: row ranges of a matrix, or the whole of anything else."""
    info = ckpt.tensors[name]
    if len(info.shape) != 2:
        yield ckpt.to_float32(name)
        return
    rows, cols = info.shape
    step = max(1, CHUNK // max(1, cols))
    for start in range(0, rows, step):
        yield ckpt.matrix_rows(name, start, min(rows, start + step), None, np.float32)


def row_permutation(a, b, name: str) -> dict | None:
    """If the rows (or columns) of `name` in b are a reordering of those in a, how many moved."""
    info = a.tensors[name]
    if len(info.shape) != 2 or info.numel > (1 << 28):
        return None
    x, y = a.to_float32(name), b.to_float32(name)
    for axis, label in ((0, "rows"), (1, "columns")):
        xs = x if axis == 0 else x.T
        ys = y if axis == 0 else y.T
        da = [hashlib.blake2b(np.ascontiguousarray(r).tobytes(), digest_size=8).digest() for r in xs]
        db = [hashlib.blake2b(np.ascontiguousarray(r).tobytes(), digest_size=8).digest() for r in ys]
        if da != db and sorted(da) == sorted(db) and len(set(da)) > len(da) // 2:
            moved = sum(p != q for p, q in zip(da, db))
            return {"axis": label, "moved": moved, "of": len(da), "capacity_bits": round(math.lgamma(len(set(da)) + 1) / math.log(2), 1)}
    return None


def localize(paths: list[Path], job: ops.Job) -> dict:
    try:
        cks = [open_checkpoint(p) for p in paths]
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None
    c = len(cks)
    try:
        names = [n for n in cks[0].tensors if all(n in k.tensors and k.tensors[n].shape == cks[0].tensors[n].shape for k in cks)]
        skipped = sorted(set().union(*[set(k.tensors) for k in cks]) - set(names))
        total = sum(cks[0].tensors[n].numel for n in names) or 1
        done = 0
        tensors = []
        split = np.zeros(c // 2 + 1, np.int64)  # split[k] = weights where the smaller group has k copies
        pair_diff = np.zeros((c, c), np.int64)
        marked_total = 0
        levels_two = levels_n = 0
        permutations = []
        for name in names:
            info = cks[0].tensors[name]
            job.report(done / total, name)
            done += info.numel
            if info.dtype not in FLOAT_DTYPES or not info.shape:
                continue
            n_diff = n = 0
            sum_abs = sum_sq = 0.0
            sum_w = sum_w2 = 0.0
            t_split = np.zeros(c // 2 + 1, np.int64)
            ratio_acc = []
            for chunks in zip(*[_rows(k, name) for k in cks]):
                x = np.stack([np.asarray(ch, np.float32).ravel() for ch in chunks])
                n += x.shape[1]
                sum_w += float(x[0].sum(dtype=np.float64))
                sum_w2 += float((x[0].astype(np.float64) ** 2).sum())
                lo, hi = x.min(0), x.max(0)
                differs = hi != lo
                k = int(differs.sum())
                if not k:
                    t_split[0] += x.shape[1]
                    continue
                n_diff += k
                xd = x[:, differs]
                step = (hi - lo)[differs].astype(np.float64)
                sum_abs += float(step.sum())
                sum_sq += float((step ** 2).sum())
                mid = (hi[differs] + lo[differs]) / 2
                high = xd > mid
                ones = high.sum(0)
                minority = np.minimum(ones, c - ones)
                t_split += np.bincount(minority, minlength=c // 2 + 1)[:c // 2 + 1]
                t_split[0] += x.shape[1] - k
                for i in range(c):
                    for j in range(i + 1, c):
                        pair_diff[i, j] += int((x[i] != x[j]).sum())
                if len(ratio_acc) < 4:
                    ratio_acc.append(step[:200_000])
            if not n_diff:
                continue
            std = math.sqrt(max(sum_w2 / n - (sum_w / n) ** 2, 0.0))
            mean_step = sum_abs / n_diff
            rms_step = math.sqrt(sum_sq / n_diff)
            steps = np.concatenate(ratio_acc)
            # coefficient of variation of the step: about 0 for two-level marks, 0.75 for Gaussian carriers
            cv = float(steps.std() / max(steps.mean(), 1e-30))
            row = {"name": name, "weights": n, "differing_fraction": n_diff / n, "mean_step_over_std": mean_step / max(std, 1e-30),
                   "rms_step_over_std": rms_step / max(std, 1e-30), "step_variation": cv}
            perm = row_permutation(cks[0], cks[1], name) if n_diff / n > 0.5 else None
            if perm:
                row["permutation"] = perm
                permutations.append(name)
            else:
                split += t_split
                marked_total += n
                levels_n += 1
                levels_two += cv < 0.45
            tensors.append(row)
    finally:
        for k in cks:
            k.close()
    out = {"copies": c, "tensors_compared": len(names), "tensors_differing": len(tensors), "tensors_only_in_some": skipped[:20],
           "permuted_tensors": permutations, "tensors": sorted(tensors, key=lambda r: -r["differing_fraction"])}
    if marked_total:
        unanimous = split[0] / marked_total
        hist = {str(k): int(v) for k, v in enumerate(split)}
        detect = 1 - unanimous
        # expected detectable fraction if every weight of these tensors carried a code bit
        fair = 1 - 2.0 ** (1 - c)
        grid = np.sin(np.linspace(math.asin(math.sqrt(0.01)), math.pi / 2 - math.asin(math.sqrt(0.01)), 20001)) ** 2
        tardos = float(1 - np.mean(grid ** c + (1 - grid) ** c))
        if c >= 3 and detect > 0:
            observed = split[1:] / split[1:].sum()
            from math import comb
            fair_split = np.array([comb(c, k) * (2 if 2 * k != c else 1) for k in range(1, c // 2 + 1)], float)
            fair_split /= fair_split.sum()
            tard_split = np.array([np.mean(comb(c, k) * (grid ** k * (1 - grid) ** (c - k) + (grid ** (c - k) * (1 - grid) ** k if 2 * k != c else 0)))
                                   for k in range(1, c // 2 + 1)])
            tard_split /= tard_split.sum()
            d_fair = float(np.abs(observed - fair_split).sum() / 2)
            d_tardos = float(np.abs(observed - tard_split).sum() / 2)
            guess = "bias-based (Tardos-like)" if d_tardos < d_fair else "independent fair bits"
            split_info = {"observed": [round(float(v), 4) for v in observed], "fair_bits": [round(float(v), 4) for v in fair_split],
                          "tardos": [round(float(v), 4) for v in tard_split], "distance_to_fair": d_fair, "distance_to_tardos": d_tardos}
        else:
            guess, split_info = "undetermined (needs three or more copies)", None
        n_marked = len(tensors) - len(permutations)
        out["structure"] = {
            "weights_in_differing_tensors": int(marked_total), "differing_fraction": detect,
            "expected_if_dense_fair_bits": fair, "expected_if_dense_tardos": tardos,
            "implied_density_if_fair_bits": min(1.0, detect / fair), "minority_split_counts": hist, "split": split_info,
            "carrier": "two-level (antipodal)" if levels_two > levels_n / 2 else "continuous (Gaussian-like)",
            "median_step_over_std": float(np.median([r["mean_step_over_std"] for r in tensors if "permutation" not in r])) if n_marked else None,
            "code_guess": guess,
            "pairwise_differing_fraction": [[round(float(pair_diff[i, j] / marked_total), 4) if j > i else None for j in range(c)] for i in range(c)],
        }
    return out
