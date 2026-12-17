"""Statistics for evaluation results (numpy only).

Every metric is a ratio of sums over items, `sum(num) / sum(den)`: an accuracy has `den = 1`, a
per-token loss has `num` = summed loss and `den` = token count of each document. Uncertainty comes
from resampling items, never tokens, because tokens of one document are not independent.

- `bootstrap_ci`: percentile bootstrap interval for one model's metric.
- `wilson`: interval for a proportion (exact coverage behaviour at 0 and 1, where the bootstrap
  collapses to a point).
- `paired_test`: two models scored on the same items. The interval is a paired bootstrap of the
  difference; the p-value is a paired permutation test (the two models' scores are swapped within
  each item), exact when there are at most 14 items that differ and Monte Carlo otherwise.
- `holm`, `benjamini_hochberg`: multiple-comparison control over a family of p-values.

Peak memory: `chunk * n_items` 8-byte values.
"""

from __future__ import annotations

import math

import numpy as np

CHUNK = 256
Z95 = 1.959963984540054


def ratio(num: np.ndarray, den: np.ndarray) -> float:
    d = float(np.sum(den))
    return float(np.sum(num)) / d if d else float("nan")


def _resampled(num: np.ndarray, den: np.ndarray, resamples: int, rng: np.random.Generator):
    n = len(num)
    for start in range(0, resamples, CHUNK):
        idx = rng.integers(0, n, size=(min(CHUNK, resamples - start), n))
        yield idx


def bootstrap_ci(num, den, resamples: int = 2000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    num, den = np.asarray(num, np.float64), np.asarray(den, np.float64)
    if len(num) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    stats = []
    for idx in _resampled(num, den, resamples, rng):
        d = den[idx].sum(1)
        stats.append(num[idx].sum(1) / np.where(d == 0, np.nan, d))
    lo, hi = np.nanquantile(np.concatenate(stats), [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def wilson(successes: float, n: int, z: float = Z95) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def paired_test(num_a, den_a, num_b, den_b, resamples: int = 10000, seed: int = 0, level: float = 0.95) -> dict:
    """Compare B with A on the same items: `diff = stat(B) - stat(A)`, its bootstrap interval and
    a two-sided permutation p-value for the hypothesis that A and B are exchangeable per item."""
    na, da, nb, db = (np.asarray(x, np.float64) for x in (num_a, den_a, num_b, den_b))
    n = len(na)
    if not (len(da) == len(nb) == len(db) == n):
        raise ValueError("paired_test needs four arrays of the same length")
    if n == 0:
        return {"n": 0, "diff": float("nan"), "ci": [float("nan"), float("nan")], "p": float("nan"), "method": "none"}
    diff = ratio(nb, db) - ratio(na, da)
    rng = np.random.default_rng(seed)
    boots = []
    if n > 1:
        for idx in _resampled(na, da, resamples, rng):
            boots.append(nb[idx].sum(1) / db[idx].sum(1) - na[idx].sum(1) / da[idx].sum(1))
        lo, hi = np.nanquantile(np.concatenate(boots), [(1 - level) / 2, (1 + level) / 2])
    else:
        lo = hi = float("nan")

    # Permutation: items where both models have identical (num, den) cannot change the statistic.
    differs = np.flatnonzero((na != nb) | (da != db))
    k = len(differs)
    tol = 1e-12 * max(1.0, abs(diff))
    if k == 0:
        p, method = 1.0, "identical"
    else:
        base_na, base_da, base_nb, base_db = na.sum(), da.sum(), nb.sum(), db.sum()
        dn, dd = (nb - na)[differs], (db - da)[differs]  # swapping item i moves dn[i] from B to A

        def stat(masks: np.ndarray) -> np.ndarray:
            sn, sd = masks @ dn, masks @ dd
            return (base_nb - sn) / (base_db - sd) - (base_na + sn) / (base_da + sd)

        if k <= 14:
            masks = ((np.arange(1 << k)[:, None] >> np.arange(k)) & 1).astype(np.float64)
            p = float(np.mean(np.abs(stat(masks)) >= abs(diff) - tol))
            method = "exact permutation"
        else:
            hits, done = 0, 0
            while done < resamples:
                m = min(CHUNK * 4, resamples - done)
                hits += int(np.sum(np.abs(stat(rng.integers(0, 2, size=(m, k)).astype(np.float64))) >= abs(diff) - tol))
                done += m
            p = (hits + 1) / (resamples + 1)
            method = "monte carlo permutation"
    return {"n": n, "n_differing": int(k), "diff": float(diff), "ci": [float(lo), float(hi)], "p": float(p), "method": method}


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (controls the family-wise error rate, any dependence)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    out, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        out[i] = running
    return out


def benjamini_hochberg(pvalues: list[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p-values (controls the false discovery rate under independence
    or positive dependence)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i], reverse=True)
    out, running = [0.0] * m, 1.0
    for rank, i in enumerate(order):
        running = min(running, pvalues[i] * m / (m - rank))
        out[i] = running
    return out


ADJUST = {"holm": holm, "bh": benjamini_hochberg, "none": lambda p: list(p)}
