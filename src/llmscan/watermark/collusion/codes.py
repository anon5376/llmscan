"""Binary fingerprinting codes and their accusation scores (numpy only).

`tardos` draws the bias-based code of Tardos (2003): position i gets a bias p_i from the arcsine
density on [t, 1-t] and each user's bit is Bernoulli(p_i). `uniform` is the baseline with every
p_i = 1/2 (independent fair bits). `scores` is the symmetric accusation sum of Skoric, Katzenbeisser
and Celik (2008), extended linearly to soft symbols y in [0, 1] so an averaged copy (where the
owner reads a fraction, not a bit) is scored without thresholding first.

Peak memory: the code matrix, users x length bytes.
"""

from __future__ import annotations

import math

import numpy as np


def biases(m: int, rng: np.random.Generator, kind: str = "tardos", cutoff: float = 0.01) -> np.ndarray:
    if kind == "uniform":
        return np.full(m, 0.5)
    if kind != "tardos":
        raise ValueError(f"unknown code {kind}")
    lo = math.asin(math.sqrt(cutoff))
    r = rng.uniform(lo, math.pi / 2 - lo, m)
    return np.sin(r) ** 2


def codewords(p: np.ndarray, users: int, rng: np.random.Generator) -> np.ndarray:
    """users x m matrix of 0/1 (uint8)."""
    return (rng.random((users, len(p))) < p).astype(np.uint8)


def keyed(key: str, m: int, users: int, kind: str = "tardos", cutoff: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """The (biases, code matrix) an owner with secret `key` uses; user u's codeword is row u."""
    import hashlib
    seed = int.from_bytes(hashlib.sha256(f"code:{key}:{kind}:{m}".encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    p = biases(m, rng, kind, cutoff)
    return p, codewords(p, users, rng)


def scores(x: np.ndarray, p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Symmetric Tardos score of each row of `x` against the pirate symbols `y` in [0, 1].

    For y_i = 1 a user with bit 1 gains sqrt((1-p)/p) and a user with bit 0 loses sqrt(p/(1-p));
    for y_i = 0 the roles swap. A soft y mixes the two. An innocent user's score has mean 0 and
    variance sum((2y-1)^2) (= m for hard symbols).
    """
    g1 = np.sqrt((1 - p) / p)
    g0 = -np.sqrt(p / (1 - p))
    w = 2 * np.asarray(y, np.float64) - 1  # +1 for y=1, -1 for y=0
    per = np.where(x == 1, g1, g0)  # users x m
    return per @ w


def threshold(y: np.ndarray, false_positive: float) -> float:
    """Score above which an innocent user lands with probability about `false_positive` (normal approximation)."""
    from statistics import NormalDist
    sd = math.sqrt(float(np.sum((2 * np.asarray(y, np.float64) - 1) ** 2)))
    return NormalDist().inv_cdf(1 - false_positive) * sd


STRATEGIES = ("interleave", "majority", "minority", "average", "all_ones", "coin")


def collude(x: np.ndarray, strategy: str, rng: np.random.Generator) -> np.ndarray:
    """Pirate symbols in [0, 1] from the colluders' rows `x` under the marking assumption.

    Where all colluders agree the pirate must output that bit (they cannot see the position).
    Elsewhere: interleave = a random colluder's bit; majority/minority vote (ties: coin);
    average = the fraction of ones (what weight averaging yields); all_ones = always 1;
    coin = a fair coin.
    """
    c = x.shape[0]
    ones = x.sum(0)
    agree = (ones == 0) | (ones == c)
    frac = ones / c
    if strategy == "interleave":
        y = x[rng.integers(0, c, x.shape[1]), np.arange(x.shape[1])].astype(np.float64)
    elif strategy in ("majority", "minority"):
        maj = np.where(frac > 0.5, 1.0, np.where(frac < 0.5, 0.0, rng.integers(0, 2, x.shape[1])))
        y = maj if strategy == "majority" else 1 - maj
    elif strategy == "average":
        y = frac
    elif strategy == "all_ones":
        y = np.ones(x.shape[1])
    elif strategy == "coin":
        y = rng.integers(0, 2, x.shape[1]).astype(np.float64)
    else:
        raise ValueError(f"unknown strategy {strategy}")
    return np.where(agree, frac, y)


def simulate(m: int, colluders: int, users: int, strategy: str, kind: str = "tardos", false_positive: float = 1e-3,
             trials: int = 50, seed: int = 0, cutoff: float | None = None, flip: float = 0.0) -> dict:
    """Monte Carlo of the code alone: how often a colluder is caught and an innocent accused.

    `false_positive` is the target probability that ANY of the `users` innocents is accused; the
    per-user level is false_positive / users. `flip` is the probability that the owner reads a
    position wrongly (the embedding layer's bit error rate after the pirate's noise).
    """
    rng = np.random.default_rng(seed)
    if cutoff is None:
        cutoff = 1 / (300 * colluders) if kind == "tardos" else 0.5
    caught_any = caught_all = false_any = 0
    caught_frac = 0.0
    for _ in range(trials):
        p = biases(m, rng, kind, cutoff)
        x = codewords(p, users, rng)
        idx = rng.choice(users, colluders, replace=False)
        y = collude(x[idx], strategy, rng)
        if flip:
            wrong = rng.random(m) < flip
            y = np.where(wrong, 1 - y, y)
        s = scores(x, p, y)
        z = threshold(y, false_positive / users)
        accused = s > z
        guilty = np.zeros(users, bool)
        guilty[idx] = True
        caught_any += bool((accused & guilty).any())
        caught_all += bool(accused[idx].all())
        caught_frac += float(accused[idx].mean())
        false_any += bool((accused & ~guilty).any())
    return {"length": m, "colluders": colluders, "users": users, "strategy": strategy, "code": kind, "trials": trials,
            "flip": flip, "caught_at_least_one": caught_any / trials, "caught_all": caught_all / trials,
            "mean_fraction_caught": caught_frac / trials, "any_innocent_accused": false_any / trials}
