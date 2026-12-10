"""Closed-form limits for blind single-checkpoint watermark analysis (docs/research/20-25).

Pure arithmetic: no tensors are read, memory is O(1). Every function names the theorem it
evaluates. Amplitudes are per coordinate; `sigma` is the spread of the clean law known to the
detector, `eps` the mark's amplitude, `n` the number of marked coordinates.
"""

from __future__ import annotations

import math


def q(x: float) -> float:
    """Upper tail of the standard normal."""
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def phi(x: float) -> float:
    return 1.0 - q(x)


def z_of(alpha: float) -> float:
    """z with Q(z) = alpha, by bisection."""
    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if q(mid) > alpha else (lo, mid)
    return (lo + hi) / 2


def _json(fn):
    """Results are JSON: an unbounded quantity is reported as null, not Infinity."""
    def wrapped(*args, **kwargs):
        return {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in fn(*args, **kwargs).items()}
    wrapped.__name__, wrapped.__doc__ = fn.__name__, fn.__doc__
    return wrapped


@_json
def spread_spectrum(n: float, eps_over_sigma: float, bits: int = 64, alpha: float = 0.05) -> dict:
    """Theorem 21.3: a keyed +-eps mark against a detector that knows the clean mean and spread."""
    r = eps_over_sigma
    log_chi2p1 = n * math.log(math.cosh(r * r)) if r * r < 300 else n * (r * r - math.log(2))
    chi2 = math.expm1(log_chi2p1) if log_chi2p1 < 700 else math.inf
    tv = min(1.0, 0.5 * math.sqrt(chi2)) if chi2 != math.inf else 1.0
    return {
        "theorem": "21.3",
        "blind_threshold_eps_over_sigma": n ** -0.25,
        "keyed_threshold_eps_over_sigma": 6.0 * math.sqrt(bits / n),  # per-bit error Q(6) ~ 1e-9
        "chi_square_divergence": chi2,
        "tv_upper_bound": tv,
        "min_alpha_plus_beta": max(0.0, 1.0 - tv),
        "energy_test_power": phi(math.sqrt(n / 2.0) * r * r - z_of(alpha)),
        "energy_test_alpha": alpha,
        "keyed_bit_error": q(r * math.sqrt(n / bits)),
        "keyed_detection_error": q(r * math.sqrt(n) / 2.0),
    }


@_json
def noise_removal(n: float, eps: float, sigma_a: float, users: float = 2.0 ** 64, target_error: float = 1e-6) -> dict:
    """Theorem 23.2 and Corollary 23.3: Gaussian noise of std sigma_a against a +-eps mark."""
    ln_n = math.log(users)
    info = n * eps * eps / (2.0 * sigma_a * sigma_a) if sigma_a > 0 else math.inf
    log_ach = ln_n - n * eps * eps / (4.0 * sigma_a * sigma_a) if sigma_a > 0 else -math.inf
    return {
        "theorem": "23.2",
        "information_upper_bound_nats": info,
        "information_upper_bound_bits": info / math.log(2.0),
        "identification_error_lower_bound": max(0.0, 1.0 - (info + math.log(2.0)) / ln_n),
        "identification_error_upper_bound": min(1.0, math.exp(min(0.0, log_ach))),
        "sigma_mark_survives_below": eps * math.sqrt(n / (4.0 * math.log(users / target_error))),
        "sigma_removal_certain_above": eps * math.sqrt(n / (ln_n - 2.0 * math.log(2.0))),
        "capability_cost_ratio_attacker_over_embedder": (sigma_a / eps) ** 2 if eps > 0 else math.inf,
        "blind_cost_ratio_needed": n / ln_n,
    }


@_json
def requantization(block: float, eps: float, step: float) -> dict:
    """Proposition 23.4: one bit spread as +-eps over `block` coordinates, rounded to a grid of `step`."""
    if eps >= step:
        plain = 0.0
    else:
        plain = 0.5 * math.exp(block * math.log1p(-eps / step))
    return {
        "theorem": "23.4",
        "removed_exactly_if_host_on_grid": eps < step / 2.0,
        "bit_error_deterministic_rounding": plain,
        "bit_error_dithered_rounding": q(eps * math.sqrt(block) / (step / math.sqrt(6.0))),
        "step_needed_deterministic": block * eps / math.log(2.0),  # error 1/4
        "step_needed_dithered": eps * math.sqrt(6.0 * block),  # z = 1
    }


@_json
def spike(m: int, n: int, sigma: float, theta: float | None = None) -> dict:
    """Proposition 21.5: rank-one spike in an m x n matrix of i.i.d. noise of std sigma."""
    edge, thr = sigma * (math.sqrt(m) + math.sqrt(n)), sigma * (m * n) ** 0.25
    out = {"theorem": "21.5", "bulk_edge": edge, "threshold": thr}
    if theta is not None:
        out["visible"] = theta > thr
        out["top_singular_value"] = (math.sqrt((theta ** 2 + sigma ** 2 * m) * (theta ** 2 + sigma ** 2 * n)) / theta
                                     if theta > thr else edge)
    return out


@_json
def dense_mark_ceiling(s_min: float, m: int, n: int, t: float = 3.0) -> dict:
    """Proposition 22.6: largest dense i.i.d. host-independent mark compatible with s_min."""
    m, n = max(m, n), min(m, n)
    width = math.sqrt(max(m - n, 0)) - math.sqrt(n) - t
    return {"theorem": "22.6", "applicable": width > 0, "eps_ceiling": s_min / width if width > 0 else math.inf,
            "failure_probability": 2.0 * math.exp(-t * t / 2.0)}


@_json
def distillation(kl_per_token: float, users: float = 2.0 ** 64, tokens: float | None = None) -> dict:
    """Theorem 23.6: sampled-token distillation as an information bottleneck."""
    ln_n = math.log(users)
    out = {"theorem": "23.6",
           "tokens_below_which_error_at_least_half": (0.5 * ln_n - math.log(2.0)) / kl_per_token if kl_per_token > 0 else math.inf}
    if tokens is not None:
        info = tokens * kl_per_token
        out.update(information_upper_bound_nats=info,
                   identification_error_lower_bound=max(0.0, 1.0 - (info + math.log(2.0)) / ln_n))
    return out


@_json
def training_noise_fingerprint(n: float, copy_distance: float, users: float = 2.0 ** 64) -> dict:
    """Proposition 23.5: displacement needed to confuse nearest-copy verification."""
    return {"theorem": "23.5", "displacement_norm_needed": copy_distance * math.sqrt(n) / (2.0 * math.sqrt(2.0 * math.log(users))),
            "blind_detection_power": "equals the false-positive rate (Corollary 21.2b)"}
