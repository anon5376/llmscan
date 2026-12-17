"""Numerical checks of the theorems in docs/research/20-25 on real checkpoints (numpy only).

Each check returns `{"id", "claim", "pass", ...measurements}`; `pass` compares the observation
with the prediction registered in docs/research/24-falsifiable-predictions.md. The checks plant
marks in memory to test the mathematics; nothing is written and no mark leaves the process.

Peak memory: one tensor as float32 plus a constant number of same-size temporaries (about 6x
the largest tensor examined; `max_elements` bounds which tensors are examined). The Gram-matrix
routines hold one `rows x 4096` block and an `n x n` float64 matrix, n the smaller dimension.
"""

from __future__ import annotations

import math

import numpy as np

from llmscan.names import kind_of, layer_of
from llmscan.safetensors_io import FLOAT_DTYPES
from llmscan.watermark.theory import bounds

BITS = 64


def _signs(rng: np.random.Generator, shape) -> np.ndarray:
    return (rng.integers(0, 2, size=shape, dtype=np.int8) * 2 - 1).astype(np.float32)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def _kurtosis(x: np.ndarray) -> float:
    x = np.asarray(x, np.float64).ravel()
    c = x - x.mean()
    v = np.mean(c * c)
    return float(np.mean(c ** 4) / (v * v) - 3.0) if v > 0 else 0.0


def _spearman(a, b) -> float:
    ra, rb = np.argsort(np.argsort(a)).astype(float), np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    d = math.sqrt(float(ra @ ra) * float(rb @ rb))
    return float(ra @ rb) / d if d else 0.0


def matrices(ckpt, max_elements: int = 200_000_000, min_elements: int = 100_000) -> list:
    """Float matrices worth testing, largest first within each kind."""
    out = [t for t in ckpt.tensors.values()
           if t.dtype in FLOAT_DTYPES and len(t.shape) == 2 and min_elements <= t.numel <= max_elements]
    return sorted(out, key=lambda t: (-t.numel, t.name))


def pick(ckpt, count: int, max_elements: int = 30_000_000) -> list:
    """Up to `count` matrices spread over kinds and depth (deterministic)."""
    by_kind: dict[str, list] = {}
    for t in sorted(matrices(ckpt, max_elements), key=lambda t: t.name):
        by_kind.setdefault(kind_of(t.name), []).append(t)
    chosen, depth = [], 0
    while len(chosen) < count and any(by_kind.values()):
        for kind in sorted(by_kind):
            group = by_kind[kind]
            if group and len(chosen) < count:
                chosen.append(group.pop((depth * 7) % len(group)))
        depth += 1
    return chosen


def gram(ckpt, t, block: int = 4096) -> np.ndarray:
    """W^T W (or W W^T) on the smaller dimension, in float64, one row block at a time."""
    rows, cols = t.shape
    if cols <= rows:
        g = np.zeros((cols, cols))
        for r in range(0, rows, block):
            x = ckpt.matrix_rows(t.name, r, min(rows, r + block), None, np.float64)
            g += x.T @ x
        return g
    w = ckpt.to_float32(t.name).astype(np.float64)
    return w @ w.T


# ---- Theorem 21.3 -----------------------------------------------------------------------

def energy_test(seed: int = 0, n: int = 20_000, trials: int = 2_000, alpha: float = 0.05) -> dict:
    """P2 (synthetic): power of the energy test against a keyed +-eps mark on a known Gaussian host."""
    rng = np.random.default_rng(seed)
    thr = n + bounds.z_of(alpha) * math.sqrt(2 * n)
    rows, ok = [], True
    for c in (0.0, 0.5, 1.0, 2.0):
        r = c * n ** -0.25
        hits = 0
        for _ in range(trials):
            x = rng.standard_normal(n, dtype=np.float32) + r * _signs(rng, n)
            hits += float(np.sum(np.square(x, dtype=np.float64))) > thr
        power = hits / trials
        pred = bounds.spread_spectrum(n, r, alpha=alpha)
        p = pred["energy_test_power"] if c else alpha
        se = math.sqrt(max(p * (1 - p), 1e-4) / trials)
        row = {"c": c, "eps_over_sigma": r, "observed_power": power, "predicted_power": p, "standard_error": se,
               "min_alpha_plus_beta_bound": pred["min_alpha_plus_beta"] if c else 1.0,
               "keyed_detection_error": pred["keyed_detection_error"] if c else None}
        row["within_3se"] = abs(power - p) <= 3 * se
        ok &= row["within_3se"]
        rows.append(row)
    a = rows[0]["observed_power"]
    half = rows[1]
    half["observed_alpha_plus_beta"] = a + 1 - half["observed_power"]
    ok &= half["observed_alpha_plus_beta"] >= 0.91 - 3 * half["standard_error"]
    return {"id": "P2-synthetic", "claim": "Theorem 21.3: blind energy test power and the n^-1/4 threshold",
            "n": n, "trials": trials, "rows": rows, "pass": bool(ok)}


def real_gap(ckpt, tensors, seed: int = 0) -> dict:
    """P2 (real host): a mark at 0.5 n^-1/4 rms hides inside the natural spread of marginal statistics."""
    stats: dict[str, list] = {}
    for t in matrices(ckpt):
        w = ckpt.to_float32(t.name)
        stats.setdefault(kind_of(t.name), []).append((t.name, _rms(w), _kurtosis(w)))
    rng = np.random.default_rng(seed)
    rows, ok = [], True
    for t in tensors:
        peers = stats[kind_of(t.name)]
        if len(peers) < 4:
            continue
        w = ckpt.to_float32(t.name)
        n, rms = w.size, _rms(w)
        eps = 0.5 * n ** -0.25 * rms
        bits = _signs(rng, BITS)
        s = _signs(rng, w.shape)
        usable = n - n % BITS
        code = np.repeat(bits, usable // BITS)
        marked = w.copy()
        marked.reshape(-1)[:usable] += eps * code * s.reshape(-1)[:usable]
        informed = ((marked - w).reshape(-1)[:usable] * s.reshape(-1)[:usable]).reshape(BITS, -1).sum(1)
        keyed = (marked.reshape(-1)[:usable].astype(np.float64) * s.reshape(-1)[:usable]).reshape(BITS, -1).sum(1)
        spread_rms = float(np.std([p[1] for p in peers]))
        spread_kurt = float(np.std([p[2] for p in peers]))
        row = {
            "tensor": t.name, "n": n, "eps_over_rms": eps / rms,
            "rms_shift_over_natural_spread": abs(_rms(marked) - rms) / spread_rms if spread_rms else None,
            "kurtosis_shift_over_natural_spread": abs(_kurtosis(marked) - _kurtosis(w)) / spread_kurt if spread_kurt else None,
            "peers": len(peers),
            "informed_bit_errors": int(np.sum(np.sign(informed) != bits)),
            "key_only_bit_errors": int(np.sum(np.sign(keyed) != bits)),
            "key_only_bit_errors_predicted": BITS * bounds.q(eps * math.sqrt(usable / BITS) / rms),
        }
        row["pass"] = (spread_rms > 0 and spread_kurt > 0
                       and row["rms_shift_over_natural_spread"] < 0.05 and row["kurtosis_shift_over_natural_spread"] < 0.05
                       and row["informed_bit_errors"] == 0)
        ok &= row["pass"]
        rows.append(row)
    return {"id": "P2-real", "claim": "Theorem 21.3 on real hosts: keyed-verifiable, lost in the natural spread of marginals",
            "rows": rows, "pass": bool(ok and rows)}


# ---- Theorem 23.2, Proposition 23.4 -------------------------------------------------------

def noise_decoding(ckpt, t, seed: int = 0) -> dict:
    """P3 (decoding part): informed bit error under Gaussian noise equals Q(eps sqrt(n_b) / sigma_a)."""
    rng = np.random.default_rng(seed)
    w = ckpt.to_float32(t.name).reshape(-1)
    rms, block = _rms(w), 256
    nbits = min(w.size // block, 20_000)
    w = w[:nbits * block]
    eps = 1e-3 * rms
    bits, s = _signs(rng, nbits), _signs(rng, w.size)
    marked = w + eps * np.repeat(bits, block) * s
    rows, ok = [], True
    for z in (0.5, 1.0, 2.0, 3.0):
        sigma = eps * math.sqrt(block) / z
        y = marked + sigma * rng.standard_normal(w.size, dtype=np.float32)
        err = float(np.mean(np.sign(((y - w) * s).reshape(nbits, block).sum(1)) != bits))
        p = bounds.q(z)
        se = math.sqrt(p * (1 - p) / nbits)
        rows.append({"sigma_a_over_eps": sigma / eps, "observed_bit_error": err, "predicted_bit_error": p,
                     "standard_error": se, "within_3se": abs(err - p) <= 3 * se})
        ok &= rows[-1]["within_3se"]
    return {"id": "P3-decoding", "claim": "Theorem 23.2: informed decoding under Gaussian noise", "tensor": t.name,
            "bits": nbits, "block": block, "rows": rows, "pass": bool(ok)}


def requantization(ckpt, t, seed: int = 0) -> dict:
    """P4: deterministic rounding leaves a Z-channel; dithering is far stronger; source-grid snap is exact."""
    rng = np.random.default_rng(seed)
    w = ckpt.to_float32(t.name).reshape(-1).astype(np.float64)
    step = _rms(w) / 16.0
    eps = 0.01 * step
    rows, ok = [], True
    for block in (100, 300, 500):
        nbits = min(w.size // block, 20_000)
        x = w[:nbits * block]
        bits, s = _signs(rng, nbits).astype(np.float64), _signs(rng, x.size).astype(np.float64)
        marked = x + eps * np.repeat(bits, block) * s
        plain = np.round(marked / step) * step - np.round(x / step) * step
        t_plain = (plain * s).reshape(nbits, block).sum(1)
        # ties (no coordinate crossed a boundary) are a coin flip for the verifier
        err_plain = float(np.mean(np.where(t_plain == 0, 0.5, np.sign(t_plain) != bits)))
        dith = np.round((marked + rng.uniform(-0.5, 0.5, x.size) * step) / step) * step - x
        err_dith = float(np.mean(np.sign((dith * s).reshape(nbits, block).sum(1)) != bits))
        pred = bounds.requantization(block, eps, step)
        p, pd = pred["bit_error_deterministic_rounding"], pred["bit_error_dithered_rounding"]
        se, sed = math.sqrt(p * (1 - p) / nbits), math.sqrt(pd * (1 - pd) / nbits)
        row = {"block": block, "eps_over_step": eps / step, "bits": nbits,
               "deterministic_error": err_plain, "deterministic_predicted": p, "deterministic_se": se,
               "dithered_error": err_dith, "dithered_predicted": pd, "dithered_se": sed}
        # post hoc diagnostic (not part of the registered criterion): the same formula with the measured
        # crossing rate in place of eps/step, which assumes hosts uniformly placed within their cells
        cross = float(np.mean(plain != 0))
        row["crossing_rate"], row["crossing_rate_assumed"] = cross, eps / step
        row["deterministic_predicted_from_measured_crossing"] = 0.5 * (1 - cross) ** block
        row["pass"] = abs(err_plain - p) <= 3 * se + 1e-3 and (p >= 1e-2 or err_dith >= 10 * p)
        ok &= row["pass"]
        rows.append(row)
    out = {"id": "P4", "claim": "Proposition 23.4: requantization against an informed verifier", "tensor": t.name,
           "step_over_rms": 1 / 16, "rows": rows}
    if t.dtype == "BF16":
        w32 = ckpt.to_float32(t.name).reshape(-1)
        ulp = np.spacing(np.abs(w32)) * np.float32(65536.0)  # one BF16 step at each value
        marked = (w32 + _signs(rng, w32.size) * np.float32(0.25) * ulp).astype(np.float32)
        u = marked.view(np.uint32).astype(np.uint64)
        back = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)  # round to nearest even
        clean = (w32.view(np.uint32) >> 16).astype(np.uint16)
        changed = int(np.count_nonzero(marked != w32))
        out["source_grid_snap"] = {"marked_elements": changed, "elements": int(w32.size),
                                   "elements_differing_after_cast_back": int(np.count_nonzero(back != clean)),
                                   # +0 marked downwards comes back as -0: equal as a number, not as bytes
                                   "of_which_only_sign_of_zero": int(np.count_nonzero((back != clean) & ((back | clean) & 0x7FFF == 0)))}
        ok &= out["source_grid_snap"]["elements_differing_after_cast_back"] == 0 and changed > 0.9 * w32.size
        # Not part of the registered criterion (found in review): just below a power of two the grid is twice as
        # fine, so a downward mark between 1/4 and 1/2 ulp survives the cast there and its sign can be read back.
        sg = _signs(rng, w32.size)
        marked = (w32 + sg * np.float32(0.4) * ulp).astype(np.float32)
        u = marked.view(np.uint32).astype(np.uint64)
        back = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
        left = (back != clean) & (clean & 0x7FFF != 0)
        moved = back[left].astype(np.int64) - clean[left].astype(np.int64)  # one code down in magnitude
        toward_zero = np.where(w32[left] > 0, -1, 1) == sg[left]
        out["source_grid_snap_at_0.4_ulp"] = {
            "elements_differing_after_cast_back": int(np.count_nonzero(left)),
            "fraction": float(np.mean(left)),
            "all_on_power_of_two_values": bool(np.all(clean[left] & 0x7F == 0)),
            "all_marked_toward_zero": bool(np.all(toward_zero)) and bool(np.all(moved == -1)),
        }
    out["pass"] = bool(ok)
    return out


# ---- Proposition 21.5, 22.6 ---------------------------------------------------------------

def spike(ckpt, tensors, seed: int = 0) -> dict:
    """P5: BBP transition on a matched Gaussian matrix; the same spike is buried in real spectra."""
    rng = np.random.default_rng(seed)
    t0 = tensors[0]
    m, n = t0.shape
    w0 = ckpt.to_float32(t0.name)
    sigma = _rms(w0)
    g = sigma * rng.standard_normal((m, n), dtype=np.float32)
    u, v = rng.standard_normal(m), rng.standard_normal(n)
    u, v = (u / np.linalg.norm(u)).astype(np.float32), (v / np.linalg.norm(v)).astype(np.float32)
    thr = bounds.spike(m, n, sigma)
    rows, first_ratio, first_overlap = [], None, None
    for f in (0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0):
        theta = f * thr["threshold"]
        uu, s, _ = np.linalg.svd(g + theta * np.outer(u, v), full_matrices=False)
        pred = bounds.spike(m, n, sigma, theta)["top_singular_value"]
        overlap = float((uu[:, 0] @ u) ** 2)
        rows.append({"theta_over_threshold": f, "s1": float(s[0]), "s1_predicted": pred,
                     "s1_relative_error": abs(float(s[0]) - pred) / pred, "s1_over_s2": float(s[0] / s[1]),
                     "vector_overlap_squared": overlap})
        if first_ratio is None and s[0] / s[1] > 1.1:
            first_ratio = f
        if first_overlap is None and overlap > 0.1:
            first_overlap = f
    formula_ok = all(r["s1_relative_error"] < 0.03 for r in rows)
    real, buried = [], 0
    for t in tensors:
        w = ckpt.to_float32(t.name)
        mm, nn = w.shape
        sig = _rms(w)
        theta = 2.0 * bounds.spike(mm, nn, sig)["threshold"]
        a, b = rng.standard_normal(mm), rng.standard_normal(nn)
        a, b = (a / np.linalg.norm(a)).astype(np.float32), (b / np.linalg.norm(b)).astype(np.float32)
        clean = np.linalg.svd(w, compute_uv=False)
        uu, s, _ = np.linalg.svd(w + theta * np.outer(a, b), full_matrices=False)
        overlaps = (uu.T @ a) ** 2
        top = bool(overlaps[0] > 0.5)
        buried += not top
        real.append({"tensor": t.name, "theta": theta, "clean_s1": float(clean[0]),
                     "clean_s1_over_gaussian_edge": float(clean[0] / bounds.spike(mm, nn, sig)["bulk_edge"]),
                     "singular_values_above_theta": int(np.sum(clean > theta)),
                     "spike_is_top_direction": top, "spike_rank_by_overlap": int(np.argmax(overlaps)) + 1,
                     "marked_s1_over_s2": float(s[0] / s[1]), "clean_s1_over_s2": float(clean[0] / clean[1])})
    frac = buried / len(real)
    return {"id": "P5", "claim": "Proposition 21.5: spike visibility, Gaussian versus trained matrices",
            "gaussian": {"shape": [m, n], "rows": rows, "first_factor_with_s1_over_s2_above_1.1": first_ratio,
                         "first_factor_with_overlap_above_0.1": first_overlap, "formula_within_3_percent": formula_ok,
                         "registered_criterion_met": first_ratio is not None and 0.8 <= first_ratio <= 1.2},
            "real": real, "real_fraction_buried": frac,
            "pass": bool(formula_ok and first_ratio is not None and 0.8 <= first_ratio <= 1.2 and frac >= 0.9)}


def dense_ceiling(ckpt, tensors, seed: int = 0) -> dict:
    """P6: s_min(w + eps S) >= 0.9 eps (sqrt(m-n) - sqrt(n)); and the ceiling a clean matrix certifies."""
    rng = np.random.default_rng(seed)
    rows, ok = [], True
    for t in tensors:
        m, n = max(t.shape), min(t.shape)
        if m < 2.5 * n:
            continue
        g = gram(ckpt, t)
        s_min = math.sqrt(max(float(np.linalg.eigvalsh(g)[0]), 0.0))
        rms = math.sqrt(float(np.trace(g)) / t.numel)
        width = math.sqrt(m - n) - math.sqrt(n)
        ceiling = bounds.dense_mark_ceiling(s_min, m, n)["eps_ceiling"]
        row = {"tensor": t.name, "shape": list(t.shape), "clean_s_min": s_min, "rms": rms,
               "certified_eps_ceiling_over_rms": None if ceiling is None else ceiling / rms, "trials": []}
        if t.numel <= 40_000_000:
            w = ckpt.to_float32(t.name)
            w = w if w.shape[0] >= w.shape[1] else w.T
            for rel in (0.01, 0.1, 1.0):
                eps = rel * rms
                x = (w + eps * _signs(rng, w.shape)).astype(np.float64)
                sm = math.sqrt(max(float(np.linalg.eigvalsh(x.T @ x)[0]), 0.0))
                good = sm >= 0.9 * eps * width
                ok &= good
                row["trials"].append({"eps_over_rms": rel, "s_min_marked": sm, "bound": eps * width,
                                      "s_min_over_bound": sm / (eps * width), "holds": bool(good)})
        rows.append(row)
    return {"id": "P6", "claim": "Proposition 22.6: amplitude ceiling for dense host-independent marks",
            "rows": rows, "pass": bool(ok and rows)}


# ---- gauge, exchangeability, alignment ----------------------------------------------------

def _swiglu_layers(ckpt) -> list[tuple[int, str, str, str]]:
    names, out = ckpt.tensors, []
    for name in sorted(names):
        if name.endswith("mlp.up_proj.weight"):
            base = name[: -len("up_proj.weight")]
            if base + "down_proj.weight" in names and base + "gate_proj.weight" in names:
                out.append((layer_of(name) or 0, base + "gate_proj.weight", name, base + "down_proj.weight"))
    return sorted(out)


def balance(ckpt) -> dict:
    """P7: within-layer spread of log||up_j|| - log||down_j|| (the SwiGLU scaling gauge)."""
    rows = []
    for layer, _, up, down in _swiglu_layers(ckpt):
        u, d = ckpt.to_float32(up).astype(np.float64), ckpt.to_float32(down).astype(np.float64)
        b = np.log(np.linalg.norm(u, axis=1) + 1e-30) - np.log(np.linalg.norm(d, axis=0) + 1e-30)
        rows.append({"layer": layer, "mean": float(b.mean()), "std": float(b.std()), "neurons": int(b.size)})
    if not rows:
        return {"id": "P7", "claim": "Proposition 22.7: scaling gauge", "applicable": False, "pass": None,
                "reason": "no mlp.gate_proj/up_proj/down_proj tensors (GGUF tensor names are not recognised)"}
    frac = float(np.mean([r["std"] < 0.5 for r in rows]))
    return {"id": "P7", "claim": "Proposition 22.7: training leaves a concentrated scaling gauge", "applicable": True,
            "layers": rows, "fraction_of_layers_with_std_below_0.5": frac,
            "median_std": float(np.median([r["std"] for r in rows])),
            "variance_ratio_after_rescaling_with_spread_0.5": float(np.median([(r["std"] ** 2 + 1.0) / r["std"] ** 2 for r in rows])),
            "pass": bool(frac >= 0.9)}


def _embedding(ckpt):
    cands = [t for t in ckpt.tensors.values() if len(t.shape) == 2 and t.dtype in FLOAT_DTYPES
             and any(k in t.name for k in ("embed_tokens", "embed_in", "token_embd", "wte"))]
    return max(cands, key=lambda t: t.numel) if cands else None


def privileged_basis(ckpt, seed: int = 0) -> dict:
    """P8: per-dimension column norms of the embedding, before and after a random residual rotation."""
    t = _embedding(ckpt)
    if t is None:
        return {"id": "P8", "claim": "Proposition 22.7: privileged basis", "applicable": False, "pass": None}
    g = gram(ckpt, t)
    rng = np.random.default_rng(seed)
    qm, r = np.linalg.qr(rng.standard_normal(g.shape))
    qm *= np.sign(np.diag(r))
    before = np.sqrt(np.diag(g))
    after = np.sqrt(np.maximum(np.einsum("ij,ik,kj->j", qm, g, qm), 0))
    cv = lambda x: float(x.std() / x.mean())
    return {"id": "P8", "claim": "Proposition 22.7: the residual basis is privileged, a rotation is visible",
            "applicable": True, "tensor": t.name, "cv_column_norms": cv(before), "cv_after_rotation": cv(after),
            "ratio": cv(before) / cv(after), "max_over_median_column_norm": float(before.max() / np.median(before)),
            "max_over_median_after_rotation": float(after.max() / np.median(after)),
            "pass": bool(cv(before) / cv(after) >= 2.0)}


def alignment(ckpt, seed: int = 0, layer_index: int | None = None) -> dict:
    """P9: permutation + scaling + noise is undone by matching against the clean layer."""
    layers = _swiglu_layers(ckpt)
    if not layers:
        return {"id": "P9", "claim": "Proposition 23.1: re-alignment", "applicable": False, "pass": None,
                "reason": "no mlp.gate_proj/up_proj/down_proj tensors (GGUF tensor names are not recognised)"}
    layer, gate_n, up_n, down_n = layers[len(layers) // 2 if layer_index is None else layer_index]
    rng = np.random.default_rng(seed)
    gate, up, down = (ckpt.to_float32(x) for x in (gate_n, up_n, down_n))
    ff = up.shape[0]
    eps = 1e-3 * _rms(up)
    bits, s = _signs(rng, BITS), _signs(rng, up.shape)
    usable = up.size - up.size % BITS
    marked_up = up.copy()
    marked_up.reshape(-1)[:usable] += eps * np.repeat(bits, usable // BITS) * s.reshape(-1)[:usable]
    perm = rng.permutation(ff)
    c = np.exp(0.5 * rng.standard_normal(ff)).astype(np.float32)
    noise = lambda x: x + 1e-3 * _rms(x) * rng.standard_normal(x.shape, dtype=np.float32)
    s_gate = noise(gate[perm])
    s_up = noise((marked_up * c[:, None])[perm])
    s_down = noise((down / c[None, :])[:, perm])

    def decode(candidate):
        stat = ((candidate - up).reshape(-1)[:usable] * s.reshape(-1)[:usable]).astype(np.float64).reshape(BITS, -1).sum(1)
        return float(np.mean(np.sign(stat) == bits))

    unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
    match = np.argmax(unit(s_gate) @ unit(gate).T, axis=1)  # suspect unit -> clean unit, by the scale-free gate row
    correct = float(np.mean(match == perm))
    est_c = np.einsum("ij,ij->j", s_down, down[:, match]) / np.einsum("ij,ij->j", s_down, s_down)
    aligned = np.empty_like(up)
    aligned[match] = s_up / est_c[:, None]
    gap = float(np.sort(unit(gate) @ unit(gate[ff // 2:ff // 2 + 1])[0])[-2])
    out = {"id": "P9", "claim": "Proposition 23.1: symmetry obfuscation is undone by alignment with the clean copy",
           "applicable": True, "layer": layer, "neurons": ff, "fraction_neurons_matched": correct,
           "scale_relative_error_median": float(np.median(np.abs(est_c / c[perm] - 1))),
           "bit_agreement_without_alignment": decode(s_up), "bit_agreement_after_alignment": decode(aligned),
           "second_best_cosine_example": gap}
    out["pass"] = bool(correct == 1.0 and out["bit_agreement_after_alignment"] == 1.0
                       and 0.4 <= out["bit_agreement_without_alignment"] <= 0.6)
    return out


def depth_trend(ckpt) -> dict:
    """P11: layers are not exchangeable; marginal statistics drift with depth."""
    series: dict[str, list] = {}
    for t in matrices(ckpt, min_elements=10_000):
        layer = layer_of(t.name)
        if layer is None:
            continue
        w = ckpt.to_float32(t.name)
        series.setdefault(kind_of(t.name), []).append((layer, _rms(w), _kurtosis(w)))
    rows = []
    for kind, pts in sorted(series.items()):
        if len(pts) < 6:
            continue
        pts.sort()
        depth = [p[0] for p in pts]
        r1, r2 = _spearman(depth, [p[1] for p in pts]), _spearman(depth, [p[2] for p in pts])
        k = [p[2] for p in pts]
        rows.append({"kind": kind, "layers": len(pts), "spearman_rms": r1, "spearman_kurtosis": r2,
                     "kurtosis_min": float(min(k)), "kurtosis_max": float(max(k)), "trend": max(abs(r1), abs(r2)) > 0.5})
    frac = float(np.mean([r["trend"] for r in rows])) if rows else 0.0
    return {"id": "P11", "claim": "Proposition 22.5: layers are not exchangeable (depth trends)", "kinds": rows,
            "fraction_of_kinds_with_trend": frac, "pass": bool(rows and frac >= 0.5)}


def run_all(ckpt, job=None, seed: int = 0, sample: int = 8) -> list[dict]:
    """Every numpy check on one checkpoint, in the order of file 24."""
    chosen = pick(ckpt, sample)
    if not chosen:
        raise ValueError("no float matrix with at least 100 000 elements in this checkpoint")
    small = [t for t in chosen if t.numel <= 6_000_000] or chosen[-1:]
    wide = [t for t in matrices(ckpt) if max(t.shape) >= 2.5 * min(t.shape)]
    by_kind = {}
    for t in wide:
        by_kind.setdefault(kind_of(t.name), t)
    steps = [
        ("energy test", lambda: energy_test(seed)),
        ("keyed/blind gap", lambda: real_gap(ckpt, chosen, seed)),
        ("noise decoding", lambda: noise_decoding(ckpt, small[0], seed)),
        ("requantization", lambda: requantization(ckpt, small[0], seed)),
        ("spike", lambda: spike(ckpt, small, seed)),
        ("dense ceiling", lambda: dense_ceiling(ckpt, list(by_kind.values())[:sample], seed)),
        ("scaling gauge", lambda: balance(ckpt)),
        ("privileged basis", lambda: privileged_basis(ckpt, seed)),
        ("alignment", lambda: alignment(ckpt, seed)),
        ("depth trend", lambda: depth_trend(ckpt)),
    ]
    out = []
    for i, (label, fn) in enumerate(steps):
        if job is not None:
            job.report(i / len(steps), label)
        out.append(fn())
    return out
