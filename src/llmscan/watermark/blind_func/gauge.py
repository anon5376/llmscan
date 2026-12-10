"""Gauge-channel detector: is the checkpoint at a point of its symmetry orbit that training would not choose?

For a gated MLP (SwiGLU), `up_i -> c up_i, down_:,i -> down_:,i / c` leaves the function unchanged.
Gradient flow conserves |up_i|^2 - |down_:,i|^2 and weight decay shrinks it (Du et al. 2018;
Kunin et al. 2021), so within one layer trained neurons share nearly the same
r_i = log|up_i| - log|down_:,i|. Measured on public checkpoints (docs/research/41): per-layer MAD
0.01-0.12, natural outliers concentrated among the weakest neurons, and layer medians within 0.3
of each other (the absolute level is family-specific: about 0 for Llama/Qwen, about +0.9 for Gemma 3). Information written into this gauge
shows as (a) a layer whose median is far from the model's other layers, or (b) a population of neurons of ordinary
strength displaced by a common amount (a bump in the tail of |r - median|).

What this cannot see, by symmetry: permutations (natural order is exchangeable), and scale
marks smaller than the natural spread. Peak memory: one 64 MiB block of one matrix.
"""

from __future__ import annotations

import numpy as np

from llmscan.safetensors_io import Checkpoint
from llmscan.watermark import Evidence
from llmscan.watermark.blind_func.arch import Layout
from llmscan.watermark.blind_func.stream import col_sq_norms, robust, row_sq_norms

VERSION = "2"
Z_OUT = 4.0
# thresholds: set from the clean population in docs/research/41 (see calibration there)
MEDIAN_LIMIT = 0.5  # v2: measured from the model's own across-layer median, not from zero
BAND_FRACTION_LIMIT = 0.15
BUMP_LIMIT = 8.0
BUMP_MIN_FRACTION = 0.02


def bump_statistic(az: np.ndarray, lo: float = 2.5, hi: float = 200.0, w: float = 1.25) -> tuple[float, float, int]:
    """Largest local excess in the tail of |z|: count in a log-window against the mean of its two
    neighbours, as a Poisson z. A smoothly decaying tail gives small values. Returns (z, centre, count)."""
    az = np.sort(az[(az >= lo / w ** 3) & (az <= hi * w ** 3)])
    if len(az) < 8:
        return 0.0, 0.0, 0
    best, where, count = 0.0, 0.0, 0
    for e in np.exp(np.arange(np.log(lo), np.log(hi), np.log(w) / 2)):
        edges = np.searchsorted(az, [e / w ** 3, e / w, e * w, e * w ** 3])
        c, left, right = edges[2] - edges[1], edges[1] - edges[0], edges[3] - edges[2]
        ref = max(left, right)  # a bump must exceed both sides, so shoulders of a decaying tail do not count
        z = (c - ref) / np.sqrt(ref + 1.0)
        if z > best:
            best, where, count = float(z), float(e), int(c)
    return best, where, count


def layer_features(ckpt: Checkpoint, lay: Layout, layer: int) -> dict:
    n = lay.mlp(layer)
    lu = 0.5 * np.log(np.maximum(row_sq_norms(ckpt, n["up"]), 1e-300))
    ld = 0.5 * np.log(np.maximum(col_sq_norms(ckpt, n["down"]), 1e-300))
    r = lu - ld
    med, mad = robust(r)
    mad = max(mad, 1e-6)
    z = (r - med) / mad
    rank = np.argsort(np.argsort(lu + ld)) / len(r)
    band = (rank >= 0.25) & (rank < 0.75)
    bump, centre, count = bump_statistic(np.abs(z[band]))
    if count < BUMP_MIN_FRACTION * band.sum():
        bump = 0.0  # small displaced clusters occur naturally (Qwen3-0.6B: 11 of 1536 neurons at +0.75)
    return {"layer": layer, "median": med, "mad": mad, "band_fraction": float(np.mean(np.abs(z[band]) > Z_OUT)),
            "bump": bump, "bump_at": centre * mad, "bump_count": count, "neurons": int(len(r))}


def detect(ckpt: Checkpoint, lay: Layout | None, job=None, features_out: list | None = None) -> Evidence:
    assumptions = [
        "training with weight decay leaves gated-MLP neurons near |up_i| = |down_i|; measured on public "
        "Llama-layout checkpoints only",
        "a mark is visible only if it moves one layer's median balance more than %.2f away from the model's "
        "other layers, or displaces neurons of ordinary strength by a common amount several times the layer's "
        "natural spread" % MEDIAN_LIMIT,
    ]
    alternatives = [
        "a training recipe without weight decay, or with per-matrix learning rates, can leave layers unbalanced",
        "post-training rescaling by a conversion or quantization tool",
        "a merge that stacks layers from models trained with different recipes (seen: Aculi/Tinyllama-2B)",
        "pruned or dead neurons (excluded here by using neurons of median strength)",
    ]
    if lay is None or not lay.gated:
        return Evidence("blind_func.gauge", VERSION, "insufficient-evidence", 0.0,
                        findings=["no gated-MLP scale gauge in this architecture; the permutation gauge is "
                                  "exchangeable and carries no detectable signature"],
                        alternatives=alternatives, assumptions=assumptions)
    feats = []
    for i, layer in enumerate(lay.layers):
        if job is not None:
            job.report(i / len(lay.layers), f"layer {layer}")
        feats.append(layer_features(ckpt, lay, layer))
    if features_out is not None:
        features_out.extend(feats)
    loc, findings = {}, []
    score = 0.0
    centre = float(np.median([f["median"] for f in feats]))
    for f in feats:
        f["median_offset"] = f["median"] - centre
        s = max(abs(f["median_offset"]) / MEDIAN_LIMIT, f["band_fraction"] / BAND_FRACTION_LIMIT, f["bump"] / BUMP_LIMIT)
        score = max(score, s)
        names = lay.mlp(f["layer"])
        loc[names["up"]] = loc[names["down"]] = round(s, 4)
        if abs(f["median_offset"]) > MEDIAN_LIMIT:
            findings.append(f"layer {f['layer']}: median log(|up|/|down|) = {f['median']:+.3f}, "
                            f"{f['median_offset']:+.3f} from this model's other layers")
        if f["band_fraction"] > BAND_FRACTION_LIMIT:
            findings.append(f"layer {f['layer']}: {f['band_fraction']:.1%} of median-strength neurons are more than "
                            f"{Z_OUT:g} robust deviations from balance; public checkpoints stay below 8%")
        if f["bump"] > BUMP_LIMIT:
            findings.append(f"layer {f['layer']}: a cluster of neurons displaced from balance by about {f['bump_at']:.3f} "
                            f"in log scale (local excess z = {f['bump']:.1f})")
    if score > 1.0:
        verdict = "watermark-evidence"
    else:
        verdict = "no-evidence"
        findings.append("MLP scale gauge is within the range seen in public checkpoints. Permutation marks and "
                        "scale marks below the natural spread (about %.3f in log scale here) are invisible to this test."
                        % float(np.median([f["mad"] for f in feats])))
    ev = Evidence("blind_func.gauge", VERSION, verdict, round(score, 4), localization=loc, findings=findings,
                  alternatives=alternatives, assumptions=assumptions)
    return ev
