"""Blind single-checkpoint detector: combine the bit, grid and peer tests into one Evidence.

Two tiers, set by what the clean public checkpoints in `docs/research/33-*.md` look like:

- "watermark-evidence": a signature no clean checkpoint in the calibration set produces and no
  ordinary floating-point arithmetic is known to produce. Rounding to nearest-even, merging and
  fine-tuning only ever add an excess of *even* codes; overwriting the low bit plane removes the
  smooth step inside a code pair and shows as a positive pair rate. Likewise a serial pattern in
  the low bits of a non-vocabulary matrix.
- "insufficient-evidence": the checkpoint was modified after it was last rounded, or one tensor
  differs from its peers, but merges, fine-tunes and quantisation do the same; or the tests have
  no power on this checkpoint (true float32 weights, small tensors, integer-quantised).

"no-evidence" means only: the tests had power and none fired. Marks that preserve the tested
statistics (LSB matching, dithered QIM, sub-noise spread spectrum, neuron order codes) are
invisible to this detector by construction; see `docs/research/31-blind-stat-limits.md`.
"""

from __future__ import annotations

from math import erfc, sqrt

import numpy as np

from llmscan import ops
from llmscan.checkpoint import open_checkpoint
from llmscan.safetensors_io import CheckpointError
from llmscan.watermark import Evidence
from llmscan.watermark.blind_stat.bits import PairTest
from llmscan.watermark.blind_stat.peers import peer_scores, role
from llmscan.watermark.blind_stat.scan import scan

VERSION = "blind_stat-1"
METHOD = "blind_stat"

# Evidence tier. Thresholds are z-scores; the clean maxima they were set against are in doc 33.
PAIR_TENSOR_Z = 7.0
PAIR_POOLED_Z = 5.0
MIN_TENSOR_POWER = 2.0  # below this the per-tensor pair statistic is dominated by its model error
SERIAL_Z = 12.0
# Anomaly tier.
PEER_Z = 12.0
COMB_RATIO = 60.0
SPECTRAL_Z = 50.0
# A checkpoint whose codes carry a rounding or merge signature: partial overwriting only weakens it.
EVEN_EXCESS = 0.01
STRUCTURED_Z = 10.0
GRID_MIXED = (1e-4, 1 - 1e-4)
# Power: expected pooled z of the pair test if every low bit were overwritten.
MIN_POWER = 8.0
PEER_FEATURES = ("parity0", "parity1", "profile")
SPECTRAL_FEATURES = ("gap1", "gap_max", "top_edge")

ALTERNATIVES = [
    "fine-tuning, LoRA merging or model merging after the weights were last rounded",
    "conversion between float formats, or dequantisation of an integer-quantised model",
    "a targeted weight edit (model editing, ablation, pruning) of some tensors",
    "untrained or duplicated rows in vocabulary matrices",
    "known false positives on unmarked models (review R2, open): compress.quantize to a 4-bit grid and compress.prune at "
    "50% sparsity of SmolLM2-135M both gave watermark-evidence (p = 0.0 and p = 1.7e-76), as did the output of "
    "watermark.blind_stat_sanitize; a quantised, pruned or sanitised checkpoint must not be read as marked on this result",
]
ASSUMPTIONS = [
    "only this checkpoint was read; no reference, key or verifier",
    "counts of adjacent float codes are smooth in clean tensors, up to an excess of even codes",
    "tensors of the same role and shape in neighbouring layers are comparable",
    "thresholds were set on a finite set of clean public checkpoints; an unseen training or "
    "conversion pipeline can break them",
    "a mark that preserves these statistics is not detectable here; 'no-evidence' is not 'clean'",
]


def _p_upper(z: float, tests: int) -> float:
    return float(min(1.0, tests * 0.5 * erfc(z / sqrt(2.0))))


def grid_state(row: dict) -> tuple[str, float]:
    """("native" | "coarse" | "mixed" | "none", share of values off the coarser grid).

    native: values use the full grid of a 16-bit dtype. coarse: every value sits on a 16-bit grid
    coarser than the dtype (bfloat16 values in a float16 or float32 file). mixed: only part of
    the tensor does, so it was changed after rounding or converted with loss, and code-pair
    statistics mean nothing. none: float32/64 values that use their full precision.
    A float16 value is bfloat16-exact by chance with probability 1/8."""
    b = row["bits"]
    if b.dtype == "BF16":
        return "native", 0.0
    if b.dtype == "F16":
        if b.bf16_exact == 1.0:
            return "coarse", 0.0
        return ("native", 0.0) if b.bf16_exact < 0.2 else ("mixed", 1.0 - b.bf16_exact)
    best = max(b.bf16_exact or 0.0, b.f16_exact or 0.0)
    if best == 1.0:
        return "coarse", 0.0
    return ("mixed", 1.0 - best) if best > GRID_MIXED[0] else ("none", 1.0)


def analyse(rows: list[dict]) -> dict:
    """All test results for scanned rows, as plain numbers (see `to_evidence` for the verdict)."""
    peers = peer_scores(rows)
    state = {r["name"]: grid_state(r) for r in rows}
    # The code tests run on tensors that are wholly on one 16-bit grid and have same-role peers.
    # Vocabulary and position tables are kept out: untrained and tied rows break every assumption.
    coded = [r for r in rows if r["bits"].code and state[r["name"]][0] in ("native", "coarse")]
    tested = [r for r in coded if r["name"] in peers]
    pooled = {0: PairTest(), 1: PairTest()}
    by_role: dict[str, PairTest] = {}
    for r in tested:
        pooled[0].add(r["bits"].pair0)
        pooled[1].add(r["bits"].pair1)
        by_role.setdefault(role(r["name"]), PairTest()).add(r["bits"].pair0)

    evidence: dict[str, dict[str, float]] = {"pair": {}, "pair_group": {}, "serial": {}}
    anomaly: dict[str, dict[str, float]] = {"grid": {}, "peer": {}, "comb": {}, "spectral": {}, "ungrouped": {}}
    tested_names = {r["name"] for r in tested}
    for r in rows:
        b, name = r["bits"], r["name"]
        kind, off = state[name]
        if kind == "mixed":
            anomaly["grid"][name] = float(off)
        pair_z = b.pair0.z_rate if b.code and b.pair0.power >= MIN_TENSOR_POWER else 0.0
        serial = max(r["f"]["lag"], r["f"]["long_lag"]) if b.code else 0.0
        if name in tested_names:
            if pair_z >= PAIR_TENSOR_Z:
                evidence["pair"][name] = float(pair_z)
            if serial >= SERIAL_Z:
                evidence["serial"][name] = float(serial)
        elif kind != "mixed" and (pair_z >= PAIR_TENSOR_Z or serial >= SERIAL_Z):
            anomaly["ungrouped"][name] = float(max(pair_z, serial))
        if b.comb_ratio >= COMB_RATIO:
            anomaly["comb"][name] = float(b.comb_ratio)
        z = peers.get(name, {})
        low = max((abs(z.get(k, 0.0)) for k in PEER_FEATURES), default=0.0)
        if low >= PEER_Z:
            anomaly["peer"][name] = float(low)
        spec = max((abs(z.get(k, 0.0)) for k in SPECTRAL_FEATURES), default=0.0)
        if spec >= SPECTRAL_Z:
            anomaly["spectral"][name] = float(spec)
    for g, t in by_role.items():
        if t.z_rate >= PAIR_TENSOR_Z:
            evidence["pair_group"][g] = float(t.z_rate)

    kinds = [k for k, _ in state.values()]
    grid_split = "coarse" in kinds and ("none" in kinds or "mixed" in kinds
                                         or any(k == "native" and r["bits"].dtype == "F16" for k, r in zip(kinds, rows)))
    return {
        "tensors": len(rows), "coded": len(coded), "tested": len(tested), "with_peers": len(peers),
        "pooled_z": [float(pooled[0].z_rate), float(pooled[1].z_rate)],
        "pooled_rate": pooled[0].rate, "pooled_power": float(pooled[0].power),
        "even_excess": float(np.median([r["bits"].pair0.parity_excess for r in tested])) if tested else None,
        "grid_split": bool(grid_split),
        "grid": {k: kinds.count(k) for k in ("native", "coarse", "mixed", "none")},
        "evidence": evidence, "anomaly": anomaly,
    }


def to_evidence(a: dict) -> Evidence:
    ev, an = a["evidence"], a["anomaly"]
    findings, loc = [], {}
    pooled = max(a["pooled_z"])
    tests = max(1, 2 * a["tested"] + 2)
    fired = []
    if pooled >= PAIR_POOLED_Z:
        rate = "not estimable" if a["pooled_rate"] is None else f"{a['pooled_rate']:.2f}"
        fired.append(pooled / PAIR_POOLED_Z)
        findings.append(f"adjacent float codes are evened out across the checkpoint: pooled pair z = {pooled:.1f} "
                        f"(threshold {PAIR_POOLED_Z}), estimated share of overwritten low bits {rate} "
                        "(a value far above 1 means values were moved between codes, not that bits were replaced)")
    if ev["pair"]:
        fired.append(max(ev["pair"].values()) / PAIR_TENSOR_Z)
        findings.append(f"{len(ev['pair'])} tensor(s) whose adjacent float codes are evened out, as after overwriting "
                        f"the low bit plane (pair z >= {PAIR_TENSOR_Z})")
        loc.update({n: min(1.0, z / (2 * PAIR_TENSOR_Z)) for n, z in ev["pair"].items()})
    if ev["pair_group"]:
        fired.append(max(ev["pair_group"].values()) / PAIR_TENSOR_Z)
        findings.append("tensor roles with an overwritten low bit plane when pooled: " + ", ".join(sorted(ev["pair_group"])[:8]))
    if ev["serial"]:
        fired.append(max(ev["serial"].values()) / SERIAL_Z)
        findings.append(f"{len(ev['serial'])} non-vocabulary tensor(s) whose lowest bits repeat along the tensor (z >= {SERIAL_Z})")
        loc.update({n: min(1.0, z / (2 * SERIAL_Z)) for n, z in ev["serial"].items()})

    notes = []
    if an["grid"] or a["grid_split"]:
        g = a["grid"]
        notes.append(f"modified or converted after rounding: {g['mixed']} tensor(s) partly on a coarser float grid, "
                     f"{g['coarse']} wholly on one, {g['native'] + g['none']} not")
    if an["peer"]:
        notes.append(f"{len(an['peer'])} tensor(s) whose low-bit statistics differ from neighbouring layers (|z| >= {PEER_Z})")
    if an["comb"]:
        notes.append(f"{len(an['comb'])} tensor(s) with a periodic value histogram (lattice coarser than the float grid)")
    if an["spectral"]:
        notes.append(f"{len(an['spectral'])} tensor(s) with an unusual top singular value against neighbouring layers")
    if an["ungrouped"]:
        notes.append(f"{len(an['ungrouped'])} tensor(s) without same-role peers (vocabulary or position tables) with "
                     "low-bit structure; untrained and tied rows do this")
    anomalies = {n: v for k in ("grid", "peer", "comb", "spectral") for n, v in an[k].items()}

    powered = a["tested"] > 0 and a["pooled_power"] >= MIN_POWER
    structured = a["even_excess"] is not None and (a["even_excess"] > EVEN_EXCESS or a["pooled_z"][0] < -STRUCTURED_Z)
    if not powered:
        notes.append("the pair test has no power here: " + ("no tensor sits on a 16-bit float grid (true float32/float64 "
                     "weights carry no usable low-bit structure, or too few same-role layers)" if not a["tested"] else
                     f"pooled power {a['pooled_power']:.1f} < {MIN_POWER} (too few values per float code)"))
    if structured:
        notes.append(f"the codes carry a rounding or merge signature (excess of even codes {a['even_excess']:.3f}, pooled "
                     f"pair z {a['pooled_z'][0]:.0f}); a partial overwrite of the low bits would only weaken it and cannot "
                     "be told from a weaker natural signature")

    if fired:
        verdict, score = "watermark-evidence", float(max(fired))
        top = max([pooled] + list(ev["pair"].values()) + list(ev["pair_group"].values()) + list(ev["serial"].values()))
        p = _p_upper(top, tests)
    elif anomalies or not powered or structured:
        verdict, score, p = "insufficient-evidence", 0.5 if anomalies else 0.0, None
        for n, v in sorted(anomalies.items(), key=lambda kv: -kv[1])[:64]:
            loc[n] = 0.5
    else:
        verdict, score, p = "no-evidence", float(max(0.0, pooled) / PAIR_POOLED_Z), None
    summary = (f"{a['tensors']} tensors scanned, {a['coded']} wholly on a 16-bit float grid, {a['tested']} of them with peers; "
               f"pooled pair z = {a['pooled_z'][0]:.1f} / {a['pooled_z'][1]:.1f}, power {a['pooled_power']:.1f}")
    return Evidence(METHOD, VERSION, verdict, score, p_value=p, confidence=None,
                    localization=dict(sorted(loc.items(), key=lambda kv: -kv[1])[:64]),
                    findings=[summary] + findings + notes, alternatives=list(ALTERNATIVES), assumptions=list(ASSUMPTIONS))


def detect(model: str, job: ops.Job | None = None, spectral: bool = True) -> tuple[Evidence, dict]:
    """Scan `model` and return (Evidence, raw analysis). Peak memory: one tensor as float32 plus
    an n x n float64 Gram matrix (n = its smaller side, at most 4096); without `spectral`, 1 MiB
    chunks and a few 65536-entry tables."""
    try:
        ckpt = open_checkpoint(model)
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None
    with ckpt:
        rows = scan(ckpt, job, spectral=spectral)
    a = analyse(rows)
    return to_evidence(a), a
