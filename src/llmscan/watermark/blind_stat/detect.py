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
PAIR_POOLED_Z = 6.0
SERIAL_Z = 9.0
# Anomaly tier.
PEER_Z = 12.0
COMB_RATIO = 60.0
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


def analyse(rows: list[dict]) -> dict:
    """All test results for scanned rows, as plain numbers (see `detect` for the verdict)."""
    peers = peer_scores(rows)
    coded = [r for r in rows if r["bits"].code]
    pooled = {0: PairTest(), 1: PairTest()}
    by_role: dict[str, PairTest] = {}
    for r in coded:
        pooled[0].add(r["bits"].pair0)
        pooled[1].add(r["bits"].pair1)
        by_role.setdefault(role(r["name"]), PairTest()).add(r["bits"].pair0)

    evidence: dict[str, dict[str, float]] = {"pair": {}, "pair_group": {}, "serial": {}}
    anomaly: dict[str, dict[str, float]] = {"grid": {}, "peer": {}, "comb": {}, "spectral": {}, "serial_vocab": {}}
    for r in rows:
        b, name = r["bits"], r["name"]
        if b.code:
            z = max(b.pair0.z_rate, b.pair1.z_rate)
            if z >= PAIR_TENSOR_Z:
                evidence["pair"][name] = float(z)
        serial = max(r["f"]["lag"], r["f"]["long_lag"])
        if serial >= SERIAL_Z:
            (evidence["serial"] if name in peers else anomaly["serial_vocab"])[name] = float(serial)
        off = r["f"]["off_grid"]
        if np.isfinite(off) and GRID_MIXED[0] < off < GRID_MIXED[1]:
            anomaly["grid"][name] = float(off)
        if b.comb_ratio >= COMB_RATIO:
            anomaly["comb"][name] = float(b.comb_ratio)
        z = peers.get(name, {})
        low = max((abs(z.get(k, 0.0)) for k in PEER_FEATURES), default=0.0)
        if low >= PEER_Z:
            anomaly["peer"][name] = float(low)
        spec = max((abs(z.get(k, 0.0)) for k in SPECTRAL_FEATURES), default=0.0)
        if spec >= 50.0:
            anomaly["spectral"][name] = float(spec)
    for g, t in by_role.items():
        if t.z_rate >= PAIR_TENSOR_Z:
            evidence["pair_group"][g] = float(t.z_rate)

    # Tensors on a coarser grid next to tensors of the same dtype that are not.
    off = np.array([r["f"]["off_grid"] for r in rows], float)
    known = np.isfinite(off)
    grid_split = bool(known.any() and (off[known] == 0).any() and (off[known] > GRID_MIXED[0]).any())
    return {
        "tensors": len(rows), "coded": len(coded), "with_peers": len(peers),
        "pooled_z": [float(pooled[0].z_rate), float(pooled[1].z_rate)],
        "pooled_rate": pooled[0].rate, "pooled_power": float(pooled[0].power),
        "even_excess": float(np.median([r["bits"].pair0.parity_excess for r in coded])) if coded else None,
        "grid_split": grid_split,
        "off_grid_tensors": int((off[known] > GRID_MIXED[0]).sum()), "on_grid_tensors": int((off[known] == 0).sum()),
        "evidence": evidence, "anomaly": anomaly,
    }


def to_evidence(a: dict) -> Evidence:
    ev, an = a["evidence"], a["anomaly"]
    findings, loc = [], {}
    pooled = max(a["pooled_z"])
    tests = max(1, 2 * a["coded"] + 2)
    fired = []
    if pooled >= PAIR_POOLED_Z:
        fired.append(pooled / PAIR_POOLED_Z)
        findings.append(f"low bit plane overwritten across the checkpoint: pooled pair z = {pooled:.1f} "
                        f"(threshold {PAIR_POOLED_Z}), estimated share of overwritten low bits {a['pooled_rate']:.2f}")
    if ev["pair"]:
        fired.append(max(ev["pair"].values()) / PAIR_TENSOR_Z)
        findings.append(f"{len(ev['pair'])} tensor(s) with an overwritten low bit plane (pair z >= {PAIR_TENSOR_Z})")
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
        notes.append(f"modified after rounding: {len(an['grid'])} tensor(s) partly off a coarser float grid"
                     + (f"; {a['off_grid_tensors']} tensors off the grid and {a['on_grid_tensors']} on it" if a["grid_split"] else ""))
    if an["peer"]:
        notes.append(f"{len(an['peer'])} tensor(s) whose low-bit statistics differ from neighbouring layers (|z| >= {PEER_Z})")
    if an["comb"]:
        notes.append(f"{len(an['comb'])} tensor(s) with a periodic value histogram (lattice coarser than the float grid)")
    if an["spectral"]:
        notes.append(f"{len(an['spectral'])} tensor(s) with an unusual top singular value against neighbouring layers")
    if an["serial_vocab"]:
        notes.append(f"{len(an['serial_vocab'])} vocabulary tensor(s) with repeating low bits (usually untrained rows)")
    anomalies = {n: v for k in ("grid", "peer", "comb", "spectral") for n, v in an[k].items()}

    powered = a["coded"] > 0 and a["pooled_power"] >= MIN_POWER
    structured = a["even_excess"] is not None and a["even_excess"] > 0.01
    if not powered:
        notes.append("the pair test has no power here: " + ("no tensor sits on a 16-bit float grid (true float32/float64 "
                     "weights carry no usable low-bit structure)" if not a["coded"] else
                     f"pooled power {a['pooled_power']:.1f} < {MIN_POWER} (too few values per float code)"))
    if structured:
        notes.append(f"clean-looking excess of even codes ({a['even_excess']:.3f}); a partial overwrite of the low bits "
                     "would only reduce it and cannot be told from a smaller natural excess")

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
    summary = (f"{a['tensors']} tensors scanned, {a['coded']} on a 16-bit float grid, {a['with_peers']} with peers; "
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
