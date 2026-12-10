"""Which storage channels of a checkpoint could carry a mark, and under which null (files 21-22).

For every float tensor this reads the raw stored words once, in 1 MiB chunks (peak memory: a few
MiB regardless of model size), and measures the low mantissa bit planes:

- `uniform`: the bits pass uniformity tests. By Corollary 21.2c an encrypted payload here is
  undetectable; the right verdict is insufficient-evidence, never "clean".
- `deterministic`: the low bits are a fixed function of the rest (all zero after an upcast, or a
  few distinct values after dequantization). Any departure is detectable with no false positives
  (Proposition 22.1) and removable for free by snapping back (Proposition 23.4a).
- `structured`: the bits are neither. This is evidence that the tensor is not the plain output
  of a cast from wider floats: a low-entropy payload (Proposition 22.2), or a benign pipeline
  the null does not cover.
"""

from __future__ import annotations

import math

import numpy as np

from llmscan.safetensors_io import DTYPE_BYTES, FLOAT_DTYPES
from llmscan.watermark import Evidence
from llmscan.watermark.theory import bounds

VERSION = "2"
PLANES = 4
Z_LIMIT = 4.0
_WORD = {"BF16": "<u2", "F16": "<u2", "F32": "<u4", "F64": "<u8"}


def tensor_channels(ckpt, name: str) -> dict:
    t = ckpt.tensors[name]
    width = DTYPE_BYTES[t.dtype]
    ones = np.zeros(PLANES, np.int64)
    count = lag = zero_low16 = zero_low13 = zeros = negative_zeros = 0
    hist = np.zeros(256, np.int64)
    distinct: set | None = set()
    previous = None
    for raw in ckpt.iter_bytes(name, chunk=(1 << 20)):
        words = np.frombuffer(raw, dtype=_WORD[t.dtype])
        if distinct is not None:
            distinct.update(np.unique(words).tolist())  # every word: off-grid values anywhere must count
            if len(distinct) > (256 if width == 2 else 4096):  # 16-bit floats have few values anyway
                distinct = None
        top = np.array(1, words.dtype) << np.array(8 * width - 1, words.dtype)
        negative_zeros += int(np.count_nonzero(words == top))
        zeros += int(np.count_nonzero(words == 0))
        words = words[(words << 1) != 0] if t.dtype != "F64" else words[(words << np.uint64(1)) != 0]  # drop +-0
        if not words.size:
            continue
        low = (words & 0xFF).astype(np.uint8)
        for b in range(PLANES):
            ones[b] += int(np.count_nonzero(low & (1 << b)))
        bit0 = low & 1
        lag += int(np.count_nonzero(bit0[1:] == bit0[:-1])) + (0 if previous is None else int(previous == bit0[0]))
        previous = bit0[-1]
        usable = bit0.size - bit0.size % 8
        hist += np.bincount(np.packbits(bit0[:usable]), minlength=256)
        if width == 4:
            zero_low16 += int(np.count_nonzero((words & 0xFFFF) == 0))
            zero_low13 += int(np.count_nonzero((words & 0x1FFF) == 0))  # F16 has 10 mantissa bits: 13 spare in F32
        count += words.size
    out = {"name": name, "dtype": t.dtype, "elements": t.numel, "nonzero": count,
           "positive_zeros": zeros, "negative_zeros": negative_zeros}
    if count < 1000:
        return out | {"channel": "too-small", "score": 0.0}
    z = [(2 * int(o) - count) / math.sqrt(count) for o in ones]
    z_lag = (2 * lag - (count - 1)) / math.sqrt(count - 1)
    packed = int(hist.sum())
    chi = float(np.sum((hist - packed / 256) ** 2) / (packed / 256)) if packed >= 256 * 20 else None
    z_chi = (chi - 255) / math.sqrt(510) if chi is not None else 0.0
    out.update(lsb_one_fraction=round(int(ones[0]) / count, 5), bit_bias_z=[round(v, 2) for v in z], lsb_lag1_z=round(z_lag, 2),
               lsb_byte_chi_square_z=round(z_chi, 2),
               few_distinct_values=len(distinct) if distinct is not None else None)
    if width == 4:
        out["fraction_low16_zero"] = zero_low16 / count
        out["fraction_low13_zero"] = zero_low13 / count
    score = max(abs(z[0]), abs(z_lag), abs(z_chi))
    if width == 4 and zero_low13 == count:
        channel = "deterministic"  # an upcast: 16 unused low bits from BF16, 13 from F16
        out["upcast_from"] = "BF16" if zero_low16 == count else "F16"
    elif width == 4 and zero_low16 > 0.5 * count:
        channel = "structured"  # mostly upcast, but some elements use the low bits
        score = max(score, math.sqrt(count - zero_low16))
        out["elements_using_low16"] = count - zero_low16
    elif width == 4 and zero_low13 > 0.5 * count:
        channel = "structured"
        score = max(score, math.sqrt(count - zero_low13))
        out["elements_using_low13"] = count - zero_low13
    elif distinct is not None and t.numel > 16 * len(distinct):
        channel = "deterministic"  # values on a small codebook
    elif score >= Z_LIMIT:
        channel = "structured"
    else:
        channel = "uniform"
    return out | {"channel": channel, "score": float(score),
                  "undetectable_capacity_bits": count if channel == "uniform" else 0}


def survey(ckpt, job=None, min_elements: int = 100_000) -> dict:
    names = [n for n, t in ckpt.tensors.items() if t.dtype in _WORD and t.dtype in FLOAT_DTYPES]
    rows = []
    for i, name in enumerate(names):
        if job is not None:
            job.report(i / max(1, len(names)), name)
        rows.append(tensor_channels(ckpt, name))
    large = [r for r in rows if r["elements"] >= min_elements and r["channel"] != "too-small"]
    counts = {c: sum(r["channel"] == c for r in large) for c in ("uniform", "deterministic", "structured")}
    structured = [r for r in large if r["channel"] == "structured"]
    off_grid = [r for r in rows if r.get("elements_using_low16") or r.get("elements_using_low13")]
    # One tensor in ~16 000 crosses |z| >= 4 by chance on each of three statistics.
    expected = len(large) * 3 * 2 * bounds.q(Z_LIMIT)
    capacity = sum(r.get("undetectable_capacity_bits", 0) for r in rows)
    # Proposition 22.5: the only reference a single checkpoint offers is its other tensors. Structure in
    # a minority of tensors, while most are uniform, is evidence; structure shared by most tensors is a
    # property of the pipeline that produced the file, and this method cannot tell which pipeline.
    minority = max(3.0, 10 * expected) < len(structured) < 0.5 * len(large) and counts["uniform"] > 0.5 * len(large)
    verdict = "watermark-evidence" if minority or off_grid else "insufficient-evidence"
    findings = [f"{counts['uniform']} of {len(large)} large tensors have a lowest mantissa bit that passes this "
                f"operation's bias, lag-1 and byte tests; up to {capacity} bits could be hidden there without "
                "failing them (Corollary 21.2c). Sharper tests of cast weights exist (file 27), so this is an "
                "upper bound on capacity for this detector, not for every detector."]
    if off_grid:
        findings.append(f"{len(off_grid)} tensors are upcasts from a 16-bit float except for "
                        f"{sum(r.get('elements_using_low16', 0) + r.get('elements_using_low13', 0) for r in off_grid)} "
                        "elements that use the spare low bits. A plain upcast cannot produce these (22.1); an edit "
                        "made in float32 after the upcast can, whether or not it is a mark: "
                        + ", ".join(r["name"] for r in off_grid[:5]) + ("..." if len(off_grid) > 5 else ""))
    if counts["deterministic"]:
        findings.append(f"{counts['deterministic']} large tensors sit on a deterministic grid; any mark below "
                        "half a step there would be visible and is removable by snapping (22.1, 23.4a).")
    if structured:
        findings.append(f"{len(structured)} large tensors have low bits that are neither uniform nor deterministic: "
                        + ", ".join(r["name"] for r in structured[:5]) + ("..." if len(structured) > 5 else ""))
    if structured and not minority and len(structured) >= 0.5 * len(large):
        findings.append("Most tensors share this structure, so it is a property of how the file was produced "
                        "(training precision, export), not of a subset: the uniform-low-bit null does not hold "
                        "for this checkpoint and no conclusion is drawn from it.")
    evidence = Evidence(
        method="theory.channels", version=VERSION, verdict=verdict,
        score=float(max((r["score"] for r in large), default=0.0)),
        localization={r["name"]: r["score"] for r in (structured if minority or not off_grid else off_grid)},
        findings=findings,
        alternatives=["mixed-precision or re-saved checkpoints", "merged or post-processed weights",
                      "tensors whose values are structurally constrained (norm gains, buffers)",
                      "rounding-mode artifacts of the exporting framework",
                      "a few values edited in float32 after an upcast (fine-tuning, patching)"],
        assumptions=["clean weights were cast from wider floats, so their lowest stored bit is uniform",
                     "a uniform channel is compatible with an encrypted payload: this method cannot return no-evidence",
                     "only bit plane 0 at lag 1 is scored; bit planes 1-3, longer lags, gauge statistics and the "
                     "sign of zero are reported or ignored, not tested"],
    )
    return {"evidence": evidence.to_dict(), "large_tensors": len(large), "channels": counts,
            "undetectable_capacity_bits": capacity, "expected_false_structured": expected,
            "fraction_large_with_lsb_z_below_4": float(np.mean([abs(r["bit_bias_z"][0]) < Z_LIMIT for r in large])) if large else None,
            "tensors": rows}
