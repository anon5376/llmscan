"""GGML block quantization in numpy: decode every common type, encode the ones llama.cpp writes.

A quantized tensor is a sequence of fixed-size blocks, each holding 32 or 256 values. `decode`
turns an (n, block_bytes) uint8 array into (n, block_values) float32; `encode` is the inverse.
Both work on any whole number of blocks, so callers process a tensor in bounded pieces: peak
memory is a small multiple of the piece (about 12 bytes per value while decoding, about 40 bytes
per value while encoding a K type with the scale search), never of the tensor.

Decoding follows the reference dequantizers in ggml-quants.c and is bit-identical to the `gguf`
python package for every type listed in DECODERS. Encoding of Q8_0/Q4_0/Q4_1/Q5_0/Q5_1 follows
the reference quantizers exactly. The K encoders (Q2_K..Q6_K) produce valid blocks with the same
scale search as llama.cpp (`search=True`) or a single least-squares fit (`search=False`, about
8x faster, slightly higher error); they do not use an importance matrix.
"""

from __future__ import annotations

import numpy as np

# name -> (ggml type id, values per block, bytes per block)
BLOCK_TYPES = {
    "Q4_0": (2, 32, 18), "Q4_1": (3, 32, 20), "Q5_0": (6, 32, 22), "Q5_1": (7, 32, 24),
    "Q8_0": (8, 32, 34), "Q8_1": (9, 32, 36),
    "Q2_K": (10, 256, 84), "Q3_K": (11, 256, 110), "Q4_K": (12, 256, 144),
    "Q5_K": (13, 256, 176), "Q6_K": (14, 256, 210), "Q8_K": (15, 256, 292),
    "IQ2_XXS": (16, 256, 66), "IQ2_XS": (17, 256, 74), "IQ3_XXS": (18, 256, 98), "IQ1_S": (19, 256, 50),
    "IQ4_NL": (20, 32, 18), "IQ3_S": (21, 256, 110), "IQ2_S": (22, 256, 82), "IQ4_XS": (23, 256, 136),
    "IQ1_M": (29, 256, 56), "TQ1_0": (34, 256, 54), "TQ2_0": (35, 256, 66),
    "MXFP4": (39, 32, 17), "NVFP4": (40, 64, 36), "Q1_0": (41, 128, 18),
}

_F = np.float32
_IQ4 = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)


def _f16(b: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(b).view("<f2").astype(_F)


def _nibbles(qs: np.ndarray, width: int) -> np.ndarray:
    """Bytes in groups of `width`: all low nibbles of a group come before its high nibbles."""
    n = qs.shape[0]
    g = qs.reshape(n, -1, 1, width)
    return np.concatenate([g & 0x0F, g >> 4], axis=2).reshape(n, -1)


def _bitplanes(q: np.ndarray, width: int, bits: int, planes: int) -> np.ndarray:
    """Bytes in groups of `width`; plane p of a group is (byte >> p*bits) & mask."""
    n = q.shape[0]
    g = q.reshape(n, -1, 1, width)
    shifts = (np.arange(planes, dtype=np.uint8) * bits).reshape(1, 1, planes, 1)
    return ((g >> shifts) & ((1 << bits) - 1)).reshape(n, -1)


def _pack_planes(values: np.ndarray, width: int, bits: int, planes: int) -> np.ndarray:
    """Inverse of `_bitplanes`: (n, groups*planes*width) small ints -> (n, groups*width) bytes."""
    n = values.shape[0]
    g = values.reshape(n, -1, planes, width).astype(np.uint8)
    out = g[:, :, 0, :].copy()
    for p in range(1, planes):
        out |= g[:, :, p, :] << np.uint8(p * bits)
    return out.reshape(n, -1)


def _k_scales(scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack the 12-byte Q4_K/Q5_K field into eight 6-bit scales and eight 6-bit mins."""
    s = scales.reshape(-1, 3, 4)
    d, m, md = s[:, 0], s[:, 1], s[:, 2]
    sc = np.concatenate([d & 0x3F, (md & 0x0F) | ((d >> 2) & 0x30)], axis=1)
    mn = np.concatenate([m & 0x3F, (md >> 4) | ((m >> 2) & 0x30)], axis=1)
    return sc.astype(_F), mn.astype(_F)


def _q3k_scales(scales: np.ndarray) -> np.ndarray:
    n = scales.shape[0]
    lo = (scales[:, :8].reshape(n, 1, 8) >> np.array([0, 4], dtype=np.uint8).reshape(1, 2, 1)).reshape(n, 16) & 0x0F
    hi = (scales[:, 8:].reshape(n, 1, 4) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 4, 1)).reshape(n, 16) & 0x03
    return (lo | (hi << 4)).astype(np.int8) - np.int8(32)


# ---------------------------------------------------------------- decoders

def _d_q4_0(b):
    return _f16(b[:, :2]) * (_nibbles(b[:, 2:], 16).astype(np.int8) - np.int8(8)).astype(_F)


def _d_q4_1(b):
    return _f16(b[:, :2]) * _nibbles(b[:, 4:], 16).astype(_F) + _f16(b[:, 2:4])


def _high_bits32(qh: np.ndarray) -> np.ndarray:
    return np.unpackbits(qh, axis=1, bitorder="little")


def _d_q5_0(b):
    q = _nibbles(b[:, 6:], 16) | (_high_bits32(b[:, 2:6]) << 4)
    return _f16(b[:, :2]) * (q.astype(np.int8) - np.int8(16)).astype(_F)


def _d_q5_1(b):
    q = _nibbles(b[:, 8:], 16) | (_high_bits32(b[:, 4:8]) << 4)
    return _f16(b[:, :2]) * q.astype(_F) + _f16(b[:, 2:4])


def _d_q8_0(b):
    return b[:, 2:].view(np.int8).astype(_F) * _f16(b[:, :2])


def _d_q2_k(b):
    n = b.shape[0]
    sc = b[:, :16]
    d, dmin = _f16(b[:, 80:82]), _f16(b[:, 82:84])
    dl = (d * (sc & 0x0F).astype(_F)).reshape(n, 16, 1)
    ml = (dmin * (sc >> 4).astype(_F)).reshape(n, 16, 1)
    q = _bitplanes(b[:, 16:80], 32, 2, 4).reshape(n, 16, 16).astype(_F)
    return (dl * q - ml).reshape(n, 256)


def _d_q3_k(b):
    n = b.shape[0]
    d = _f16(b[:, 108:110])
    dl = (d * _q3k_scales(b[:, 96:108]).astype(_F)).reshape(n, 16, 1)
    ql = _bitplanes(b[:, 32:96], 32, 2, 4).reshape(n, 16, 16)
    qh = _bitplanes(b[:, :32], 32, 1, 8).reshape(n, 16, 16) ^ np.uint8(1)
    q = (ql.astype(np.int8) - (qh << 2).astype(np.int8)).astype(_F)
    return (dl * q).reshape(n, 256)


def _d_q4_k(b):
    n = b.shape[0]
    sc, mn = _k_scales(b[:, 4:16])
    d = (_f16(b[:, :2]) * sc).reshape(n, 8, 1)
    dm = (_f16(b[:, 2:4]) * mn).reshape(n, 8, 1)
    q = _nibbles(b[:, 16:], 32).reshape(n, 8, 32).astype(_F)
    return (d * q - dm).reshape(n, 256)


def _d_q5_k(b):
    n = b.shape[0]
    sc, mn = _k_scales(b[:, 4:16])
    d = (_f16(b[:, :2]) * sc).reshape(n, 8, 1)
    dm = (_f16(b[:, 2:4]) * mn).reshape(n, 8, 1)
    q = _nibbles(b[:, 48:], 32) | (_bitplanes(b[:, 16:48], 32, 1, 8) << 4)
    return (d * q.reshape(n, 8, 32).astype(_F) - dm).reshape(n, 256)


def _d_q6_k(b):
    n = b.shape[0]
    d = (_f16(b[:, 208:210]) * b[:, 192:208].view(np.int8).astype(_F)).reshape(n, 16, 1)
    q = _nibbles(b[:, :128], 64) | (_bitplanes(b[:, 128:192], 32, 2, 4) << 4)
    q = (q.astype(np.int8) - np.int8(32)).reshape(n, 16, 16).astype(_F)
    return (d * q).reshape(n, 256)


def _d_q8_k(b):
    d = np.ascontiguousarray(b[:, :4]).view("<f4")
    return d * b[:, 4:260].view(np.int8).astype(_F)


def _d_iq4_nl(b):
    return _f16(b[:, :2]) * _IQ4[_nibbles(b[:, 2:], 16)]


def _d_iq4_xs(b):
    n = b.shape[0]
    d = _f16(b[:, :2])
    sh = np.ascontiguousarray(b[:, 2:4]).view("<u2")
    sl = b[:, 4:8]
    lo = np.stack([sl & 0x0F, sl >> 4], axis=2).reshape(n, 8)
    hi = ((sh.reshape(n, 1) >> (2 * np.arange(8, dtype=np.uint16)).reshape(1, 8)) & 3).astype(np.uint8)
    scales = (lo | (hi << 4)).astype(np.int8) - np.int8(32)
    dl = (d * scales.astype(_F)).reshape(n, 8, 1)
    return (dl * _IQ4[_nibbles(b[:, 8:], 16)].reshape(n, 8, 32)).reshape(n, 256)


def _d_tq2_0(b):
    q = _bitplanes(b[:, :64], 32, 2, 4).astype(np.int8) - np.int8(1)
    return _f16(b[:, 64:66]) * q.astype(_F)


def _d_tq1_0(b):
    n = b.shape[0]
    qs, qh, d = b[:, :48], b[:, 48:52], _f16(b[:, 52:54])
    p5 = np.array([1, 3, 9, 27, 81], dtype=np.uint8).reshape(1, 1, 5, 1)
    q0 = (qs[:, :32].reshape(n, -1, 1, 32) * p5).reshape(n, -1)
    q1 = (qs[:, 32:].reshape(n, -1, 1, 16) * p5).reshape(n, -1)
    q2 = (qh.reshape(n, -1, 1, 4) * p5[:, :, :4]).reshape(n, -1)
    q = np.concatenate([q0, q1, q2], axis=1)
    q = ((q.astype(np.uint16) * 3) >> 8).astype(np.int8) - np.int8(1)
    return d * q.astype(_F)


DECODERS = {
    "Q4_0": _d_q4_0, "Q4_1": _d_q4_1, "Q5_0": _d_q5_0, "Q5_1": _d_q5_1, "Q8_0": _d_q8_0,
    "Q2_K": _d_q2_k, "Q3_K": _d_q3_k, "Q4_K": _d_q4_k, "Q5_K": _d_q5_k, "Q6_K": _d_q6_k, "Q8_K": _d_q8_k,
    "IQ4_NL": _d_iq4_nl, "IQ4_XS": _d_iq4_xs, "TQ1_0": _d_tq1_0, "TQ2_0": _d_tq2_0,
}


def decode(dtype: str, blocks: np.ndarray) -> np.ndarray:
    """(n, block_bytes) uint8 -> (n, block_values) float32."""
    _, values, size = BLOCK_TYPES[dtype]
    blocks = np.asarray(blocks, dtype=np.uint8).reshape(-1, size)
    with np.errstate(invalid="ignore", over="ignore"):
        out = DECODERS[dtype](blocks)
    return np.ascontiguousarray(out, dtype=_F).reshape(-1, values)


# ---------------------------------------------------------------- encoders

def _half(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return x.astype("<f2")


def _roundf(x: np.ndarray) -> np.ndarray:
    """C roundf: halves away from zero."""
    return np.trunc(x + np.copysign(_F(0.5), x))


def _inv(d: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(d == 0, _F(0), _F(1) / d).astype(_F)


def _signed_max(x: np.ndarray) -> np.ndarray:
    return np.take_along_axis(x, np.abs(x).argmax(axis=1, keepdims=True), axis=1)


def _pack_nibbles(q: np.ndarray, width: int) -> np.ndarray:
    n = q.shape[0]
    g = q.reshape(n, -1, 2, width)
    return ((g[:, :, 0, :] & 0x0F) | (g[:, :, 1, :] << 4)).reshape(n, -1)


def _bytes(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x).view(np.uint8).reshape(x.shape[0], -1)


def _e_q8_0(x, search):
    d = np.abs(x).max(axis=1, keepdims=True) / _F(127)
    q = _roundf(x * _inv(d)).astype(np.int8)
    return np.concatenate([_bytes(_half(d)), q.view(np.uint8)], axis=1)


def _e_q4_0(x, search):
    d = _signed_max(x) / _F(-8)
    q = np.trunc(x * _inv(d) + _F(8.5)).clip(0, 15).astype(np.uint8)
    return np.concatenate([_bytes(_half(d)), _pack_nibbles(q, 16)], axis=1)


def _e_q4_1(x, search):
    mn = x.min(axis=1, keepdims=True)
    d = (x.max(axis=1, keepdims=True) - mn) / _F(15)
    q = np.trunc((x - mn) * _inv(d) + _F(0.5)).clip(0, 15).astype(np.uint8)
    return np.concatenate([_bytes(_half(d)), _bytes(_half(mn)), _pack_nibbles(q, 16)], axis=1)


def _e_q5_0(x, search):
    d = _signed_max(x) / _F(-16)
    q = np.trunc(x * _inv(d) + _F(16.5)).clip(0, 31).astype(np.uint8)
    qh = np.packbits(q >> 4, axis=1, bitorder="little")
    return np.concatenate([_bytes(_half(d)), qh, _pack_nibbles(q, 16)], axis=1)


def _e_q5_1(x, search):
    mn = x.min(axis=1, keepdims=True)
    d = (x.max(axis=1, keepdims=True) - mn) / _F(31)
    q = np.trunc((x - mn) * _inv(d) + _F(0.5)).clip(0, 31).astype(np.uint8)
    qh = np.packbits(q >> 4, axis=1, bitorder="little")
    return np.concatenate([_bytes(_half(d)), _bytes(_half(mn)), qh, _pack_nibbles(q, 16)], axis=1)


def _fit_affine(x: np.ndarray, nmax: int, grid: tuple[float, float, int] | None) -> tuple[np.ndarray, np.ndarray]:
    """Per row of x, a scale >= 0 and an offset m >= 0 with x ~ scale*q - m, q in [0, nmax].

    Weighted least squares with llama.cpp's weights (rms + |x|). With a grid (rmin, rdelta,
    nstep) every candidate rounding of llama.cpp's make_qkx2_quants is tried and the one with
    the smallest weighted absolute error is kept."""
    mn = np.minimum(x.min(axis=1, keepdims=True), _F(0))
    mx = x.max(axis=1, keepdims=True)
    span = mx - mn
    flat = (span <= 0).ravel()
    w = np.sqrt(np.mean(x * x, axis=1, keepdims=True)) + np.abs(x)
    sum_w = w.sum(axis=1)
    sum_x = (w * x).sum(axis=1)
    xm = x - mn

    def fit(iscale):
        L = np.rint(iscale * xm).clip(0, nmax)
        wl = w * L
        sum_l, sum_l2, sum_xl = wl.sum(axis=1), (wl * L).sum(axis=1), (wl * x).sum(axis=1)
        det = sum_w * sum_l2 - sum_l * sum_l
        ok = det > 0
        safe = np.where(ok, det, _F(1))
        scale = np.where(ok, (sum_w * sum_xl - sum_x * sum_l) / safe, _F(0))
        low = np.where(ok, (sum_l2 * sum_x - sum_l * sum_xl) / safe, _F(0))
        pos = low > 0
        if pos.any():
            scale = np.where(pos, sum_xl / np.where(sum_l2 > 0, sum_l2, _F(1)), scale)
            low = np.where(pos, _F(0), low)
        err = (w * np.abs(scale[:, None] * L + low[:, None] - x)).sum(axis=1)
        return scale, low, np.where(ok, err, np.inf)

    with np.errstate(divide="ignore", invalid="ignore"):
        base = np.where(span > 0, _F(nmax) / span, _F(0))
    # the plain rounding, as a fallback that is always valid
    L0 = np.rint(base * xm).clip(0, nmax)
    scale, low = np.where(flat, _F(0), (span / _F(nmax)).ravel()), mn.ravel().copy()
    best = (w * np.abs(scale[:, None] * L0 + low[:, None] - x)).sum(axis=1)
    steps = [0.0] if grid is None else [grid[0] + grid[1] * i for i in range(grid[2] + 1)]
    for off in steps:
        with np.errstate(divide="ignore", invalid="ignore"):
            isc = np.where(span > 0, (_F(off) + _F(nmax)) / span, _F(0))
        s, lo, err = fit(isc)
        better = err < best
        scale, low, best = np.where(better, s, scale), np.where(better, lo, low), np.where(better, err, best)
    scale = np.where(flat, _F(0), scale)
    return scale.astype(_F), (-low).astype(_F)


def _fit_signed(x: np.ndarray, nmax: int, search: bool) -> np.ndarray:
    """Per row of x, a signed scale with x ~ scale*q, q in [-nmax, nmax-1] (make_qx_quants, rmse_type 1)."""
    mx = _signed_max(x)
    w = x * x
    best_scale = np.zeros(x.shape[0], dtype=_F)
    best = np.full(x.shape[0], -1.0, dtype=_F)
    for i in ([0] + [k for k in range(-9, 10) if k] if search else [0]):
        with np.errstate(divide="ignore", invalid="ignore"):
            isc = np.where(mx != 0, -(_F(nmax) + _F(0.1 * i)) / mx, _F(0))
        L = np.rint(isc * x).clip(-nmax, nmax - 1)
        wl = w * L
        sumlx, suml2 = (wl * x).sum(axis=1), (wl * L).sum(axis=1)
        ok = suml2 > 0
        scale = np.where(ok, sumlx / np.where(ok, suml2, _F(1)), _F(0))
        gain = scale * sumlx
        better = ok & (gain > best)
        best_scale, best = np.where(better, scale, best_scale), np.where(better, gain, best)
    return best_scale.astype(_F)


def _affine_super(x: np.ndarray, sub: int, nmax: int, bits: int, grid):
    """Shared part of Q2_K/Q4_K/Q5_K: sub-block scales and mins quantized to `bits` bits against
    the block's largest, then the values re-quantized with the scales as they will be decoded."""
    n = x.shape[0]
    xs = x.reshape(-1, sub)
    scale, mins = _fit_affine(xs, nmax, grid)
    scale, mins = scale.reshape(n, -1), mins.reshape(n, -1)
    top = _F((1 << bits) - 1)
    max_scale, max_min = scale.max(axis=1, keepdims=True), mins.max(axis=1, keepdims=True)
    ls = np.rint(_inv(max_scale) * top * scale).clip(0, top).astype(np.uint8)
    lm = np.rint(_inv(max_min) * top * mins).clip(0, top).astype(np.uint8)
    d, dmin = _half(max_scale / top), _half(max_min / top)
    dl = (d.astype(_F) * ls.astype(_F))[:, :, None]
    ml = (dmin.astype(_F) * lm.astype(_F))[:, :, None]
    q = np.rint((x.reshape(n, -1, sub) + ml) * _inv(dl)).clip(0, nmax).astype(np.uint8)
    return d, dmin, ls, lm, q.reshape(n, 256)


def _pack_k_scales(ls: np.ndarray, lm: np.ndarray) -> np.ndarray:
    out = np.empty((ls.shape[0], 12), dtype=np.uint8)
    out[:, 0:4] = ls[:, :4] | ((ls[:, 4:] >> 4) << 6)
    out[:, 4:8] = lm[:, :4] | ((lm[:, 4:] >> 4) << 6)
    out[:, 8:12] = (ls[:, 4:] & 0x0F) | ((lm[:, 4:] & 0x0F) << 4)
    return out


def _e_q4_k(x, search):
    d, dmin, ls, lm, q = _affine_super(x, 32, 15, 6, (-1.0, 0.1, 20) if search else None)
    return np.concatenate([_bytes(d), _bytes(dmin), _pack_k_scales(ls, lm), _pack_nibbles(q, 32)], axis=1)


def _e_q5_k(x, search):
    d, dmin, ls, lm, q = _affine_super(x, 32, 31, 6, (-0.5, 0.1, 15) if search else None)
    qh = _pack_planes(q >> 4, 32, 1, 8)
    return np.concatenate([_bytes(d), _bytes(dmin), _pack_k_scales(ls, lm), qh, _pack_nibbles(q, 32)], axis=1)


def _e_q2_k(x, search):
    d, dmin, ls, lm, q = _affine_super(x, 16, 3, 4, (-0.5, 0.1, 15) if search else None)
    return np.concatenate([ls | (lm << 4), _pack_planes(q, 32, 2, 4), _bytes(d), _bytes(dmin)], axis=1)


def _signed_super(x: np.ndarray, nmax: int, top: int, search: bool):
    """Shared part of Q3_K/Q6_K: signed sub-block scales against the block's largest."""
    n = x.shape[0]
    scale = _fit_signed(x.reshape(-1, 16), nmax, search).reshape(n, 16)
    mx = _signed_max(scale)
    isc = np.where(mx != 0, _F(-top) / np.where(mx != 0, mx, _F(1)), _F(0)).astype(_F)
    ls = np.rint(isc * scale).clip(-top, top - 1).astype(np.int8)
    d = _half(_inv(isc))
    dl = (d.astype(_F) * ls.astype(_F))[:, :, None]
    q = np.rint(x.reshape(n, 16, 16) * _inv(dl)).clip(-nmax, nmax - 1).astype(np.int8)
    return d, ls, (q + np.int8(nmax)).astype(np.uint8).reshape(n, 256)


def _e_q6_k(x, search):
    d, ls, q = _signed_super(x, 32, 128, search)
    return np.concatenate([_pack_nibbles(q, 64), _pack_planes(q >> 4, 32, 2, 4), ls.view(np.uint8), _bytes(d)], axis=1)


def _e_q3_k(x, search):
    d, ls, q = _signed_super(x, 4, 32, search)
    l6 = (ls + np.int8(32)).astype(np.uint8)
    sc = np.empty((x.shape[0], 12), dtype=np.uint8)
    sc[:, :8] = (l6[:, :8] & 0x0F) | ((l6[:, 8:] & 0x0F) << 4)
    h = l6 >> 4
    sc[:, 8:] = h[:, 0:4] | (h[:, 4:8] << 2) | (h[:, 8:12] << 4) | (h[:, 12:16] << 6)
    return np.concatenate([_pack_planes(q >> 2, 32, 1, 8), _pack_planes(q & 3, 32, 2, 4), sc, _bytes(d)], axis=1)


ENCODERS = {
    "Q8_0": _e_q8_0, "Q4_0": _e_q4_0, "Q4_1": _e_q4_1, "Q5_0": _e_q5_0, "Q5_1": _e_q5_1,
    "Q2_K": _e_q2_k, "Q3_K": _e_q3_k, "Q4_K": _e_q4_k, "Q5_K": _e_q5_k, "Q6_K": _e_q6_k,
}

EXACT_ENCODERS = ("Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1")  # byte-identical to gguf.quants


def encode(dtype: str, values: np.ndarray, search: bool = True) -> np.ndarray:
    """(n, block_values) float -> (n, block_bytes) uint8."""
    _, per, size = BLOCK_TYPES[dtype]
    x = np.ascontiguousarray(values, dtype=_F).reshape(-1, per)
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        out = ENCODERS[dtype](x, search)
    return np.ascontiguousarray(out, dtype=np.uint8).reshape(-1, size)
