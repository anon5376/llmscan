"""Statistics of one stored tensor's bit patterns and values, streamed (numpy only).

The checkpoint is treated as a steganographic cover. Each test predicts one part of the stored
numbers from another part of the same tensor, so no reference model is needed:

- grid: does an F32 tensor sit exactly on a coarser float grid (BF16, F16)? Values off that grid
  were changed after the last rounding.
- pairs: within one binade the counts n_j of the 16-bit codes are smooth in the mantissa j, so
  the in-pair step n_2k - n_2k+1 and the between-pair step n_2k+1 - n_2k+2 have the same
  expectation. LSB replacement at rate q scales them by (1 - q) and (1 + q). The same test one
  bit higher (codes merged in pairs) is a negative control that no LSB-only embedding touches.
- planes: balance of the lowest bit plane against its smooth prediction, and serial agreement of
  the lowest plane at lags 1..64 and, on a prefix, every lag up to 8192 (repeated identifiers).
- comb: periodicity of the value histogram (lattice / QIM / dequantised weights), searched only
  at steps coarser than the float grid itself.

Peak memory: one 1 MiB chunk of the tensor, three 65536-entry tables and a 2^20-bit prefix.
F32 tensors are read twice (grid and moments first, then the tests on the effective code).
`docs/research/31-blind-stat-limits.md` explains what each test can and cannot see.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from llmscan.safetensors_io import Checkpoint

FORMATS = {"BF16": (8, 7), "F16": (5, 10)}  # exponent bits, mantissa bits
FLOATS = ("BF16", "F16", "F32", "F64")
CHUNK_BYTES = 1 << 20
SHORT_LAGS = 64
PREFIX_BITS = 1 << 20
LONG_LAGS = 8192
HIST_BINS = 1 << 16
MIN_BINADE = 2048  # values in a (sign, exponent) cell before it enters the pair test
COMB_MIN_FREQ = 8
COMB_WINDOW = 16


def decode_table(fmt: str) -> np.ndarray:
    """float64 value of every 16-bit code of `fmt`."""
    codes = np.arange(1 << 16, dtype=np.uint32)
    if fmt == "BF16":
        with np.errstate(invalid="ignore"):  # signalling NaN codes
            return (codes << 16).view(np.float32).astype(np.float64)
    return codes.astype(np.uint16).view(np.float16).astype(np.float64)


@dataclass
class PairTest:
    """Pooled pairs-of-values statistic. All fields add across tensors."""

    t: float = 0.0  # sum of (between-pair step - in-pair step)
    ref: float = 0.0  # sum of (first - last code count): the total smooth drop per binade
    bias: float = 0.0  # sum of (even - odd) minus its smooth prediction
    n: float = 0.0  # values that entered

    def add(self, other: "PairTest") -> "PairTest":
        self.t += other.t; self.ref += other.ref; self.bias += other.bias; self.n += other.n
        return self

    @property
    def rate(self) -> float | None:
        """Estimated LSB replacement rate q (0 clean, 1 every LSB replaced)."""
        return self.t / self.ref if self.ref > 0 else None

    @property
    def z_rate(self) -> float:
        return self.t / np.sqrt(3.0 * self.n) if self.n else 0.0  # t = sum(2 n_odd - n_even - n_even')

    @property
    def power(self) -> float:
        """Expected z_rate under full replacement; below ~6 the test cannot see anything."""
        return self.ref / np.sqrt(3.0 * self.n) if self.n else 0.0

    @property
    def z_bias(self) -> float:
        return self.bias / np.sqrt(self.n) if self.n else 0.0

    @property
    def parity_excess(self) -> float:
        """(even - odd) / n beyond the smooth prediction; >0 is the round-half-to-even signature."""
        return self.bias / self.n if self.n else 0.0

    def to_dict(self) -> dict:
        return {"parity_excess": round(self.parity_excess, 6), "rate": None if self.rate is None else round(self.rate, 5), "z_rate": round(self.z_rate, 3),
                "power": round(self.power, 3), "n": int(self.n)}


def pair_test(counts: np.ndarray, fmt: str, level: int = 0) -> PairTest:
    """Pairs-of-values test on a 65536-entry code histogram; `level` 1 is the control bit."""
    ebits, mbits = FORMATS[fmt]
    blocks = np.asarray(counts, np.float64).reshape(2 << ebits, 1 << mbits)
    if level:
        blocks = blocks.reshape(blocks.shape[0], -1, 1 << level).sum(-1)
    out = PairTest()
    if blocks.shape[1] < 8:
        return out
    exponent = np.arange(blocks.shape[0]) % (1 << ebits)
    keep = (exponent > 0) & (exponent < (1 << ebits) - 1) & (blocks.sum(1) >= MIN_BINADE)
    # Code 0 of a binade rounds from a 3/4-width interval (the binade below is twice as fine),
    # so the smooth model starts at code 2.
    n = blocks[keep][:, 2:]
    if not len(n):
        return out
    inner = n[:, :-2]  # codes 0 .. last-2, so every in-pair step has a between-pair partner
    d_in = inner[:, 0::2] - n[:, 1:-1:2]
    d_out = n[:, 1:-1:2] - n[:, 2::2]
    out.t = float((d_out - d_in).sum())
    out.ref = float((n[:, 0] - n[:, -2]).sum())
    out.bias = float(d_in.sum() - (n[:, 0] - n[:, -2]).sum() / 2.0)
    out.n = float(n[:, :-1].sum())
    return out


def comb_test(hist: np.ndarray, max_freq: int) -> tuple[float, int]:
    """Largest periodogram peak relative to its neighbourhood, and its frequency index.

    `hist` counts values in equal bins over [-R, R); frequency f is a lattice of step 2R / f.
    Under a smooth density the ratio is ~Exp(1) per frequency; a fraction p of N values on a
    lattice gives about p^2 N.
    """
    n = hist.sum()
    max_freq = min(max_freq, len(hist) // 2)
    if n < 4096 or max_freq <= COMB_MIN_FREQ + 2 * COMB_WINDOW:
        return 0.0, 0
    power = np.abs(np.fft.rfft(hist.astype(np.float64))[:max_freq + COMB_WINDOW + 1]) ** 2 / n
    # Local level: median of the neighbours on both sides, floored at the Poisson level 1.
    idx = np.arange(COMB_MIN_FREQ, max_freq)
    offs = np.r_[-COMB_WINDOW:-1, 2:COMB_WINDOW + 1]
    neigh = power[np.clip(idx[:, None] + offs[None, :], 1, len(power) - 1)]
    level = np.maximum(np.median(neigh, axis=1), 1.0)
    ratio = power[idx] / level
    i = int(np.argmax(ratio))
    return float(ratio[i]), int(idx[i])


@dataclass
class TensorBits:
    name: str
    dtype: str
    shape: tuple
    numel: int
    code: str | None = None  # 16-bit format the code tests ran on (stored, or the exact grid of an F32 tensor)
    bf16_exact: float | None = None  # F32 only: fraction of values exactly representable
    f16_exact: float | None = None
    std: float = 0.0
    mean: float = 0.0
    kurtosis: float = 0.0  # excess
    max_abs: float = 0.0
    zeros: int = 0
    neg_zeros: int = 0
    nonfinite: int = 0
    subnormal: int = 0
    pair0: PairTest = field(default_factory=PairTest)
    pair1: PairTest = field(default_factory=PairTest)
    lsb_ones: int = 0
    lag_agree: list = field(default_factory=list)
    lag_n: list = field(default_factory=list)
    long_lag_z: float = 0.0
    long_lag_at: int = 0
    comb_ratio: float = 0.0
    comb_step: float = 0.0  # lattice step in weight units
    comb_fraction: float = 0.0  # rough fraction of values on the lattice
    low_profile: list = field(default_factory=list)  # share of codes by their low 7 bits (well-filled binades)

    @property
    def z_lsb(self) -> float:
        """Balance of the lowest stored bit. For 16-bit codes use pair0.z_bias instead (slope-corrected)."""
        return (2 * self.lsb_ones - self.numel) / np.sqrt(self.numel) if self.numel else 0.0

    def lag_z(self) -> np.ndarray:
        """Serial correlation of the lowest plane at lags 1..64, as z-scores (bias-corrected)."""
        a, m = np.asarray(self.lag_agree, float), np.asarray(self.lag_n, float)
        mu = 2 * self.lsb_ones / self.numel - 1 if self.numel else 0.0
        if not len(m) or 1 - mu * mu <= 0:
            return np.zeros(len(m))
        corr = (2 * a / np.maximum(m, 1) - 1 - mu * mu) / (1 - mu * mu)
        return np.where(m > 0, corr * np.sqrt(m), 0.0)

    def to_dict(self) -> dict:
        lz = self.lag_z()
        r = lambda v: None if v is None else round(float(v), 6)
        return {
            "name": self.name, "dtype": self.dtype, "numel": self.numel, "code": self.code,
            "bf16_exact": r(self.bf16_exact), "f16_exact": r(self.f16_exact),
            "std": float(self.std), "kurtosis": r(self.kurtosis), "max_abs": float(self.max_abs),
            "neg_zeros": self.neg_zeros, "nonfinite": self.nonfinite, "subnormal": self.subnormal,
            "pair0": self.pair0.to_dict(), "pair1": self.pair1.to_dict(), "z_lsb": r(self.z_lsb),
            "max_lag_z": r(np.max(np.abs(lz))) if len(lz) else 0.0,
            "long_lag_z": r(self.long_lag_z), "long_lag_at": self.long_lag_at,
            "comb_ratio": r(self.comb_ratio), "comb_step": float(self.comb_step), "comb_fraction": r(self.comb_fraction),
        }


class _Serial:
    """Lag agreement of a bit stream, accumulated across chunks, plus a prefix for the long-lag scan."""

    def __init__(self) -> None:
        self.agree = np.zeros(SHORT_LAGS, np.int64)
        self.total = np.zeros(SHORT_LAGS, np.int64)
        self.tail = np.zeros(0, np.uint8)
        self.prefix: list[np.ndarray] = []
        self.have = 0

    def feed(self, bits: np.ndarray) -> None:
        seq = np.concatenate([self.tail, bits])
        off = len(self.tail)
        for lag in range(1, SHORT_LAGS + 1):
            lo = max(off, lag)
            if lo < len(seq):
                self.agree[lag - 1] += int(np.count_nonzero(seq[lo:] == seq[lo - lag:len(seq) - lag]))
                self.total[lag - 1] += len(seq) - lo
        self.tail = seq[-SHORT_LAGS:]
        if self.have < PREFIX_BITS:
            self.prefix.append(bits[:PREFIX_BITS - self.have])
            self.have += len(self.prefix[-1])

    def long_lag(self, period: int = 0) -> tuple[float, int]:
        """Max |z| over lags 1..LONG_LAGS, skipping multiples of `period` (the row width: column
        structure of a matrix makes bits one row apart alike for ordinary reasons)."""
        if self.have < 4 * LONG_LAGS:
            return 0.0, 0
        x = np.concatenate(self.prefix).astype(np.float64) * 2 - 1
        x -= x.mean()
        var = float(np.dot(x, x))
        if var == 0:
            return 0.0, 0
        size = 1 << int(np.ceil(np.log2(2 * len(x))))
        f = np.fft.rfft(x, size)
        ac = np.fft.irfft(f * np.conj(f), size)[1:LONG_LAGS + 1]
        lags = np.arange(1, LONG_LAGS + 1)
        z = np.abs(ac / var * np.sqrt(len(x) - lags))
        if period > 1:
            z[lags % period == 0] = 0.0
        i = int(np.argmax(z))
        return float(abs(z[i])), i + 1


def _moments(out: TensorBits, s: np.ndarray, n: int) -> None:
    """Fill mean/std/kurtosis from power sums s = [sum x, sum x^2, sum x^3, sum x^4] over n finite values."""
    if n < 2:
        return
    m1 = s[0] / n
    m2 = s[1] / n - m1 ** 2
    out.mean = float(m1)
    if m2 <= 0:
        return
    m4 = s[3] / n - 4 * m1 * s[2] / n + 6 * m1 ** 2 * s[1] / n - 3 * m1 ** 4
    out.std, out.kurtosis = float(np.sqrt(m2)), float(m4 / m2 ** 2 - 3.0)


def _hist_range(std: float, max_abs: float) -> float:
    """Power-of-two half-range covering 4 std, so float-grid combs fall on known frequencies."""
    r = min(4.0 * std, max_abs) if std > 0 else max_abs
    return float(2.0 ** np.ceil(np.log2(r))) if r > 0 else 1.0


def _finish_codes(out: TensorBits, counts: np.ndarray, fmt: str) -> None:
    """Everything derivable from the 16-bit code histogram: moments, pair tests, comb."""
    out.code = fmt
    ebits, mbits = FORMATS[fmt]
    values = decode_table(fmt)
    exponent = (np.arange(1 << 16) >> mbits) & ((1 << ebits) - 1)
    mant = np.arange(1 << 16) & ((1 << mbits) - 1)
    finite = exponent < (1 << ebits) - 1
    c = counts.astype(np.float64)
    out.nonfinite = int(counts[~finite].sum())
    out.zeros = int(counts[0] + counts[1 << 15])
    out.neg_zeros = int(counts[1 << 15])
    out.subnormal = int(counts[(exponent == 0) & (mant != 0)].sum())
    cf, vf = c[finite], values[finite]
    n = int(cf.sum())
    _moments(out, np.array([np.dot(cf, vf ** k) for k in (1, 2, 3, 4)]), n)
    out.max_abs = float(np.abs(vf[cf > 0]).max()) if n else 0.0
    out.pair0, out.pair1 = pair_test(counts, fmt, 0), pair_test(counts, fmt, 1)
    blocks = counts.reshape(-1, 1 << mbits)
    e = np.arange(blocks.shape[0]) % (1 << ebits)
    full = blocks[(e > 0) & (e < (1 << ebits) - 1) & (blocks.sum(1) >= MIN_BINADE)]
    if len(full):
        prof = full.sum(0).reshape(-1, 128).sum(0).astype(np.float64)
        out.low_profile = (prof / prof.sum()).tolist()
    if out.std > 0:
        half = _hist_range(out.std, out.max_abs)
        idx = np.floor(np.clip(np.nan_to_num((vf + half) / (2 * half), nan=-1.0), -1.0, 2.0) * HIST_BINS).astype(np.int64)
        ok = (idx >= 0) & (idx < HIST_BINS)
        hist = np.bincount(idx[ok], weights=cf[ok], minlength=HIST_BINS)
        # The top binade inside [-R, R) has code step R / 2^(mbits+1), i.e. frequency 2^(mbits+2),
        # and parity artifacts of the code grid sit at half of that: search strictly below.
        _finish_comb(out, hist, half, (1 << (mbits + 1)) - COMB_WINDOW - 1)


def _finish_comb(out: TensorBits, hist: np.ndarray, half: float, max_freq: int) -> None:
    ratio, f = comb_test(hist, max_freq)
    out.comb_ratio = ratio
    if f:
        out.comb_step = 2 * half / f
        out.comb_fraction = float(min(1.0, np.sqrt(ratio / max(hist.sum(), 1.0))))


def _f16_as_bf16() -> np.ndarray:
    """For each F16 code, the BF16 code of the same value, or -1 if BF16 cannot hold it exactly."""
    v = np.arange(1 << 16, dtype="<u2").view("<f2").astype("<f4")
    bits = v.view("<u4")
    return np.where((bits & np.uint32(0xFFFF)) == 0, (bits >> np.uint32(16)).astype(np.int64), -1)


def _stream_codes(ckpt: Checkpoint, name: str, lut: np.ndarray | None) -> tuple[np.ndarray, "_Serial"]:
    counts = np.zeros(1 << 16, np.int64)
    serial = _Serial()
    for raw in ckpt.iter_bytes(name, CHUNK_BYTES):
        w = np.frombuffer(raw, "<u2")
        if lut is not None:
            w = lut[w]
        counts += np.bincount(w, minlength=1 << 16)
        serial.feed((w & 1).astype(np.uint8))
    return counts, serial


def tensor_bits(ckpt: Checkpoint, name: str) -> TensorBits | None:
    """Stream one float tensor's stored bytes through every test. None for non-float tensors."""
    t = ckpt.tensors[name]
    if t.dtype not in FLOATS or t.numel == 0:
        return None
    out = TensorBits(name, t.dtype, tuple(t.shape), t.numel)
    if t.dtype in FORMATS:
        counts, serial = _stream_codes(ckpt, name, None)
        fmt = t.dtype
        if fmt == "F16":
            # A BF16 value stored as F16 has its low three mantissa bits clear: test on that grid.
            lut = _f16_as_bf16()
            out.bf16_exact = float(counts[lut >= 0].sum() / t.numel)
            if out.bf16_exact == 1.0:
                counts, serial = _stream_codes(ckpt, name, lut.astype(np.uint16))
                fmt = "BF16"
        out.lsb_ones = int(counts[1::2].sum())
        out.lag_agree, out.lag_n = serial.agree.tolist(), serial.total.tolist()
        out.long_lag_z, out.long_lag_at = serial.long_lag(t.shape[-1] if len(t.shape) > 1 else 0)
        _finish_codes(out, counts, fmt)
        return out

    width = 4 if t.dtype == "F32" else 8
    ftype, utype = ("<f4", "<u4") if width == 4 else ("<f8", "<u8")
    chunk = CHUNK_BYTES - CHUNK_BYTES % width
    on_bf16 = on_f16 = n_fin = 0
    sums = np.zeros(4)
    for raw in ckpt.iter_bytes(name, chunk):
        v = np.frombuffer(raw, ftype)
        fin = np.isfinite(v)
        x = v[fin].astype(np.float64)
        n_fin += len(x)
        sums += [x.sum(), np.dot(x, x), np.dot(x * x, x), np.dot(x * x, x * x)]
        out.max_abs = max(out.max_abs, float(np.abs(x).max()) if len(x) else 0.0)
        out.nonfinite += int(len(v) - len(x))
        out.zeros += int(np.count_nonzero(v == 0))
        out.neg_zeros += int(np.count_nonzero((v == 0) & np.signbit(v)))
        out.subnormal += int(np.count_nonzero((np.abs(x) < np.finfo(ftype).tiny) & (x != 0)))
        v32 = v.astype("<f4") if width == 8 else v
        exact32 = np.ones(len(v), bool) if width == 4 else (v32.astype("<f8") == v) | ~fin
        on_bf16 += int(np.count_nonzero(exact32 & ((v32.view("<u4") & np.uint32(0xFFFF)) == 0)))
        with np.errstate(over="ignore"):
            on_f16 += int(np.count_nonzero((v.astype("<f2").astype(ftype) == v) | ~fin))
    _moments(out, sums, n_fin)
    out.bf16_exact, out.f16_exact = on_bf16 / t.numel, on_f16 / t.numel
    fmt = "BF16" if on_bf16 == t.numel else "F16" if on_f16 == t.numel else None

    counts = np.zeros(1 << 16, np.int64)
    serial = _Serial()
    half = _hist_range(out.std, out.max_abs)
    hist = np.zeros(HIST_BINS, np.int64)
    for raw in ckpt.iter_bytes(name, chunk):
        v = np.frombuffer(raw, ftype)
        if fmt == "BF16":
            w = (v.astype("<f4").view("<u4") >> np.uint32(16)).astype(np.uint16)
        elif fmt == "F16":
            w = v.astype("<f2").view("<u2")
        else:
            w = np.frombuffer(raw, utype)
            idx = np.floor((v[np.isfinite(v)].astype(np.float64) + half) / (2 * half) * HIST_BINS)
            idx = idx[(idx >= 0) & (idx < HIST_BINS)].astype(np.int64)
            hist += np.bincount(idx, minlength=HIST_BINS)
        if fmt:
            counts += np.bincount(w, minlength=1 << 16)
        lsb = (w & np.array(1, w.dtype)).astype(np.uint8)
        out.lsb_ones += int(lsb.sum())
        serial.feed(lsb)
    out.lag_agree, out.lag_n = serial.agree.tolist(), serial.total.tolist()
    out.long_lag_z, out.long_lag_at = serial.long_lag(t.shape[-1] if len(t.shape) > 1 else 0)
    if fmt:
        keep = (out.std, out.mean, out.kurtosis, out.max_abs, out.zeros, out.neg_zeros, out.nonfinite, out.subnormal)
        _finish_codes(out, counts, fmt)
        out.std, out.mean, out.kurtosis, out.max_abs, out.zeros, out.neg_zeros, out.nonfinite, out.subnormal = keep
    elif out.std > 0:
        _finish_comb(out, hist, half, HIST_BINS // 2 - COMB_WINDOW - 1)
    return out
