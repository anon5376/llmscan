"""Bits inside stored numbers that arithmetic ignores: NaN payloads, the sign of zero, and
precision a tensor is stored with but does not use.

One pass over each tensor's raw bytes in 8 MiB chunks; peak memory is a few chunk-sized arrays
(under 100 MiB), independent of tensor and model size.
"""

from __future__ import annotations

import numpy as np

from llmscan.safetensors_io import DTYPE_BYTES, TensorInfo

CHUNK = 8 << 20
# dtype -> (unsigned view, exponent mask, mantissa mask, sign mask, canonical quiet NaN)
LAYOUT = {
    "F64": ("<u8", 0x7FF0000000000000, 0x000FFFFFFFFFFFFF, 0x8000000000000000, 0x7FF8000000000000),
    "F32": ("<u4", 0x7F800000, 0x007FFFFF, 0x80000000, 0x7FC00000),
    "F16": ("<u2", 0x7C00, 0x03FF, 0x8000, 0x7E00),
    "BF16": ("<u2", 0x7F80, 0x007F, 0x8000, 0x7FC0),
}


def bit_stats(chunks, dtype: str) -> dict:
    """Counts over one tensor given its raw byte chunks (each a multiple of the dtype width)."""
    view, emask, mmask, smask, qnan = LAYOUT[dtype]
    s = {"nan": 0, "nan_noncanonical": 0, "inf": 0, "neg_zero": 0, "pos_zero": 0, "subnormal": 0,
         "numel": 0, "narrow_exact": 0}
    payloads: set[int] = set()
    for raw in chunks:
        bits = np.frombuffer(raw, dtype=view)
        s["numel"] += bits.size
        e = bits & type(bits[0])(emask) if bits.size else bits
        m = bits & np.array(mmask, dtype=view)
        e = bits & np.array(emask, dtype=view)
        special = e == emask
        nan = special & (m != 0)
        n_nan = int(nan.sum())
        if n_nan:
            vals = bits[nan]
            s["nan"] += n_nan
            s["nan_noncanonical"] += int((vals != qnan).sum())
            if len(payloads) < 64:
                payloads.update(int(v) for v in np.unique(vals)[:64])
        s["inf"] += int(special.sum()) - n_nan
        zero_mag = (e == 0) & (m == 0)
        nz = int(zero_mag.sum())
        if nz:
            neg = int((bits[zero_mag] != 0).sum())
            s["neg_zero"] += neg
            s["pos_zero"] += nz - neg
        s["subnormal"] += int(((e == 0) & (m != 0)).sum())
        if dtype == "F32":  # exactly representable in bf16: low 16 bits clear
            s["narrow_exact"] += int(((bits & np.uint32(0xFFFF)) == 0).sum())
        elif dtype == "F64":  # exactly representable in float32
            v = bits.view("<f8")
            with np.errstate(over="ignore", invalid="ignore"):
                s["narrow_exact"] += int((v.astype("<f4").astype("<f8") == v).sum()) + n_nan
    s["nan_payloads"] = sorted(payloads)[:8]
    return s


def canonicalize_bits(raw: bytes, dtype: str, nan: bool, zero: bool) -> bytes | None:
    """`raw` with every NaN replaced by the canonical quiet NaN and/or -0 by +0; None if unchanged."""
    view, emask, mmask, smask, qnan = LAYOUT[dtype]
    bits = np.frombuffer(raw, dtype=view)
    e = bits & np.array(emask, dtype=view)
    m = bits & np.array(mmask, dtype=view)

    out = None
    if nan:
        sel = (e == emask) & (m != 0) & (bits != qnan)
        if sel.any():
            out = bits.copy()
            out[sel] = qnan
    if zero:
        sel = bits == np.array(smask, dtype=view)
        if sel.any():
            out = bits.copy() if out is None else out
            out[sel] = 0

    return None if out is None else out.tobytes()


def iter_raw(f, t: TensorInfo, chunk: int = CHUNK):
    """Raw bytes of tensor `t` from open binary file `f`, in chunks that hold whole elements."""
    width = DTYPE_BYTES.get(t.dtype, 1)
    step = max(width, chunk - chunk % width)
    f.seek(t.start)
    left = t.nbytes
    while left:
        data = f.read(min(step, left))
        if not data:
            raise OSError(f"{t.file}: unexpected end of file in {t.name}")
        left -= len(data)
        yield data
