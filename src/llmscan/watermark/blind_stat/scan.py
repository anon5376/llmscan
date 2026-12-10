"""One pass over a checkpoint: per-tensor features from `bits` and `spectral`."""

from __future__ import annotations

import warnings

import numpy as np

from llmscan import ops
from llmscan.safetensors_io import Checkpoint
from llmscan.watermark.blind_stat.bits import TensorBits, tensor_bits
from llmscan.watermark.blind_stat.spectral import spectral_features

MIN_NUMEL = 65536  # smaller tensors have too few values for any test here


def features(bits: TensorBits, spec: dict | None) -> dict:
    """Flat numeric feature row for one tensor. Missing values are NaN."""
    lz = bits.lag_z()
    f = {
        "log_std": float(np.log(bits.std)) if bits.std > 0 else np.nan,
        "kurtosis": bits.kurtosis,
        "parity0": bits.pair0.parity_excess if bits.code else np.nan,
        "parity1": bits.pair1.parity_excess if bits.code else np.nan,
        "rate0": bits.pair0.rate if bits.code and bits.pair0.power >= 3 else np.nan,
        "lag": float(np.abs(lz).max()) if len(lz) else np.nan,
        "long_lag": bits.long_lag_z,
        "comb": bits.comb_ratio,
        "z_lsb": bits.z_lsb / np.sqrt(bits.numel) if not bits.code else np.nan,  # raw balance of the last bit
        "off_grid": (1 - max(bits.bf16_exact, bits.f16_exact or 0.0)) if bits.bf16_exact is not None else np.nan,
    }
    for k, v in (spec or {}).items():
        f[k] = float(v)
    return f


def scan(ckpt: Checkpoint, job: ops.Job | None = None, spectral: bool = True, min_numel: int = MIN_NUMEL) -> list[dict]:
    """Rows {"name", "dtype", "shape", "bits": TensorBits, "f": features} for every float tensor of
    at least `min_numel` elements. Peak memory: one tensor as float32 plus its Gram matrix."""
    job = job or ops.Job()
    names = [n for n, t in ckpt.tensors.items() if t.numel >= min_numel]
    rows = []
    for i, name in enumerate(names):
        job.report(i / max(1, len(names)), name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            b = tensor_bits(ckpt, name)
            if b is None:
                continue
            s = spectral_features(ckpt, name) if spectral else None
        rows.append({"name": name, "dtype": b.dtype, "shape": list(b.shape), "bits": b, "f": features(b, s)})
    return rows
