"""Audit and sanitize model weights against embedded identifiers and weight-level watermarks.

Covers three layers without external dependencies beyond NumPy:
1. Container & metadata: strip non-essential Safetensors __metadata__ and GGUF KV entries,
   canonicalize JSON/key/tensor ordering, and zero-fill GGUF alignment padding gaps.
2. Floating-point representation: canonicalize -0.0 and NaN payloads, optionally flush
   subnormals, round-to-nearest-even mantissa LSBs, and optionally add bounded RMS-scaled
   Gaussian dithering.
3. Function-preserving structural transforms: permute gated-MLP hidden neurons and apply
   inverse positive scaling across (up_proj, down_proj) so f(x) stays mathematically
   unchanged while position- and value-tied weight fingerprints are scrambled.
"""

from __future__ import annotations

import json
import math
import mmap
import os
import re
import secrets
import shutil
import struct
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from llmscan import atomic
from llmscan.checkpoint import open_checkpoint
from llmscan.gguf_io import (
    DEFAULT_ALIGNMENT,
    GGML_TYPES,
    GGUFCheckpoint,
    GGUFInfo,
    GGUFValue,
    MAGIC as GGUF_MAGIC,
    encode_gguf_string,
    encode_gguf_value,
    read_gguf_info,
)
from llmscan.safetensors_io import (
    DTYPE_BYTES,
    FLOAT_DTYPES,
    Checkpoint,
    CheckpointError,
    TensorInfo,
    read_header_info,
)

PROFILES = ("lossless", "balanced", "aggressive")

SAFE_SAFETENSORS_FORMATS = frozenset({"pt", "tf", "flax", "mlx"})

# GGUF metadata keys strictly required for runtime model loading.
ESSENTIAL_GGUF_KEYS = frozenset({
    "general.architecture",
    "general.file_type",
    "general.quantization_version",
    "general.alignment",
    "general.type",
})

# Companion config/tokenizer files safe to carry over when sanitizing a model directory.
SAFE_COMPANION_FILES = frozenset({
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "added_tokens.json",
    "chat_template.jinja",
    "preprocessor_config.json",
})

# IEEE-754 layout specs: (uint_dtype, total_bits, exp_bits, mant_bits, exp_mask, mant_mask, sign_mask, canonical_qnan)
_FLOAT_SPECS = {
    "F64": ("<u8", 64, 11, 52, 0x7FF0000000000000, 0x000FFFFFFFFFFFFF, 0x8000000000000000, 0x7FF8000000000000),
    "F32": ("<u4", 32, 8, 23, 0x7F800000, 0x007FFFFF, 0x80000000, 0x7FC00000),
    "F16": ("<u2", 16, 5, 10, 0x7C00, 0x03FF, 0x8000, 0x7E00),
    "BF16": ("<u2", 16, 8, 7, 0x7F80, 0x007F, 0x8000, 0x7FC0),
}

_SUSPICIOUS_KEY_RE = re.compile(
    r"(?:^|[._-])(uuid|guid|id|user|kyc|watermark|wm|fingerprint|fp|signature|sig|provenance|"
    r"download|licensee|owner|trace|token|hash|serial|session|customer|account|email|author|"
    r"source|url|repo|timestamp|created|downloaded|client|ip|device|receipt|tracking)(?:$|[._-])",
    re.IGNORECASE,
)
_UUID_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE)
_HEX_TOKEN_RE = re.compile(r"\b[0-9a-f]{24,}\b", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_ISO_TS_RE = re.compile(r"\b20\d{2}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}")

_MLP_CONVENTIONS = (
    ("gate_proj.weight", "up_proj.weight", "down_proj.weight", "gate_proj.bias", "up_proj.bias"),
    ("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "ffn_gate.bias", "ffn_up.bias"),
)


@dataclass
class SanitizeConfig:
    profile: str = "balanced"
    strip_metadata: bool = True
    strip_all_metadata: bool = False
    canonical_order: bool = True
    canonicalize_floats: bool = True
    flush_subnormals: bool = False
    lsb_bits_by_dtype: dict[str, int] = field(
        default_factory=lambda: {"F64": 12, "F32": 4, "F16": 1, "BF16": 1}
    )
    noise_scale: float = 0.0
    permute_mlp: bool = True
    mlp_scale: float = 0.05
    skip_1d: bool = True
    keep_meta: tuple[str, ...] = ()
    strip_meta: tuple[str, ...] = ()
    copy_companion: bool = True
    seed: int | None = None

    @classmethod
    def from_profile(cls, profile: str) -> "SanitizeConfig":
        if profile == "lossless":
            return cls(
                profile="lossless",
                strip_metadata=True,
                strip_all_metadata=False,
                canonical_order=True,
                canonicalize_floats=True,
                flush_subnormals=False,
                lsb_bits_by_dtype={"F64": 0, "F32": 0, "F16": 0, "BF16": 0},
                noise_scale=0.0,
                permute_mlp=False,
                mlp_scale=0.0,
                skip_1d=True,
            )
        if profile == "balanced":
            return cls(profile="balanced")
        if profile == "aggressive":
            return cls(
                profile="aggressive",
                strip_metadata=True,
                strip_all_metadata=True,
                canonical_order=True,
                canonicalize_floats=True,
                flush_subnormals=True,
                lsb_bits_by_dtype={"F64": 16, "F32": 8, "F16": 2, "BF16": 1},
                noise_scale=1e-3,
                permute_mlp=True,
                mlp_scale=0.15,
                skip_1d=True,
            )
        raise ValueError(f"unknown sanitize profile {profile!r} (expected one of {', '.join(PROFILES)})")


def _escape_terminal(text: str) -> str:
    """Escape ASCII/Unicode control characters (including ANSI CSI escapes) before terminal output."""
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if code < 0x20 or 0x7F <= code <= 0x9F:
            out.append(f"\\x{code:02x}")
        else:
            out.append(ch)
    return "".join(out)


@dataclass
class AuditReport:
    path: str
    format: str
    files: list[str]
    tensor_count: int
    float_tensor_count: int
    quantized_tensor_count: int
    metadata_findings: list[dict]
    container_findings: list[dict]
    negative_zero_count: int
    nan_count: int
    non_canonical_nan_count: int
    inf_count: int
    subnormal_count: int
    lsb_anomalies: list[dict]
    risk_level: str
    note: str = (
        "Statistical checks detect metadata, container, padding, signed-zero, and biased-LSB channels; "
        "absence of anomalies does not prove absence of cryptographic spread-spectrum watermarks."
    )

    def to_dict(self) -> dict:
        return asdict(self)

    def format_text(self) -> str:
        lines = [
            f"audit: {_escape_terminal(self.path)} ({self.format}, {self.tensor_count} tensors: "
            f"{self.float_tensor_count} float, {self.quantized_tensor_count} quantized)",
            f"risk:  {self.risk_level}",
        ]
        if self.metadata_findings:
            lines.append(f"metadata findings ({len(self.metadata_findings)}):")
            for item in self.metadata_findings:
                f_name = _escape_terminal(str(item["file"]))
                k_name = _escape_terminal(str(item["key"]))
                v_prev = _escape_terminal(str(item["value_preview"]))
                lines.append(f"  - [{f_name}] {k_name} = {v_prev} ({', '.join(item['reasons'])})")
        else:
            lines.append("metadata findings: none")
        if self.container_findings:
            lines.append(f"container findings ({len(self.container_findings)}):")
            for item in self.container_findings:
                f_name = _escape_terminal(str(item["file"]))
                detail = _escape_terminal(str(item["detail"]))
                lines.append(f"  - [{f_name}] {item['issue']}: {detail}")
        else:
            lines.append("container findings: none")
        lines.append(
            f"float anomalies: -0.0={self.negative_zero_count}, NaN={self.nan_count} "
            f"(non-canonical={self.non_canonical_nan_count}), Inf={self.inf_count}, subnormals={self.subnormal_count}"
        )
        if self.lsb_anomalies:
            lines.append(f"LSB anomalies ({len(self.lsb_anomalies)}):")
            for item in self.lsb_anomalies[:10]:
                t_name = _escape_terminal(str(item["tensor"]))
                lines.append(
                    f"  - {t_name} ({item['dtype']}): z={item['bit0_z']:.2f}, "
                    f"lag1_r={item['lag1_corr']:.3f}, n={item['sample_size']}"
                )
            if len(self.lsb_anomalies) > 10:
                lines.append(f"  ... and {len(self.lsb_anomalies) - 10} more")
        else:
            lines.append("LSB anomalies: none")
        lines.append(f"note:  {self.note}")
        return "\n".join(lines)


@dataclass
class SanitizeReport:
    source: str
    destination: str
    format: str
    profile: str
    tensors_total: int
    tensors_float: int
    tensors_quantized: int
    tensors_lsb_scrubbed: int
    tensors_dithered: int
    mlp_blocks_transformed: int
    metadata_keys_stripped: list[str]
    metadata_keys_kept: list[str]
    gguf_padding_nonzero_cleared: int
    negative_zeros_cleared: int
    nans_canonicalized: int
    subnormals_flushed: int
    max_abs_delta: float
    rms_relative_delta: float
    companion_files_copied: list[str]
    companion_files_skipped: list[str]

    def to_dict(self) -> dict:
        return asdict(self)

    def format_text(self) -> str:
        lines = [
            f"sanitized: {self.source} -> {self.destination} ({self.format}, profile={self.profile})",
            f"tensors:   {self.tensors_total} total ({self.tensors_float} float, {self.tensors_quantized} quantized)",
            f"scrubbed:  lsb={self.tensors_lsb_scrubbed}, dithered={self.tensors_dithered}, "
            f"mlp_blocks={self.mlp_blocks_transformed}",
            f"metadata:  stripped {len(self.metadata_keys_stripped)} key(s), kept {len(self.metadata_keys_kept)} key(s)",
        ]
        if self.gguf_padding_nonzero_cleared:
            lines.append(f"padding:   cleared {self.gguf_padding_nonzero_cleared} non-zero GGUF alignment byte(s)")
        lines.append(
            f"floats:    cleared -0.0={self.negative_zeros_cleared}, canonicalized NaN={self.nans_canonicalized}, "
            f"flushed subnormals={self.subnormals_flushed}"
        )
        lines.append(
            f"delta:     max_abs={self.max_abs_delta:.3e}, rms_rel={self.rms_relative_delta:.3e}"
        )
        if self.companion_files_copied or self.companion_files_skipped:
            lines.append(
                f"companion: copied {len(self.companion_files_copied)}, skipped {len(self.companion_files_skipped)}"
            )
        return "\n".join(lines)


def _preview_value(v: object, limit: int = 80) -> str:
    s = repr(v)
    return s if len(s) <= limit else s[:limit - 3] + "..."


def _classify_metadata_entry(key: str, value: object, *, is_gguf: bool, arch: str | None) -> list[str]:
    reasons: list[str] = []
    if is_gguf:
        essential = key in ESSENTIAL_GGUF_KEYS or key.startswith("tokenizer.") or (arch is not None and key.startswith(f"{arch}."))
        if not essential:
            reasons.append("non-essential-gguf-key")
    else:
        if key != "format" or value not in SAFE_SAFETENSORS_FORMATS:
            reasons.append("non-standard-safetensors-meta")
    if _SUSPICIOUS_KEY_RE.search(key):
        reasons.append("suspicious-key-name")
    text = value if isinstance(value, str) else ""
    if text:
        if _UUID_RE.search(text):
            reasons.append("contains-uuid")
        if _EMAIL_RE.search(text):
            reasons.append("contains-email")
        if _ISO_TS_RE.search(text):
            reasons.append("contains-timestamp")
        if _HEX_TOKEN_RE.search(text) and not _UUID_RE.search(text):
            reasons.append("contains-hex-token")
    return reasons


def _is_essential_gguf_key(key: str, arch: str | None) -> bool:
    if key in ESSENTIAL_GGUF_KEYS:
        return True
    if key.startswith("tokenizer."):
        return True
    if arch and key.startswith(f"{arch}."):
        return True
    return False


def _filter_safetensors_metadata(
    meta: dict[str, object],
    config: SanitizeConfig,
) -> tuple[dict[str, object], list[str], list[str]]:
    if not config.strip_metadata:
        kept = {k: v for k, v in meta.items() if k not in config.strip_meta}
        stripped = [k for k in meta if k in config.strip_meta]
        return kept, stripped, list(kept.keys())
    kept: dict[str, object] = {}
    stripped: list[str] = []
    for k, v in meta.items():
        if k in config.strip_meta:
            stripped.append(k)
        elif k in config.keep_meta:
            kept[k] = v
        elif not config.strip_all_metadata and k == "format" and v in SAFE_SAFETENSORS_FORMATS:
            kept[k] = v
        else:
            stripped.append(k)
    return kept, stripped, list(kept.keys())


def _filter_gguf_metadata(
    meta: dict[str, GGUFValue],
    config: SanitizeConfig,
) -> tuple[dict[str, GGUFValue], list[str], list[str]]:
    arch_val = meta.get("general.architecture")
    arch = arch_val.value if (arch_val is not None and isinstance(arch_val.value, str)) else None
    if not config.strip_metadata:
        kept = {k: v for k, v in meta.items() if k not in config.strip_meta}
        stripped = [k for k in meta if k in config.strip_meta]
        return kept, stripped, list(kept.keys())
    kept: dict[str, GGUFValue] = {}
    stripped: list[str] = []
    for k, v in meta.items():
        if k in config.strip_meta:
            stripped.append(k)
        elif k in config.keep_meta or _is_essential_gguf_key(k, arch):
            kept[k] = v
        else:
            stripped.append(k)
    return kept, stripped, list(kept.keys())


def encode_bf16_rne(arr: np.ndarray) -> bytes:
    """Encode float32/float64 array to BF16 bytes using IEEE-754 round-to-nearest-even."""
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    bits = f32.view("<u4")
    is_nan = (bits & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    is_inf = (bits & np.uint32(0x7FFFFFFF)) == np.uint32(0x7F800000)
    safe_bits = np.where(is_nan | is_inf, np.uint32(0), bits)
    rounding_bias = np.uint32(0x7FFF) + ((safe_bits >> np.uint32(16)) & np.uint32(1))
    rounded = ((safe_bits + rounding_bias) >> np.uint32(16)).astype("<u2")
    if np.any(is_inf):
        rounded = np.where(is_inf, (bits >> np.uint32(16)).astype("<u2"), rounded)
    if np.any(is_nan):
        rounded = np.where(is_nan, np.uint16(0x7FC0), rounded)
    return rounded.tobytes()


def encode_float_bytes(arr: np.ndarray, dtype: str) -> bytes:
    if dtype == "BF16":
        return encode_bf16_rne(arr)
    if dtype == "F32":
        return np.ascontiguousarray(arr, dtype="<f4").tobytes()
    if dtype == "F16":
        return np.ascontiguousarray(arr, dtype="<f2").tobytes()
    if dtype == "F64":
        return np.ascontiguousarray(arr, dtype="<f8").tobytes()
    raise CheckpointError(f"unsupported float dtype {dtype!r}")


def _decode_raw_float(raw: bytes, dtype: str, shape: tuple[int, ...]) -> np.ndarray:
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
        u32 = u16.astype(np.uint32) << np.uint32(16)
        return u32.view(np.float32).copy()
    if dtype == "F64":
        return np.frombuffer(raw, dtype="<f8").reshape(shape).copy()
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
    raise CheckpointError(f"unsupported float dtype {dtype!r}")


def _scrub_float_bits(
    raw: bytes,
    dtype: str,
    *,
    canonicalize_floats: bool,
    flush_subnormals: bool,
    lsb_bits: int,
) -> tuple[bytes, int, int, int]:
    """Operate directly on IEEE-754 bit patterns.

    Returns (new_bytes, neg_zeros_cleared, nans_canonicalized, subnormals_flushed).
    """
    if not raw:
        return raw, 0, 0, 0
    uint_dt, _, _, mant_bits, exp_mask, mant_mask, sign_mask, canon_qnan = _FLOAT_SPECS[dtype]
    abs_mask = exp_mask | mant_mask
    bits = np.frombuffer(raw, dtype=uint_dt).copy()
    u = bits.dtype.type

    exp_m = u(exp_mask)
    mant_m = u(mant_mask)
    abs_m = u(abs_mask)
    sign_m = u(sign_mask)
    qnan_v = u(canon_qnan)
    zero_v = u(0)

    neg_zeros = 0
    nans_canon = 0
    subnormals = 0

    if canonicalize_floats:
        is_nan = (bits & abs_m) > exp_m
        if np.any(is_nan):
            non_canon = is_nan & (bits != qnan_v)
            nans_canon = int(np.count_nonzero(non_canon))
            bits[is_nan] = qnan_v
        is_neg_zero = bits == sign_m
        if np.any(is_neg_zero):
            neg_zeros = int(np.count_nonzero(is_neg_zero))
            bits[is_neg_zero] = zero_v

    if flush_subnormals:
        is_sub = ((bits & exp_m) == zero_v) & ((bits & mant_m) != zero_v)
        if np.any(is_sub):
            subnormals = int(np.count_nonzero(is_sub))
            bits[is_sub] = zero_v

    if lsb_bits > 0:
        b = min(lsb_bits, mant_bits)
        is_finite = (bits & exp_m) != exp_m
        safe_bits = np.where(is_finite, bits, zero_v)
        half_m1 = u((1 << (b - 1)) - 1)
        keep_mask = u(~((1 << b) - 1) & ((1 << (bits.dtype.itemsize * 8)) - 1))
        lsb = (safe_bits >> u(b)) & u(1)
        rounded = (safe_bits + half_m1 + lsb) & keep_mask
        bits = np.where(is_finite, rounded, bits)
        if canonicalize_floats:
            # Rounding a tiny negative value to zero can produce -0.0; clear it too.
            is_nz2 = bits == sign_m
            if np.any(is_nz2):
                neg_zeros += int(np.count_nonzero(is_nz2))
                bits[is_nz2] = zero_v

    return bits.tobytes(), neg_zeros, nans_canon, subnormals


def _inspect_float_tensor(ckpt: Checkpoint, name: str) -> tuple[int, int, int, int, int, dict | None]:
    """Scan a float tensor in bounded chunks for -0.0, NaN, Inf, subnormals, and LSB anomalies."""
    t = ckpt.tensors[name]
    uint_dt, _, _, _, exp_mask, mant_mask, sign_mask, canon_qnan = _FLOAT_SPECS[t.dtype]
    abs_mask = exp_mask | mant_mask
    itemsize = DTYPE_BYTES[t.dtype]
    chunk_bytes = (1 << 20) - ((1 << 20) % itemsize)

    neg_zeros = 0
    nans = 0
    non_canon_nans = 0
    infs = 0
    subnormals = 0

    # LSB statistics over finite non-zero elements of 2-D+ tensors
    check_lsb = len(t.shape) >= 2
    lsb_ones = 0
    lsb_total = 0
    lag1_same = 0
    lag1_pairs = 0
    prev_bit: int | None = None

    for raw in ckpt.iter_bytes(name, chunk=chunk_bytes):
        bits = np.frombuffer(raw, dtype=uint_dt)
        if bits.size == 0:
            continue
        u = bits.dtype.type
        exp_m = u(exp_mask)
        mant_m = u(mant_mask)
        abs_m = u(abs_mask)
        sign_m = u(sign_mask)
        qnan_v = u(canon_qnan)
        zero_v = u(0)

        neg_zeros += int(np.count_nonzero(bits == sign_m))
        abs_bits = bits & abs_m
        is_nan = abs_bits > exp_m
        if np.any(is_nan):
            nans += int(np.count_nonzero(is_nan))
            non_canon_nans += int(np.count_nonzero(is_nan & (bits != qnan_v)))
        is_inf = abs_bits == exp_m
        if np.any(is_inf):
            infs += int(np.count_nonzero(is_inf))
        is_sub = ((bits & exp_m) == zero_v) & ((bits & mant_m) != zero_v)
        if np.any(is_sub):
            subnormals += int(np.count_nonzero(is_sub))

        if check_lsb:
            finite_nz = (abs_bits != zero_v) & (abs_bits < exp_m)
            if np.any(finite_nz):
                lsbs = (bits[finite_nz] & u(1)).astype(np.uint8)
                n = int(lsbs.size)
                lsb_ones += int(np.count_nonzero(lsbs))
                lsb_total += n
                if n >= 2:
                    lag1_same += int(np.count_nonzero(lsbs[:-1] == lsbs[1:]))
                    lag1_pairs += n - 1
                if prev_bit is not None:
                    lag1_same += int(int(lsbs[0]) == prev_bit)
                    lag1_pairs += 1
                prev_bit = int(lsbs[-1])

    lsb_anomaly = None
    if check_lsb and lsb_total >= 256 and lsb_ones > 0:
        z = (lsb_ones - 0.5 * lsb_total) / math.sqrt(0.25 * lsb_total)
        # Lag-1 autocorrelation for binary sequence mapped to {-1, +1}: 2*P(same) - 1
        lag1_corr = (2.0 * (lag1_same / lag1_pairs) - 1.0) if lag1_pairs >= 1024 else 0.0
        if abs(z) > 5.0 or (lag1_pairs >= 1024 and abs(lag1_corr) > 0.15):
            lsb_anomaly = {
                "tensor": name,
                "dtype": t.dtype,
                "sample_size": lsb_total,
                "bit0_z": round(z, 4),
                "lag1_corr": round(lag1_corr, 4),
            }
    return neg_zeros, nans, non_canon_nans, infs, subnormals, lsb_anomaly


def _restore_ignored_tensors(ckpt: Checkpoint) -> None:
    """Restore physical tensors (such as tied lm_head.weight) that Checkpoint.__init__ set aside."""
    if not ckpt.ignored or isinstance(ckpt, GGUFCheckpoint):
        return
    for sf in ckpt.files:
        for name, info in read_header_info(sf).tensors.items():
            if name not in ckpt.tensors:
                ckpt.tensors[name] = info


def audit_checkpoint(path: str | Path) -> AuditReport:
    """Inspect a Safetensors or GGUF checkpoint for embedded IDs, metadata, padding, and float anomalies."""
    p = Path(path)
    metadata_findings: list[dict] = []
    container_findings: list[dict] = []

    with open_checkpoint(p) as ckpt:
        _restore_ignored_tensors(ckpt)
        is_gguf = isinstance(ckpt, GGUFCheckpoint)
        fmt = "gguf" if is_gguf else "safetensors"
        files = [f.name for f in ckpt.files]

        if is_gguf:
            with ckpt.path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                ginfo = read_gguf_info(mm, ckpt.path)
            arch_val = ginfo.metadata.get("general.architecture")
            arch = arch_val.value if (arch_val is not None and isinstance(arch_val.value, str)) else None
            for k, gv in ginfo.metadata.items():
                reasons = _classify_metadata_entry(k, gv.to_plain(), is_gguf=True, arch=arch)
                if reasons:
                    metadata_findings.append({
                        "file": ckpt.path.name,
                        "key": k,
                        "value_preview": _preview_value(gv.to_plain()),
                        "reasons": reasons,
                    })
            if ginfo.padding_nonzero_bytes > 0:
                container_findings.append({
                    "file": ckpt.path.name,
                    "issue": "nonzero-alignment-padding",
                    "detail": f"{ginfo.padding_nonzero_bytes} non-zero byte(s) in GGUF alignment/trailing gaps",
                })
            kv_keys = list(ginfo.metadata.keys())
            if kv_keys != sorted(kv_keys):
                container_findings.append({
                    "file": ckpt.path.name,
                    "issue": "unsorted-metadata-keys",
                    "detail": "metadata keys are not in canonical sorted order",
                })
            t_names = list(ginfo.tensors.keys())
            if t_names != sorted(t_names):
                container_findings.append({
                    "file": ckpt.path.name,
                    "issue": "unsorted-tensor-records",
                    "detail": "tensor info records are not in canonical sorted order",
                })
        else:
            for sf in ckpt.files:
                hinfo = read_header_info(sf)
                for k, v in hinfo.metadata.items():
                    reasons = _classify_metadata_entry(k, v, is_gguf=False, arch=None)
                    if reasons:
                        metadata_findings.append({
                            "file": sf.name,
                            "key": k,
                            "value_preview": _preview_value(v),
                            "reasons": reasons,
                        })
                if not hinfo.is_canonical_json:
                    container_findings.append({
                        "file": sf.name,
                        "issue": "non-canonical-json-header",
                        "detail": "header JSON has extra whitespace, padding, or unsorted keys",
                    })
                if hinfo.header_order != sorted(hinfo.header_order):
                    container_findings.append({
                        "file": sf.name,
                        "issue": "unsorted-header-tensors",
                        "detail": "tensor keys in header are not in canonical sorted order",
                    })
                if hinfo.payload_order != sorted(hinfo.payload_order):
                    container_findings.append({
                        "file": sf.name,
                        "issue": "unsorted-payload-tensors",
                        "detail": "tensor payload byte order is not canonical sorted order",
                    })
            if p.is_dir():
                shard_names = {f.name for f in ckpt.files}
                for child in sorted(p.iterdir()):
                    if child.name in shard_names or child.name.endswith(".safetensors.index.json"):
                        continue
                    if child.name in SAFE_COMPANION_FILES:
                        continue
                    container_findings.append({
                        "file": child.name,
                        "issue": "extra-directory-entry",
                        "detail": "non-standard file or directory alongside model weights",
                    })

        float_count = 0
        quant_count = 0
        neg_zeros = 0
        nans = 0
        non_canon_nans = 0
        infs = 0
        subnormals = 0
        lsb_anomalies: list[dict] = []

        for name, info in ckpt.tensors.items():
            if info.dtype in FLOAT_DTYPES:
                float_count += 1
                nz, nn, ncn, inf_c, sub_c, lsb_a = _inspect_float_tensor(ckpt, name)
                neg_zeros += nz
                nans += nn
                non_canon_nans += ncn
                infs += inf_c
                subnormals += sub_c
                if lsb_a is not None:
                    lsb_anomalies.append(lsb_a)
            else:
                quant_count += 1

    # Derive overall risk level
    high_meta = any(
        any(r in {"suspicious-key-name", "contains-uuid", "contains-email", "contains-hex-token"} for r in m["reasons"])
        for m in metadata_findings
    )
    has_padding = any(c["issue"] == "nonzero-alignment-padding" for c in container_findings)
    if high_meta or has_padding or non_canon_nans > 0:
        risk = "high"
    elif metadata_findings or neg_zeros > 0 or lsb_anomalies:
        risk = "medium"
    elif container_findings:
        risk = "low"
    else:
        risk = "clean"

    return AuditReport(
        path=str(p),
        format=fmt,
        files=files,
        tensor_count=float_count + quant_count,
        float_tensor_count=float_count,
        quantized_tensor_count=quant_count,
        metadata_findings=metadata_findings,
        container_findings=container_findings,
        negative_zero_count=neg_zeros,
        nan_count=nans,
        non_canonical_nan_count=non_canon_nans,
        inf_count=infs,
        subnormal_count=subnormals,
        lsb_anomalies=lsb_anomalies,
        risk_level=risk,
    )


@dataclass
class _MLPPlan:
    role: str  # "gate_w", "up_w", "down_w", "gate_b", "up_b"
    perm: np.ndarray | None
    scale: np.ndarray | None


def _plan_mlp_transforms(
    tensors: dict[str, TensorInfo],
    config: SanitizeConfig,
    rng: np.random.Generator,
) -> tuple[dict[str, _MLPPlan], int]:
    """Identify eligible gated-MLP blocks and pre-generate small 1-D (perm, scale) vectors per block."""
    if not config.permute_mlp and config.mlp_scale <= 0:
        return {}, 0

    plans: dict[str, _MLPPlan] = {}
    blocks = 0
    all_names = sorted(tensors.keys())

    for gate_s, up_s, down_s, gate_bs, up_bs in _MLP_CONVENTIONS:
        for name in all_names:
            if not name.endswith(gate_s):
                continue
            prefix = name[:-len(gate_s)]
            up_name = prefix + up_s
            down_name = prefix + down_s
            if up_name not in tensors or down_name not in tensors:
                continue
            if name in plans or up_name in plans or down_name in plans:
                continue

            tg, tu, td = tensors[name], tensors[up_name], tensors[down_name]
            if tg.dtype not in FLOAT_DTYPES or tu.dtype not in FLOAT_DTYPES or td.dtype not in FLOAT_DTYPES:
                continue
            if len(tg.shape) != 2 or len(tu.shape) != 2 or len(td.shape) != 2:
                continue
            ff, d = tg.shape
            if tu.shape != (ff, d) or td.shape != (d, ff) or ff < 2:
                continue

            gate_b_name = prefix + gate_bs
            up_b_name = prefix + up_bs
            down_b_name = prefix + down_s.replace(".weight", ".bias")
            allowed = {name, up_name, down_name}
            if gate_b_name in tensors:
                tb = tensors[gate_b_name]
                if tb.dtype not in FLOAT_DTYPES or tb.shape != (ff,):
                    continue
                allowed.add(gate_b_name)
            if up_b_name in tensors:
                tb = tensors[up_b_name]
                if tb.dtype not in FLOAT_DTYPES or tb.shape != (ff,):
                    continue
                allowed.add(up_b_name)
            if down_b_name in tensors:
                allowed.add(down_b_name)

            # Safety guard: if an unexpected tensor in the same MLP namespace shares hidden dim `ff`,
            # skip this block rather than risking broken functional equivalence.
            block_ns = prefix if prefix.endswith(".") else (prefix + "ffn_" if gate_s.startswith("ffn_") else prefix)
            if any(
                other not in allowed and other.startswith(block_ns) and ff in tensors[other].shape
                for other in all_names
            ):
                continue

            perm = None
            if config.permute_mlp:
                perm = rng.permutation(ff)
                if np.array_equal(perm, np.arange(ff)):
                    perm[0], perm[1] = perm[1], perm[0]

            scale = None
            if config.mlp_scale > 0:
                delta = min(float(config.mlp_scale), 0.9)
                scale = rng.uniform(1.0 - delta, 1.0 + delta, size=ff).astype(np.float64)

            plans[name] = _MLPPlan("gate_w", perm, scale)
            plans[up_name] = _MLPPlan("up_w", perm, scale)
            plans[down_name] = _MLPPlan("down_w", perm, scale)
            if gate_b_name in allowed:
                plans[gate_b_name] = _MLPPlan("gate_b", perm, scale)
            if up_b_name in allowed:
                plans[up_b_name] = _MLPPlan("up_b", perm, scale)
            blocks += 1

    return plans, blocks


_STATS_CHUNK_ELEMS = 1 << 16  # 65,536 elements -> 512 KiB float64 per chunk


def _chunked_delta_stats(raw_orig: bytes, raw_cur: bytes, dtype: str) -> tuple[float, float, float]:
    """Compute (max_abs_delta, sum_sq_delta, sum_sq_orig) between two raw float buffers in bounded memory."""
    width = DTYPE_BYTES[dtype]
    total_bytes = len(raw_orig)
    step = _STATS_CHUNK_ELEMS * width
    max_abs = 0.0
    sum_sq_diff = 0.0
    sum_sq_orig = 0.0
    mv_orig = memoryview(raw_orig)
    mv_cur = memoryview(raw_cur)
    for pos in range(0, total_bytes, step):
        end = min(pos + step, total_bytes)
        n = (end - pos) // width
        a = _decode_raw_float(mv_orig[pos:end], dtype, (n,)).astype(np.float64)
        b = _decode_raw_float(mv_cur[pos:end], dtype, (n,)).astype(np.float64)
        finite = np.isfinite(a) & np.isfinite(b)
        if np.any(finite):
            af = a[finite]
            diff = b[finite] - af
            local_max = float(np.max(np.abs(diff)))
            if local_max > max_abs:
                max_abs = local_max
            sum_sq_diff += float(np.sum(np.square(diff)))
            sum_sq_orig += float(np.sum(np.square(af)))
    return max_abs, sum_sq_diff, sum_sq_orig


def _transform_tensor(
    ckpt: Checkpoint,
    info: TensorInfo,
    config: SanitizeConfig,
    rng: np.random.Generator,
    mlp_plan: _MLPPlan | None,
) -> tuple[bytes, dict]:
    """Read one tensor, apply structural/noise/bit-level sanitization, and return (raw_bytes, stats)."""
    stats = {
        "lsb_scrubbed": False,
        "dithered": False,
        "neg_zeros": 0,
        "nans_canon": 0,
        "subnormals": 0,
        "max_abs_delta": 0.0,
        "sum_sq_delta": 0.0,
        "sum_sq_orig": 0.0,
    }

    raw_orig = b"".join(ckpt.iter_bytes(info.name))
    if info.dtype not in FLOAT_DTYPES:
        return raw_orig, stats

    eligible_perturb = (len(info.shape) >= 2) or (not config.skip_1d)
    lsb_bits = config.lsb_bits_by_dtype.get(info.dtype, 0) if eligible_perturb else 0
    apply_noise = config.noise_scale > 0 and eligible_perturb
    needs_float_math = (mlp_plan is not None) or apply_noise

    raw_cur = raw_orig
    if needs_float_math:
        work = _decode_raw_float(raw_orig, info.dtype, info.shape).astype(np.float64, copy=True)
        if mlp_plan is not None:
            if mlp_plan.perm is not None:
                if mlp_plan.role in ("gate_w", "up_w"):
                    work = work[mlp_plan.perm, :]
                elif mlp_plan.role == "down_w":
                    work = work[:, mlp_plan.perm]
                elif mlp_plan.role in ("gate_b", "up_b"):
                    work = work[mlp_plan.perm]
            if mlp_plan.scale is not None:
                if mlp_plan.role == "up_w":
                    work = work * mlp_plan.scale[:, None]
                elif mlp_plan.role == "up_b":
                    work = work * mlp_plan.scale
                elif mlp_plan.role == "down_w":
                    work = work / mlp_plan.scale[None, :]
        if apply_noise and work.size > 0:
            finite = np.isfinite(work)
            if np.any(finite):
                rms = float(np.sqrt(np.mean(np.square(work[finite]))))
                if rms > 0.0:
                    noise = rng.normal(0.0, config.noise_scale * rms, size=work.shape)
                    work = np.where(finite, work + noise, work)
                    stats["dithered"] = True
        raw_cur = encode_float_bytes(work, info.dtype)

    if config.canonicalize_floats or config.flush_subnormals or lsb_bits > 0:
        raw_cur, nz, nc, sub = _scrub_float_bits(
            raw_cur,
            info.dtype,
            canonicalize_floats=config.canonicalize_floats,
            flush_subnormals=config.flush_subnormals,
            lsb_bits=lsb_bits,
        )
        stats["neg_zeros"] = nz
        stats["nans_canon"] = nc
        stats["subnormals"] = sub
        if lsb_bits > 0:
            stats["lsb_scrubbed"] = True

    if mlp_plan is None and raw_cur != raw_orig:
        max_abs, sum_sq_d, sum_sq_o = _chunked_delta_stats(raw_orig, raw_cur, info.dtype)
        stats["max_abs_delta"] = max_abs
        stats["sum_sq_delta"] = sum_sq_d
        stats["sum_sq_orig"] = sum_sq_o

    return raw_cur, stats


def _write_safetensors_shard(
    out_file: Path,
    tensor_names: list[str],
    tensors: dict[str, TensorInfo],
    metadata: dict[str, object],
    get_bytes: Callable[[str], bytes],
) -> None:
    """Stream one canonical Safetensors shard atomically to `out_file`."""
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = {k: metadata[k] for k in sorted(metadata)}
    offset = 0
    for name in tensor_names:
        t = tensors[name]
        nbytes = t.numel * DTYPE_BYTES[t.dtype]
        header[name] = {
            "dtype": t.dtype,
            "shape": list(t.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    header_bytes = json.dumps(header, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")

    def _writer(tmp: Path) -> None:
        with tmp.open("wb") as f:
            f.write(struct.pack("<Q", len(header_bytes)))
            f.write(header_bytes)
            for name in tensor_names:
                blob = get_bytes(name)
                expected = tensors[name].numel * DTYPE_BYTES[tensors[name].dtype]
                if len(blob) != expected:
                    raise CheckpointError(f"sanitized tensor {name} size {len(blob)} != expected {expected}")
                f.write(blob)

    atomic.write(out_file, _writer)


def _write_gguf_file(
    out_file: Path,
    ginfo: GGUFInfo,
    kept_meta: dict[str, GGUFValue],
    tensor_names: list[str],
    get_bytes: Callable[[str], bytes],
) -> None:
    """Stream one canonical GGUF file atomically with sorted keys/tensors and zero-filled alignment."""
    align_val = kept_meta.get("general.alignment")
    align = int(align_val.to_plain()) if align_val is not None else DEFAULT_ALIGNMENT
    kv_items = sorted(kept_meta.items(), key=lambda kv: kv[0])

    head = bytearray()
    head += GGUF_MAGIC
    head += struct.pack("<IQQ", ginfo.version, len(tensor_names), len(kv_items))
    for k, gv in kv_items:
        head += encode_gguf_string(k)
        head += struct.pack("<I", gv.vtype)
        head += encode_gguf_value(gv)

    offset = 0
    tensor_pads: list[int] = []
    for name in tensor_names:
        t = ginfo.tensors[name]
        ggml_type = ginfo.tensor_types[name]
        _, block, block_bytes = GGML_TYPES[ggml_type]
        nbytes = t.numel // block * block_bytes
        dims_gguf = list(reversed(t.shape))
        head += encode_gguf_string(name)
        head += struct.pack("<I", len(dims_gguf))
        for d in dims_gguf:
            head += struct.pack("<Q", d)
        head += struct.pack("<IQ", ggml_type, offset)
        pad = (-nbytes) % align
        tensor_pads.append(pad)
        offset += nbytes + pad

    header_pad = (-len(head)) % align

    def _writer(tmp: Path) -> None:
        with tmp.open("wb") as f:
            f.write(head)
            if header_pad:
                f.write(b"\x00" * header_pad)
            for name, pad in zip(tensor_names, tensor_pads):
                blob = get_bytes(name)
                f.write(blob)
                if pad:
                    f.write(b"\x00" * pad)

    atomic.write(out_file, _writer)


def sanitize_checkpoint(
    source: str | Path,
    destination: str | Path,
    config: SanitizeConfig | None = None,
) -> SanitizeReport:
    """Sanitize a Safetensors (single file or sharded directory) or GGUF checkpoint and write it persistently."""
    cfg = config or SanitizeConfig()
    src = Path(source)
    dst = Path(destination)
    if src.resolve() == dst.resolve():
        raise CheckpointError("source and destination paths must differ (refusing in-place overwrite)")

    seed = cfg.seed if cfg.seed is not None else secrets.randbits(128)
    rng = np.random.default_rng(seed)

    tensors_lsb_scrubbed = 0
    tensors_dithered = 0
    neg_zeros_cleared = 0
    nans_canonicalized = 0
    subnormals_flushed = 0
    max_abs_delta = 0.0
    sum_sq_delta = 0.0
    sum_sq_orig = 0.0
    companion_copied: list[str] = []
    companion_skipped: list[str] = []
    meta_stripped: list[str] = []
    meta_kept: list[str] = []
    gguf_padding_cleared = 0

    with open_checkpoint(src) as ckpt:
        _restore_ignored_tensors(ckpt)
        is_gguf = isinstance(ckpt, GGUFCheckpoint)
        fmt = "gguf" if is_gguf else "safetensors"
        mlp_plans, mlp_blocks = _plan_mlp_transforms(ckpt.tensors, cfg, rng)

        def transform_one(name: str) -> bytes:
            nonlocal tensors_lsb_scrubbed, tensors_dithered, neg_zeros_cleared
            nonlocal nans_canonicalized, subnormals_flushed, max_abs_delta
            nonlocal sum_sq_delta, sum_sq_orig
            blob, st = _transform_tensor(ckpt, ckpt.tensors[name], cfg, rng, mlp_plans.get(name))
            if st["lsb_scrubbed"]:
                tensors_lsb_scrubbed += 1
            if st["dithered"]:
                tensors_dithered += 1
            neg_zeros_cleared += st["neg_zeros"]
            nans_canonicalized += st["nans_canon"]
            subnormals_flushed += st["subnormals"]
            if st["max_abs_delta"] > max_abs_delta:
                max_abs_delta = st["max_abs_delta"]
            sum_sq_delta += st["sum_sq_delta"]
            sum_sq_orig += st["sum_sq_orig"]
            return blob

        if is_gguf:
            with ckpt.path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                ginfo = read_gguf_info(mm, ckpt.path)
            gguf_padding_cleared = ginfo.padding_nonzero_bytes
            kept_meta, meta_stripped, meta_kept = _filter_gguf_metadata(ginfo.metadata, cfg)
            names = sorted(ginfo.tensors.keys()) if cfg.canonical_order else list(ginfo.tensors.keys())
            dst.parent.mkdir(parents=True, exist_ok=True)
            _write_gguf_file(dst, ginfo, kept_meta, names, transform_one)
        else:
            # Safetensors: single file vs directory
            if src.is_file():
                hinfo = read_header_info(src)
                kept_m, meta_stripped, meta_kept = _filter_safetensors_metadata(hinfo.metadata, cfg)
                names = sorted(hinfo.tensors.keys()) if cfg.canonical_order else list(hinfo.header_order)
                dst.parent.mkdir(parents=True, exist_ok=True)
                _write_safetensors_shard(dst, names, hinfo.tensors, kept_m, transform_one)
            else:
                dst_existed = dst.is_dir()
                if not dst_existed:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                stage_parent = dst if dst_existed else dst.parent
                stage = Path(tempfile.mkdtemp(dir=stage_parent, prefix=".llmscan-stage-"))
                try:
                    stripped_set: set[str] = set()
                    kept_set: set[str] = set()
                    weight_map: dict[str, str] = {}
                    # Write each shard with a canonical collision-free filename so shards from
                    # different subdirectories with identical basenames never overwrite each other.
                    total_shards = len(ckpt.files)
                    for idx, shard_file in enumerate(ckpt.files, 1):
                        out_name = (
                            "model.safetensors"
                            if total_shards == 1
                            else f"model-{idx:05d}-of-{total_shards:05d}.safetensors"
                        )
                        hinfo = read_header_info(shard_file)
                        kept_m, st_keys, kp_keys = _filter_safetensors_metadata(hinfo.metadata, cfg)
                        stripped_set.update(st_keys)
                        kept_set.update(kp_keys)
                        names = sorted(hinfo.tensors.keys()) if cfg.canonical_order else list(hinfo.header_order)

                        for tname in hinfo.tensors:
                            weight_map[tname] = out_name

                        _write_safetensors_shard(stage / out_name, names, hinfo.tensors, kept_m, transform_one)

                    meta_stripped = sorted(stripped_set)
                    meta_kept = sorted(kept_set)

                    if len(ckpt.files) > 1 or (src / "model.safetensors.index.json").is_file():
                        index_obj = {
                            "metadata": {},
                            "weight_map": {k: weight_map[k] for k in sorted(weight_map)},
                        }
                        index_text = json.dumps(index_obj, indent=2, sort_keys=True) + "\n"
                        atomic.write_text(stage / "model.safetensors.index.json", index_text)

                    if cfg.copy_companion:
                        shard_names = {f.name for f in ckpt.files}
                        for child in sorted(src.iterdir()):
                            if child.name in shard_names or child.name.endswith(".safetensors.index.json"):
                                continue
                            if child.is_file() and child.name in SAFE_COMPANION_FILES:
                                raw_bytes = child.read_bytes()
                                atomic.write(stage / child.name, lambda tmp, b=raw_bytes: tmp.write_bytes(b))
                                companion_copied.append(child.name)
                            else:
                                companion_skipped.append(child.name)

                    # Publish staged directory only after every shard and companion file succeeded.
                    if not dst_existed:
                        os.rename(stage, dst)
                    else:
                        for item in sorted(stage.iterdir()):
                            os.replace(item, dst / item.name)
                finally:
                    if stage.exists():
                        shutil.rmtree(stage, ignore_errors=True)

        float_count = sum(1 for t in ckpt.tensors.values() if t.dtype in FLOAT_DTYPES)
        quant_count = len(ckpt.tensors) - float_count

    rms_rel = math.sqrt(sum_sq_delta / sum_sq_orig) if sum_sq_orig > 0.0 else 0.0
    return SanitizeReport(
        source=str(src),
        destination=str(dst),
        format=fmt,
        profile=cfg.profile,
        tensors_total=float_count + quant_count,
        tensors_float=float_count,
        tensors_quantized=quant_count,
        tensors_lsb_scrubbed=tensors_lsb_scrubbed,
        tensors_dithered=tensors_dithered,
        mlp_blocks_transformed=mlp_blocks,
        metadata_keys_stripped=meta_stripped,
        metadata_keys_kept=meta_kept,
        gguf_padding_nonzero_cleared=gguf_padding_cleared,
        negative_zeros_cleared=neg_zeros_cleared,
        nans_canonicalized=nans_canonicalized,
        subnormals_flushed=subnormals_flushed,
        max_abs_delta=max_abs_delta,
        rms_relative_delta=rms_rel,
        companion_files_copied=companion_copied,
        companion_files_skipped=companion_skipped,
    )
