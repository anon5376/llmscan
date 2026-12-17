"""The support matrix, as data. `docs/FORMATS.md` and `formats.support` are both built from it."""

from __future__ import annotations

from llmscan.io import ggml_quants
from llmscan.safetensors_io import DTYPE_BYTES, FLOAT_DTYPES, FP8_TABLES

# container -> operation -> "yes" | "no" | a short qualification
SUPPORT = {
    "safetensors file": {
        "read": "yes", "decode": "yes", "edit (write_like)": "yes", "convert from": "yes", "convert to": "yes",
        "hash": "yes", "larger than RAM": "yes",
    },
    "sharded safetensors / HF directory": {
        "read": "yes (index json, or every *.safetensors)", "decode": "yes", "edit (write_like)": "yes",
        "convert from": "yes", "convert to": "yes (with index json)", "hash": "yes", "larger than RAM": "yes",
    },
    "GGUF v2/v3 file": {
        "read": "yes", "decode": "yes, for the types below", "edit (write_like)": "yes, for types with an encoder",
        "convert from": "yes", "convert to": "yes", "hash": "yes", "larger than RAM": "yes",
    },
    "split GGUF (-00001-of-0000N)": {
        "read": "no (merge with llama-gguf-split --merge)", "decode": "no", "edit (write_like)": "no",
        "convert from": "no", "convert to": "no", "hash": "no", "larger than RAM": "no",
    },
    "big-endian GGUF, GGUF v1, GGML/GGJT": {
        "read": "no", "decode": "no", "edit (write_like)": "no", "convert from": "no", "convert to": "no",
        "hash": "no", "larger than RAM": "no",
    },
    "PyTorch pickle (.bin, .pt, .pth)": {
        "read": "no (executes code on load; convert to safetensors first)", "decode": "no",
        "edit (write_like)": "no", "convert from": "no", "convert to": "no", "hash": "no", "larger than RAM": "no",
    },
}


def support_matrix() -> list[dict]:
    """One row per (format, tensor type): can its values be decoded, and can values be written."""
    from llmscan.gguf_io import GGML_TYPES
    rows = []
    for d in DTYPE_BYTES:
        fp = d in FLOAT_DTYPES or d in FP8_TABLES
        rows.append({"format": "safetensors", "type": d, "read_bytes": True, "decode": fp, "write": fp,
                     "edit": fp,
                     "note": "power-of-two scale (no sign, no zero): nearest power of two on write" if d == "F8_E8M0" else
                             "8-bit float, table decode, nearest-value encode" if d in FP8_TABLES else
                             "" if fp else "integer or boolean: copied, hashed and compared as bytes"})
    for _, (d, block, size) in sorted(GGML_TYPES.items()):
        dec = d in FLOAT_DTYPES or d in ggml_quants.DECODERS
        enc = d in ("F32", "F16", "BF16") or d in ggml_quants.ENCODERS
        note = ""
        if block > 1:
            note = f"{block} values per {size}-byte block ({size * 8 / block:.4g} bits per weight)"
            if d in ggml_quants.EXACT_ENCODERS:
                note += "; encoder is byte-identical to the gguf package"
            elif enc:
                note += "; encoder is llmscan's own (no importance matrix), not byte-identical to llama-quantize"
            elif dec:
                note += "; decode only"
            else:
                note += "; bytes only"
        elif not dec:
            note = "integer: copied, hashed and compared as bytes"
        rows.append({"format": "gguf", "type": d, "read_bytes": True, "decode": dec, "write": enc, "edit": enc,
                     "note": note})
    return rows
