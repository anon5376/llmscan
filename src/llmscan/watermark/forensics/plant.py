"""Research fixtures: write a copy of a checkpoint with an identifier planted in one channel
outside the weight values. Every channel here leaves the loaded model's outputs unchanged, which
the tests and `docs/research/61-*.md` check with real models. These exist so the scanner and the
scrub have known positives; they are not a recommendation of any channel.

Peak memory: one file header plus one 8 MiB chunk (the `zero_sign` and `nan_payload` channels
hold one tensor's bytes).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import tempfile
from pathlib import Path

import numpy as np

from llmscan import ops
from llmscan.safetensors_io import CheckpointError, read_header
from llmscan.watermark.forensics import gguf_layout, st_layout, values
from llmscan.watermark.forensics.common import classify

ST_CHANNELS = ("metadata", "tensor_order", "header_key_order", "header_padding", "header_whitespace", "entry_key_order",
               "zero_sign", "tied_head")
DIR_CHANNELS = ("json_key_order", "json_whitespace", "provenance_field", "template_comment", "unknown_json_key", "timestamps", "extra_file")
GGUF_CHANNELS = ("gguf_kv", "gguf_kv_order", "gguf_padding", "gguf_trailing", "gguf_tensor_order")
CHANNELS = ST_CHANNELS + DIR_CHANNELS + GGUF_CHANNELS


def id_bits(identifier: str, n: int) -> np.ndarray:
    """`n` reproducible bits derived from the identifier (SHA-256 in counter mode)."""
    out = bytearray()
    i = 0
    while len(out) * 8 < n:
        out += hashlib.sha256(f"{identifier}:{i}".encode()).digest()
        i += 1
    return np.unpackbits(np.frombuffer(bytes(out), np.uint8))[:n]


def permutation(identifier: str, n: int) -> list[int]:
    seed = int.from_bytes(hashlib.sha256(identifier.encode()).digest()[:8], "little")
    return [int(i) for i in np.random.default_rng(seed).permutation(n)]


def _copy_tensor(f, g, t) -> None:
    for chunk in values.iter_raw(f, t):
        g.write(chunk)


def plant_safetensors(src: Path, dest: Path, channel: str, identifier: str) -> str:
    infos = sorted(read_header(src).values(), key=lambda t: t.start)
    raw, header = st_layout.raw_header(src)
    meta = header.get("__metadata__")
    order = list(infos)  # data order
    keys = None  # header key order (names), default = data order
    note = ""
    edit_tensor = None
    if channel == "metadata":
        meta = dict(meta or {})
        meta["build"] = hashlib.sha256(identifier.encode()).hexdigest()[:32]
        note = f"__metadata__.build = {meta['build']}"
    elif channel == "tensor_order":
        order = [infos[i] for i in permutation(identifier, len(infos))]
        note = f"tensor data laid out in an identifier-keyed order ({len(infos)} tensors)"
    elif channel == "header_key_order":
        keys = [infos[i].name for i in permutation(identifier, len(infos))]
        note = "header keys in an identifier-keyed order; data order unchanged"
    elif channel in ("zero_sign", "tied_head"):
        pass
    offsets, off = {}, 0
    for t in order:
        offsets[t.name] = (off, off + t.nbytes)
        off += t.nbytes
    by_name = {t.name: t for t in infos}
    entries = {}
    for name in (keys or [t.name for t in order]):
        t = by_name[name]
        e = {"dtype": t.dtype, "shape": list(t.shape), "data_offsets": list(offsets[name])}
        if channel == "entry_key_order":
            bits = id_bits(identifier, len(infos))
            if bits[len(entries)]:
                e = {"shape": e["shape"], "dtype": e["dtype"], "data_offsets": e["data_offsets"]}
            note = "one bit per tensor in the key order of its header entry"
        entries[name] = e
    head = {"__metadata__": meta, **entries} if meta is not None else entries
    if channel == "header_whitespace":
        bits = id_bits(identifier, len(entries))
        parts = [json.dumps(k) + ":" + json.dumps(v, separators=(",", ":")) for k, v in head.items()]
        body = "{" + parts[0]
        for i, p in enumerate(parts[1:]):
            body += ("," if not bits[i] else ", ") + p
        text = (body + "}").encode()
        note = "one bit per tensor as an optional space after the separating comma"
    else:
        text = json.dumps(head, separators=(",", ":")).encode()
    if channel == "header_padding":
        pad = 8 * (1 + int(id_bits(identifier, 5).dot(1 << np.arange(5))))
        text += b" " * (-len(text) % 8) + b" " * pad
        note = f"{pad} extra bytes of header padding (the amount is the identifier)"
    else:
        text += b" " * (-len(text) % 8)

    target = None
    if channel == "zero_sign":
        for t in infos:
            if t.dtype in values.LAYOUT and t.nbytes <= (1 << 30):
                with src.open("rb") as f:
                    s = values.bit_stats(values.iter_raw(f, t), t.dtype)
                if s["pos_zero"] + s["neg_zero"] >= 16:
                    target = t
                    break
        if target is None:
            raise ops.OperationError("no tensor holds 16 or more exact zeros; the zero_sign channel has no capacity here")
    if channel == "tied_head":
        target = by_name.get("lm_head.weight")
        if target is None:
            raise ops.OperationError("no stored lm_head.weight; the tied_head channel does not exist in this checkpoint")
    with src.open("rb") as f, dest.open("xb") as g:
        g.write(struct.pack("<Q", len(text)) + text)
        for t in order:
            if t is target:
                f.seek(t.start)
                view = values.LAYOUT[t.dtype][0]
                data = np.frombuffer(f.read(t.nbytes), view).copy()
                sign = np.array(values.LAYOUT[t.dtype][3], dtype=view)
                if channel == "zero_sign":
                    zeros = np.flatnonzero((data & ~sign) == 0)
                    bits = id_bits(identifier, len(zeros))
                    data[zeros] = np.where(bits == 1, sign, 0).astype(view)
                    note = f"{len(zeros)} bits in the signs of exact zeros of {t.name}"
                else:
                    bits = id_bits(identifier, min(4096, data.size))
                    data[:len(bits)] ^= bits.astype(view)  # lowest mantissa bit of the first values
                    note = f"{len(bits)} bits in the low mantissa bits of {t.name}, which tied-embedding loaders never read"
                g.write(data.tobytes())
            else:
                _copy_tensor(f, g, t)
    return note


def plant_gguf(src: Path, dest: Path, channel: str, identifier: str) -> str:
    lay = gguf_layout.parse(src)
    kvs, tensors = list(lay.kvs), list(lay.tensors)
    extra_kv = b""
    note = ""
    align = lay.alignment
    if channel == "gguf_kv":
        value = hashlib.sha256(identifier.encode()).hexdigest()[:32]
        extra_kv = gguf_layout._string("general.build_id") + struct.pack("<I", 8) + gguf_layout._string(value)
        note = f"general.build_id = {value}"
    elif channel == "gguf_kv_order":
        first = [kv for kv in kvs if kv.key in ("general.architecture", "general.alignment")]
        rest = [kv for kv in kvs if kv not in first]
        kvs = first + [rest[i] for i in permutation(identifier, len(rest))]
        note = f"{len(rest)} key/value pairs in an identifier-keyed order"
    elif channel == "gguf_tensor_order":
        tensors = [tensors[i] for i in permutation(identifier, len(tensors))]
        note = f"{len(tensors)} tensor records and their data in an identifier-keyed order"
    stream = hashlib.sha256(identifier.encode()).digest() * (align // 32 + 2)
    with src.open("rb") as f, dest.open("xb") as g:
        g.write(gguf_layout.MAGIC + struct.pack("<IQQ", lay.version, len(tensors), len(kvs) + bool(extra_kv)))
        for kv in kvs:
            f.seek(kv.start)
            g.write(f.read(kv.end - kv.start))
        g.write(extra_kv)
        offset = 0
        for t in tensors:
            g.write(gguf_layout._string(t.name) + struct.pack("<I", len(t.dims)) + b"".join(struct.pack("<Q", d) for d in t.dims))
            g.write(struct.pack("<IQ", t.ggml_type, offset))
            offset += t.nbytes + (-t.nbytes % align)
        used = -g.tell() % align if channel == "gguf_padding" else 0
        g.write(stream[:used] if used else b"\0" * (-g.tell() % align))
        for t in tensors:
            f.seek(lay.data_start + t.offset)
            left = t.nbytes
            while left:
                data = f.read(min(gguf_layout.COPY, left))
                if not data:
                    raise CheckpointError(f"{src}: unexpected end of file")
                g.write(data)
                left -= len(data)
            pad = -t.nbytes % align
            if channel == "gguf_padding" and pad:
                g.write(stream[:pad])
                used += pad
            else:
                g.write(b"\0" * pad)
        if channel == "gguf_padding":
            if not used:
                raise ops.OperationError("this file has no alignment padding; the gguf_padding channel has no capacity here")
            note = f"{used} bytes of alignment padding after the header and between tensors filled with identifier bytes"
        if channel == "gguf_trailing":
            g.write(stream[:32])
            note = "32 identifier bytes appended after the last tensor"
    return note


def _json_edit(path: Path, fn) -> None:
    obj = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(fn(obj), encoding="utf-8", newline="\n")


def plant_dir_channel(build: Path, channel: str, identifier: str) -> str:
    tag = hashlib.sha256(identifier.encode()).hexdigest()
    cfg, tok = build / "config.json", build / "tokenizer_config.json"
    if channel == "json_key_order":
        def fn(obj):
            keys = list(obj)
            return json.dumps({keys[i]: obj[keys[i]] for i in permutation(identifier, len(keys))}, indent=2) + "\n"
        _json_edit(cfg, fn)
        return "config.json top-level keys in an identifier-keyed order"
    if channel == "json_whitespace":
        lines = json.dumps(json.loads(cfg.read_text(encoding="utf-8")), indent=2).split("\n")
        bits = id_bits(identifier, len(lines))
        cfg.write_text("\n".join(l + (" " if b else "") for l, b in zip(lines, bits)) + "\n", encoding="utf-8", newline="\n")
        return f"{len(lines)} bits as optional trailing spaces on config.json lines"
    if channel == "provenance_field":
        _json_edit(cfg, lambda o: json.dumps({**o, "_name_or_path": f"/srv/dist/{tag[:24]}/model"}, indent=2) + "\n")
        return f"config.json _name_or_path = /srv/dist/{tag[:24]}/model"
    if channel == "template_comment":
        def fn(obj):
            if not isinstance(obj.get("chat_template"), str):
                raise ops.OperationError("tokenizer_config.json has no chat_template; the template_comment channel does not exist here")
            obj["chat_template"] = "{#- " + tag[:32] + " -#}" + obj["chat_template"]
            return json.dumps(obj, indent=2, ensure_ascii=False) + "\n"
        _json_edit(tok, fn)
        return f"Jinja comment {tag[:32]} at the start of the chat template"
    if channel == "unknown_json_key":
        def fn(obj):
            obj["license_key"] = tag[:32]
            return json.dumps(obj, indent=2, ensure_ascii=False) + "\n"
        _json_edit(tok, fn)
        return f"unknown key license_key = {tag[:32]} in tokenizer_config.json (unknown keys are kept as tokenizer attributes)"
    if channel == "timestamps":
        bits = id_bits(identifier, 30 * 64)
        for i, p in enumerate(sorted(q for q in build.rglob("*") if q.is_file())[:64]):
            ns = int(bits[30 * i:30 * i + 30].dot(1 << np.arange(30, dtype=np.int64))) % 1_000_000_000
            os.utime(p, ns=(1_700_000_000 * 10**9 + ns, 1_700_000_000 * 10**9 + ns))
        return "30 bits per file in the nanoseconds of the modification time"
    if channel == "extra_file":
        (build / ".model_license").write_text(tag + "\n", encoding="utf-8", newline="\n")
        return f"hidden file .model_license holding {tag[:16]}..."
    raise ops.OperationError(f"unknown channel {channel}")


def plant(source: Path, out: Path, channel: str, identifier: str) -> dict:
    source, out = Path(source), Path(out)
    if channel not in CHANNELS:
        raise ops.OperationError(f"channel must be one of {', '.join(CHANNELS)}")
    if out.exists() or out.is_symlink():
        raise ops.OperationError(f"{out} already exists; llmscan never overwrites a checkpoint")
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=out.parent, prefix=".llmscan-"))
    try:
        if source.is_file():
            build = work / out.name
            if channel in GGUF_CHANNELS and source.name.lower().endswith(".gguf"):
                note = plant_gguf(source, build, channel, identifier)
            elif channel in ST_CHANNELS and source.name.lower().endswith(".safetensors"):
                note = plant_safetensors(source, build, channel, identifier)
            else:
                raise ops.OperationError(f"channel {channel} does not apply to {source.name}")
        else:
            build = work / "model"
            build.mkdir()
            files = [p for p in sorted(source.rglob("*")) if p.is_file()]
            note = None
            for p in files:
                rel = p.relative_to(source).as_posix()
                if classify(rel) in ("download-bookkeeping", "vcs"):
                    continue
                dest = build / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                if channel in ST_CHANNELS and rel.endswith(".safetensors") and note is None:
                    note = plant_safetensors(p, dest, channel, identifier)
                elif channel in GGUF_CHANNELS and rel.endswith(".gguf") and note is None:
                    note = plant_gguf(p, dest, channel, identifier)
                else:
                    shutil.copyfile(p, dest)
            if channel in DIR_CHANNELS:
                note = plant_dir_channel(build, channel, identifier)
            if note is None:
                raise ops.OperationError(f"channel {channel} does not apply to {source}")
        os.rename(build, out)
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return {"output": str(out), "channel": channel, "identifier": identifier, "planted": note}
