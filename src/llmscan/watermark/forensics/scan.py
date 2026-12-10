"""Scan a checkpoint for every place outside the trained weight values that could hold a
per-download identifier, and compare copies channel by channel.

`scan(path)` returns findings (one per channel and file) and an `Evidence`. A lone checkpoint can
only show that a channel is in a non-canonical or unusual state; ordinary published checkpoints
are non-canonical too, so the verdict is "watermark-evidence" only for forms no common writer
produces, and otherwise "insufficient-evidence". `diff(paths)` is the decisive test when two
copies of the same release exist: any channel that differs between them is a per-copy channel.

Peak memory: one file header or one parsed JSON file, plus 8 MiB chunks of tensor bytes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from llmscan import ops
from llmscan.safetensors_io import FLOAT_DTYPES, CheckpointError, read_header, tied_embeddings
from llmscan.watermark import Evidence
from llmscan.watermark.forensics import archives, gguf_layout, st_layout, textfiles, values
from llmscan.watermark.forensics.common import ANOMALOUS, CANONICAL, VARIABLE, Finding, classify, log2_factorial

VERSION = "1"
MAX_FILES = 20_000


def list_files(root: Path) -> list[Path]:
    out = []
    for p in sorted(root.rglob("*")):
        if p.is_file() or p.is_symlink():
            out.append(p)
            if len(out) > MAX_FILES:
                raise ops.OperationError(f"{root}: more than {MAX_FILES} files")
    return out


def _value_findings(file: Path, where: str, job: ops.Job, base: float, span: float) -> tuple[list[Finding], dict[str, float]]:
    infos = sorted(read_header(file).values(), key=lambda t: t.start)
    total = sum(t.nbytes for t in infos) or 1
    done = 0
    agg = {"nan": 0, "nan_noncanonical": 0, "inf": 0, "neg_zero": 0, "pos_zero": 0, "subnormal": 0}
    loc: dict[str, float] = {}
    nan_tensors, negz_tensors, slack, partial, nonfloat = [], [], [], [], []
    with file.open("rb") as f:
        for t in infos:
            job.report(base + span * done / total, t.name)
            done += t.nbytes
            if t.dtype not in FLOAT_DTYPES:
                nonfloat.append(f"{t.name} ({t.dtype}{list(t.shape)})")
                continue
            s = values.bit_stats(values.iter_raw(f, t), t.dtype)
            for k in agg:
                agg[k] += s[k]
            if s["nan_noncanonical"]:
                nan_tensors.append(f"{t.name}: {s['nan_noncanonical']} of {s['nan']} NaNs, payloads {[hex(p) for p in s['nan_payloads'][:4]]}")
                loc[t.name] = loc.get(t.name, 0) + s["nan_noncanonical"]
            if s["neg_zero"]:
                negz_tensors.append(f"{t.name}: {s['neg_zero']} negative, {s['pos_zero']} positive")
                if s["pos_zero"]:
                    loc[t.name] = loc.get(t.name, 0) + min(s["neg_zero"], s["pos_zero"])
            if t.dtype in ("F32", "F64") and s["numel"]:
                frac = s["narrow_exact"] / s["numel"]
                if frac == 1.0 and s["numel"] >= 64:
                    slack.append(t.name)
                elif frac >= 0.99 and s["numel"] >= 1024:
                    partial.append(f"{t.name}: {s['numel'] - s['narrow_exact']} of {s['numel']} values off the narrower grid")
                    loc[t.name] = loc.get(t.name, 0) + (s["numel"] - s["narrow_exact"])
    out = []
    out.append(Finding("values.nan_payload", where, ANOMALOUS if agg["nan_noncanonical"] else CANONICAL,
                       None if agg["nan"] else 0,
                       (f"{agg['nan']} NaN values, {agg['nan_noncanonical']} with a payload other than the canonical quiet NaN: "
                        + "; ".join(nan_tensors[:4])) if agg["nan"] else "no NaN values (a NaN's mantissa and sign bits are free, but a NaN weight breaks the model)"))
    zeros = agg["neg_zero"] + agg["pos_zero"]
    mixed = agg["neg_zero"] and agg["pos_zero"]
    out.append(Finding("values.zero_sign", where, VARIABLE if agg["neg_zero"] else CANONICAL, float(zeros),
                       f"{zeros} exact zeros, {agg['neg_zero']} of them negative"
                       + ("; the sign of a zero weight is one free bit" if zeros else "")
                       + ((": " + "; ".join(negz_tensors[:3])) if mixed else ""),
                       "kept at level standard; removed at level strict"))
    if slack:
        out.append(Finding("values.unused_precision", where, VARIABLE, None,
                           f"{len(slack)} tensors are stored wider than their content (every value fits the next narrower float type), "
                           f"e.g. {slack[:3]}; the unused low bits could be written without leaving the wide type", "kept"))
    if partial:
        out.append(Finding("values.partial_precision", where, ANOMALOUS, None,
                           "tensors where all but a few values fit the narrower float type: " + "; ".join(partial[:4]), "kept"))
    if nonfloat:
        out.append(Finding("values.non_float_tensors", where, VARIABLE, None,
                           f"{len(nonfloat)} integer or boolean tensors (buffers such as masks or position ids; "
                           f"loaders often rebuild these and ignore the stored copy): {nonfloat[:4]}", "kept"))
    return out, loc


def _tied_head(root: Path, files: list[Path]) -> list[Finding]:
    """A stored output head that the loader ignores because config.json ties it to the embedding."""
    if not tied_embeddings(root):
        return []
    infos = {}
    for f in files:
        infos.update(read_header(f))
    head = infos.get("lm_head.weight")
    emb = next((infos[n] for n in infos if n.endswith(("embed_tokens.weight", "wte.weight", "embed_in.weight"))), None)
    if head is None or emb is None or head.nbytes != emb.nbytes:
        return []
    ha, hb = hashlib.sha256(), hashlib.sha256()
    with head.file.open("rb") as fa, emb.file.open("rb") as fb:
        for a, b in zip(values.iter_raw(fa, head), values.iter_raw(fb, emb)):
            ha.update(a)
            hb.update(b)
    same = ha.digest() == hb.digest()
    return [Finding("values.ignored_tensor", "lm_head.weight", CANONICAL if same else ANOMALOUS, head.nbytes * 8.0,
                    "config.json ties the output head to the embedding, so loaders never read the stored lm_head.weight; "
                    + ("it is byte-identical to the embedding" if same else "it DIFFERS from the embedding: unread bytes that hold something else"),
                    "kept")]


def scan_path(path: Path, job: ops.Job, check_values: bool = True) -> tuple[list[Finding], dict[str, float]]:
    findings: list[Finding] = []
    loc: dict[str, float] = {}
    if path.is_file():
        name = path.name
        if name.lower().endswith(".gguf"):
            findings += gguf_layout.scan_file(path, name)
        elif name.lower().endswith(".safetensors"):
            findings += st_layout.scan_file(path, name)
            if check_values:
                f, loc = _value_findings(path, name, job, 0.0, 1.0)
                findings += f
        else:
            found = archives.scan_archive(path, name)
            if not found:
                raise ops.OperationError(f"{path}: not a model directory, .safetensors, .gguf, zip or tar file")
            findings += found
        findings += archives.scan_file_attributes(path.parent, [path])
        return findings, loc
    if not path.is_dir():
        raise ops.OperationError(f"{path}: no such file or directory")

    files = list_files(path)
    rel = {p: p.relative_to(path).as_posix() for p in files}
    classes: dict[str, list[Path]] = {}
    for p in files:
        classes.setdefault(classify(rel[p]), []).append(p)
    weights = classes.get("weights", [])
    st_files = [p for p in weights if p.name.endswith(".safetensors")]
    total = sum(p.stat().st_size for p in st_files) or 1
    done = 0
    for p in weights:
        job.report(0.9 * done / total, rel[p])
        if p.name.endswith(".safetensors"):
            findings += st_layout.scan_file(p, rel[p])
            if check_values:
                size = p.stat().st_size
                f, l = _value_findings(p, rel[p], job, 0.9 * done / total, 0.9 * size / total)
                done += size
                findings += f
                loc.update(l)
        else:
            findings += gguf_layout.scan_file(p, rel[p])
    top_st = [p for p in st_files if p.parent == path]
    if top_st and check_values:
        try:
            findings += _tied_head(path, top_st)
        except (CheckpointError, OSError):
            pass

    # shards
    if len(top_st) > 1 or classes.get("shard-index"):
        n_tensors = sum(len(read_header(p)) for p in top_st)
        import re
        standard = all(re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", p.name) for p in top_st) or [p.name for p in top_st] == ["model.safetensors"]
        findings.append(Finding(
            "shards.assignment", ".", VARIABLE, n_tensors * max(1.0, __import__("math").log2(max(2, len(top_st)))) if len(top_st) > 1 else 0,
            f"{len(top_st)} weight files ({', '.join(p.name for p in top_st[:4])}); which tensor goes in which file, the number of files "
            "and their names are free" + ("" if standard else "; file names do not follow the model-XXXXX-of-XXXXX pattern")))
        for p in classes.get("shard-index", []):
            findings += textfiles.scan_json(p, rel[p], "config")

    for p in classes.get("model-json", []):
        role = "vocab" if p.name in ("vocab.json", "added_tokens.json") else "tokenizer" if p.name == "tokenizer.json" else "config"
        findings += textfiles.scan_json(p, rel[p], role)
    for p in classes.get("model-text", []) + classes.get("documentation", []):
        findings += textfiles.scan_text(p, rel[p])
    for p in classes.get("pickle-weights", []) + classes.get("training-artifact", []) + classes.get("other", []):
        findings += archives.scan_archive(p, rel[p])
    findings += archives.scan_download_records(path)

    for cls, label, state in (("training-artifact", "training by-products (arguments, logs, optimizer state: these record paths, host names and times)", VARIABLE),
                              ("documentation", "documentation files (free text)", VARIABLE),
                              ("pickle-weights", "pickle-format weight files (a second copy of the weights that safetensors loaders ignore)", VARIABLE),
                              ("vcs", "version-control files", VARIABLE),
                              ("hidden", "hidden files", ANOMALOUS),
                              ("other", "files no loader reads", VARIABLE)):
        group = classes.get(cls, [])
        if group:
            findings.append(Finding(f"files.{cls}", ".", state, None,
                                    f"{len(group)} {label}: {', '.join(rel[p] for p in group[:6])}"))
    findings.append(Finding("files.names_and_order", ".", VARIABLE, log2_factorial(len(files)),
                            f"{len(files)} files; directory order is file-system dependent, but an archive of them fixes an order"))
    findings += archives.scan_file_attributes(path, [p for p in files if classify(rel[p]) not in ("download-bookkeeping", "vcs")])
    return findings, loc


def evidence(findings: list[Finding], loc: dict[str, float], differing: list[str] | None = None) -> Evidence:
    anomalous = [f for f in findings if f.state == ANOMALOUS]
    variable = [f for f in findings if f.state == VARIABLE]
    lines = [f"{f.channel} [{f.where}]: {f.detail}" for f in anomalous]
    if differing:
        verdict, score = "watermark-evidence", float(len(differing))
        lines = [f"differs from the reference copy: {c}" for c in differing] + lines
    elif anomalous:
        verdict, score = "watermark-evidence", float(len(anomalous))
    elif variable:
        verdict, score = "insufficient-evidence", 0.0
    else:
        verdict, score = "no-evidence", 0.0
    return Evidence(
        method="forensics.scan", version=VERSION, verdict=verdict, score=score, localization=loc, findings=lines,
        alternatives=[
            "a different or older serializer, a hand-edited file, or a conversion tool produces non-canonical layout without any intent to mark",
            "provenance fields, timestamps and download records vary between ordinary downloads of the same release",
            "identifier-shaped strings can be public (a dataset path, a commit hash) rather than per-recipient",
        ],
        assumptions=[
            "only channels outside the trained weight values are examined; this says nothing about marks in the values themselves",
            "the canonical forms are those of the safetensors reference writer, transformers' JSON output and zero-padded GGUF",
            "without a second copy of the same release, a channel's state shows capacity and oddity, not that it encodes an identity",
        ])


def signature(path: Path, job: ops.Job) -> dict[str, str]:
    """A digest per channel, for comparing copies: equal digests mean the channel carries the same bits."""
    sig: dict[str, str] = {}

    def h(b: bytes) -> str:
        return hashlib.sha256(b).hexdigest()[:16]

    def st(file: Path, where: str) -> None:
        raw, header = st_layout.raw_header(file)
        infos = read_header(file)
        sig[f"{where}|safetensors.header.bytes"] = h(raw)
        sig[f"{where}|safetensors.metadata"] = h(json.dumps(header.get("__metadata__"), sort_keys=True).encode())
        sig[f"{where}|safetensors.tensor_order"] = h("\n".join(t.name for t in sorted(infos.values(), key=lambda t: t.start)).encode())
        sig[f"{where}|safetensors.header.key_order"] = h("\n".join(header).encode())
        with file.open("rb") as f:
            for t in infos.values():
                job.check()
                d = hashlib.sha256()
                for chunk in values.iter_raw(f, t):
                    d.update(chunk)
                sig[f"tensor|{t.name}"] = f"{t.dtype}{list(t.shape)}:{d.hexdigest()[:16]}"

    def gg(file: Path, where: str) -> None:
        lay = gguf_layout.parse(file)
        sig[f"{where}|gguf.kv.order"] = h("\n".join(k.key for k in lay.kvs).encode())
        sig[f"{where}|gguf.tensor_info.order"] = h("\n".join(t.name for t in lay.tensors).encode())
        for k, v in gguf_layout.kv_digests(file).items():
            sig[f"{where}|gguf.kv|{k}"] = v[:16]
        with file.open("rb") as f:
            d = hashlib.sha256()
            for _, a, b in gguf_layout.regions(lay):
                f.seek(a)
                d.update(f.read(min(b - a, 1 << 24)))
                d.update(str(b - a).encode())
            sig[f"{where}|gguf.padding"] = d.hexdigest()[:16]
        for k, v in gguf_layout.tensor_digests(file).items():
            sig[f"tensor|{k}"] = v[:16]

    if path.is_file():
        (gg if path.name.lower().endswith(".gguf") else st)(path, "weights")
        return sig
    files = list_files(path)
    rel = {p: p.relative_to(path).as_posix() for p in files}
    kept = [p for p in files if classify(rel[p]) not in ("download-bookkeeping", "vcs")]
    sig["files.names"] = h("\n".join(rel[p] for p in kept).encode())
    sig["files.timestamps"] = h("\n".join(f"{rel[p]}:{p.stat().st_mtime_ns}" for p in kept).encode())
    sig["download.records"] = h("\n".join(rel[p] + ":" + h(p.read_bytes()) for p in files
                                          if classify(rel[p]) == "download-bookkeeping" and p.name.endswith(".metadata")).encode())
    for p in kept:
        cls = classify(rel[p])
        if cls == "weights":
            (gg if p.name.endswith(".gguf") else st)(p, rel[p])
        elif cls in ("model-json", "shard-index") and p.stat().st_size <= textfiles.MAX_JSON_BYTES:
            data = p.read_bytes()
            sig[f"{rel[p]}|bytes"] = h(data)
            try:
                obj, _ = textfiles.parse(data.decode("utf-8-sig"))
                sig[f"{rel[p]}|content"] = h(textfiles.canonical_json(obj).encode())
            except (ValueError, RecursionError):
                pass
        elif p.stat().st_size <= (64 << 20):
            sig[f"{rel[p]}|bytes"] = h(p.read_bytes())
    return sig


# Channels that record where and when a copy was made, not what was distributed: `cp -r`, an archive
# extraction or a second download changes them. They can carry an identifier, so a difference is
# reported, but it is never evidence of one.
ENVIRONMENT_CHANNELS = ("files.timestamps", "download.records")


def diff_signatures(sigs: list[dict[str, str]]) -> dict:
    keys = sorted(set().union(*sigs))
    differing = [k for k in keys if len({s.get(k) for s in sigs}) > 1]
    tensors = [k.split("|", 1)[1] for k in differing if k.startswith("tensor|")]
    layout_only = []
    for k in differing:
        if k.endswith("|bytes") and (k[:-6] + "|content") in sigs[0] and (k[:-6] + "|content") not in differing:
            layout_only.append(k[:-6])
    channels = [k for k in differing if not k.startswith("tensor|")]
    return {"channels": channels, "environment_channels": [k for k in channels if k in ENVIRONMENT_CHANNELS],
            "tensors": tensors, "layout_only_files": layout_only, "identical": not differing, "compared": len(keys)}
