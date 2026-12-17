"""`integrity.*` operations: inspect one checkpoint without a reference model."""

from __future__ import annotations

import json
from pathlib import Path

from llmscan import ops
from llmscan.checkpoint import open_checkpoint
from llmscan.integrity import code, metadata, pickles, structure, tensorstats, weights
from llmscan.integrity.findings import EXACT, Finding, report
from llmscan.safetensors_io import FLOAT_DTYPES, CheckpointError

_MODEL = ops.Param("model", "path", "model directory, .safetensors or .gguf file", required=True)

_FILE_LIMITS = [
    "Only safetensors and GGUF containers are parsed; other weight formats are listed, not read.",
    "Code and pickles are inspected statically. Obfuscated code can hide what a static scan looks for.",
    "Code loaded from another repository at run time (auto_map with a repository prefix) is not part of the download and was not read.",
]
_WEIGHT_LIMITS = [
    "A backdoor trained into the weights has the statistics of ordinary training and is not visible to these checks.",
    "An edit rounded to the checkpoint's own precision leaves no precision trace.",
    "Layer-peer checks skip the first and last two layers and groups with fewer than eight layers, and only see "
    "departures of about a factor of two or more.",
    "The shared-direction check sees a fully removed direction; partial or per-layer-weighted ablation is not detected.",
    "Quantized GGUF tensors and integer tensors are not decoded.",
]


def _root(model: str) -> tuple[Path, Path | None]:
    path = Path(model).expanduser()
    if not path.exists():
        raise ops.OperationError(f"{path}: no such file or directory")
    return path, path if path.is_dir() else None


def _subject(path: Path) -> dict:
    return {"model": str(path)}


def _files(job: ops.Job, path: Path, root: Path | None) -> tuple[list[Finding], dict, list[Path], dict]:
    files, cut = structure.list_files(path)
    base = root or path
    job.report(0.0, "reading weight file headers")
    findings, headers = structure.weight_files(base, files)
    if root is not None:
        findings += structure.shard_index(root, headers)
        findings += structure.formats(root, files)
    measurements = {"files": len(files), "listing_truncated": cut,
                    "bytes": sum(f.stat().st_size for f in files if f.is_file()),
                    "weight_containers": sorted(headers) + sorted(
                        str(f.relative_to(base)) if f != base else f.name for f in files if f.suffix.lower() == ".gguf")}
    return findings, measurements, files, headers


@ops.operation("integrity.files",
               "Check that weight files parse as declared, shards match their index, and nothing unexpected sits beside them.",
               [_MODEL])
def integrity_files(job: ops.Job, p: dict) -> dict:
    """Peak memory: one container header (at most 16 MiB)."""
    path, root = _root(p["model"])
    findings, measurements, _, _ = _files(job, path, root)
    return report(_subject(path), ["serialization", "shard_index", "formats"], findings, _FILE_LIMITS[:1], measurements)


@ops.operation("integrity.pickles",
               "List what each pickle-format weight file would import when loaded, without loading it.", [_MODEL])
def integrity_pickles(job: ops.Job, p: dict) -> dict:
    """Peak memory: one pickle opcode stream, at most 256 MiB for an archive member (typically under 1 MiB)."""
    path, root = _root(p["model"])
    files, _ = structure.list_files(path)
    findings, summaries = pickles.scan(root or path.parent, files)
    return report(_subject(path), ["pickle"], findings, _FILE_LIMITS[1:2], {"pickle_files": summaries})


@ops.operation("integrity.code",
               "Inspect the custom Python code a checkpoint asks loaders to run (auto_map / trust_remote_code).", [_MODEL])
def integrity_code(job: ops.Job, p: dict) -> dict:
    """Peak memory: one source file and its syntax tree."""
    path, root = _root(p["model"])
    if root is None:
        return report(_subject(path), ["code"], [], ["A single weight file carries no code; pass the model directory."])
    files, _ = structure.list_files(path)
    findings, summary = code.scan(root, files)
    return report(_subject(path), ["code"], findings, _FILE_LIMITS[1:], summary)


def _metadata(path: Path, root: Path | None, ck) -> tuple[list[Finding], dict]:
    gguf = getattr(ck, "metadata", None) if ck is not None else None
    sources = metadata.template_sources(root, gguf)
    findings = metadata.chat_templates(sources)
    measurements: dict = {"chat_templates": {k: len(v) for k, v in sources.items()}}
    if root is not None:
        findings += metadata.tokenizer(root)
    if ck is not None:
        found, observed = metadata.architecture(root, ck.tensors, ck.ignored)
        findings += found
        measurements["observed"] = observed
    if gguf:
        measurements["gguf"] = {k: v for k, v in gguf.items()
                                if k.startswith("general.") and isinstance(v, (str, int, float, bool)) and len(str(v)) < 300}
    return findings, measurements


def _open(path: Path):
    """The checkpoint, or None and the finding that says why it cannot be opened."""
    try:
        return open_checkpoint(path), None
    except (CheckpointError, OSError, ValueError, KeyError) as e:
        return None, structure._unreadable(path.name, e)


@ops.operation("integrity.metadata",
               "Check configuration, chat templates, tokenizer and generation settings, and that the configuration "
               "matches the stored tensors.", [_MODEL])
def integrity_metadata(job: ops.Job, p: dict) -> dict:
    """Peak memory: the parsed JSON files and the tensor table (no tensor data is read)."""
    path, root = _root(p["model"])
    ck, problem = _open(path)
    try:
        findings, measurements = _metadata(path, root, ck)
    finally:
        if ck is not None:
            ck.close()
    return report(_subject(path), ["chat_template", "tokenizer", "generation", "architecture"],
                  findings + ([problem] if problem else []),
                  ["Templates are matched against known risky constructs; a new trick can pass.",
                   "Fixed template text is listed for a person to read; its meaning is not judged."], measurements)


_WEIGHT_PARAMS = [
    ops.Param("spectral", "bool", "compute singular values (needed for the direction and rank checks)", default=True),
    ops.Param("max_tensor_mib", "int", "tensors larger than this are streamed in blocks and get no spectrum",
              default=4096, minimum=1, advanced=True),
    ops.Param("tensor_table", "path", "write one JSON line of measurements per tensor to this file"),
]


def _weights(job: ops.Job, ck, p: dict, lo: float = 0.0, hi: float = 1.0) -> tuple[list[Finding], dict]:
    names = list(ck.tensors)
    total = sum(ck.tensors[n].numel for n in names) or 1
    done, records, skipped = 0, [], {}
    for name in names:
        job.report(lo + (hi - lo) * done / total, name)
        record = tensorstats.measure(ck, name, spectral=p["spectral"], max_bytes=p["max_tensor_mib"] << 20)
        done += ck.tensors[name].numel
        if record is None:
            dtype = ck.tensors[name].dtype
            skipped[dtype] = skipped.get(dtype, 0) + 1
        else:
            records.append(record)
    findings = weights.analyse(records)
    if p.get("tensor_table"):
        table = Path(p["tensor_table"])
        table.parent.mkdir(parents=True, exist_ok=True)
        with table.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(weights.public(r)) + "\n")
    measurements = {
        "tensors_measured": len(records), "tensors_not_decoded": skipped,
        "values_measured": sum(r["numel"] for r in records),
        "nan": sum(r["nan"] for r in records), "inf": sum(r["inf"] for r in records),
        "token_matrices": {r["name"]: r["_row_summary"] for r in records if "_row_summary" in r},
    }
    if p.get("tensor_table"):
        measurements["tensor_table"] = str(p["tensor_table"])
    return findings, measurements


@ops.operation("integrity.weights",
               "Measure every tensor: NaN/inf, storage precision, departures from the same matrix in other layers, "
               "a direction removed across layers, and unusual token rows.", [_MODEL] + _WEIGHT_PARAMS, experimental=True)
def integrity_weights(job: ops.Job, p: dict) -> dict:
    """Peak memory: one tensor as float32 plus, with spectral=true, 24*n^2 bytes for its smaller side n
    (about 1.1 GiB for a 4096-wide layer of a 7B model). Token matrices and tensors above
    max_tensor_mib are read in 16 MiB blocks."""
    path, _ = _root(p["model"])
    ck, problem = _open(path)
    if ck is None:
        return report(_subject(path), [], [problem], _WEIGHT_LIMITS)
    with ck:
        findings, measurements = _weights(job, ck, p)
    return report(_subject(path), [c.__name__ for c in weights.CHECKS], findings, _WEIGHT_LIMITS, measurements)


@ops.operation("integrity.scan",
               "Run every reference-free integrity check on one checkpoint and return the findings in one report.",
               [_MODEL, ops.Param("weights", "bool", "also read every tensor (the slow part)", default=True)] + _WEIGHT_PARAMS,
               experimental=True)
def integrity_scan(job: ops.Job, p: dict) -> dict:
    """Peak memory: as integrity.weights when weights=true, otherwise as integrity.metadata."""
    path, root = _root(p["model"])
    findings, measurements, files, _ = _files(job, path, root)
    checks = ["serialization", "shard_index", "formats", "pickle", "code", "chat_template", "tokenizer", "generation",
              "architecture"]
    found, summaries = pickles.scan(root or path.parent, files)
    findings += found
    measurements["pickle_files"] = summaries
    if root is not None:
        found, summary = code.scan(root, files)
        findings += found
        measurements["code"] = summary
    ck, problem = _open(path)
    if ck is None:
        if not any(f.check == "serialization.unreadable" for f in findings):
            findings.append(problem)
        measurements["weights"] = "not analysed: the checkpoint could not be opened"
    else:
        with ck:
            found, more = _metadata(path, root, ck)
            findings += found
            measurements.update(more)
            if p["weights"]:
                found, more = _weights(job, ck, p, 0.05, 1.0)
                findings += found
                measurements["weights"] = more
                checks += [c.__name__ for c in weights.CHECKS]
    job.report(1.0, "done")
    return report(_subject(path), checks, findings, _FILE_LIMITS + (_WEIGHT_LIMITS if p["weights"] else []), measurements)


@ops.operation("integrity.manifest",
               "Hash every file of a checkpoint (SHA-256), and compare with a manifest written earlier or by the publisher.",
               [_MODEL, ops.Param("expected", "path", "manifest JSON to verify against (from this operation's `out`)"),
                ops.Param("out", "path", "write the manifest to this JSON file")])
def integrity_manifest(job: ops.Job, p: dict) -> dict:
    """Peak memory: 1 MiB read buffer. The hashes equal the `sha256` Hugging Face lists for LFS files,
    so a download can be checked against the hub's file listing."""
    path, root = _root(p["model"])
    files, cut = structure.list_files(path)
    base = root or path.parent
    total = sum(f.stat().st_size for f in files) or 1
    done, hashes = 0, {}
    for f in files:
        job.report(done / total, f.name)
        hashes[str(f.relative_to(base))] = {"sha256": structure.sha256(f, job), "size": f.stat().st_size}
        done += f.stat().st_size
    findings: list[Finding] = []
    if p["expected"]:
        try:
            expected = json.loads(Path(p["expected"]).read_text(encoding="utf-8"))["files"]
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise ops.OperationError(f"{p['expected']}: not a manifest: {e}") from None
        differing = sorted(n for n in expected if n in hashes and hashes[n]["sha256"] != expected[n]["sha256"])
        missing = sorted(set(expected) - set(hashes))
        added = sorted(set(hashes) - set(expected))
        if differing or missing or added:
            findings.append(Finding(
                "provenance.manifest_mismatch", "high", "Files differ from the manifest", str(p["expected"]),
                {"changed": differing[:50], "missing": missing[:50], "added": added[:50]}, 0.95, EXACT,
                ["The manifest describes another revision of the model.",
                 "Local tools rewrote a file (a tokenizer re-saved by a newer library)."]))
    manifest = {"model": str(path), "files": hashes}
    if p["out"]:
        Path(p["out"]).parent.mkdir(parents=True, exist_ok=True)
        Path(p["out"]).write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    result = report(_subject(path), ["sha256"], findings,
                    ["Matching hashes show the files are the ones the manifest describes, not that those files are safe."],
                    {"files": hashes, "listing_truncated": cut, "verified_against": p["expected"]})
    return result
