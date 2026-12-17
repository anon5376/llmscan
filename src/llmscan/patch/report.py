"""Tensor-level difference reports, integrity verification and export validation.

All three read both checkpoints through the memory-mapped readers in bounded chunks: peak memory
is a few MiB plus the report itself (one small record per differing tensor). The optional runtime
check in `validate` loads the model with torch and therefore needs the model's size in RAM.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from llmscan import atomic, inventory, ops
from llmscan.checkpoint import open_checkpoint
from llmscan.csv_safety import csv_fieldnames, encode_row
from llmscan.patch import container, manifest_path, read_manifest, undo_path
from llmscan.patch.hashing import (checkpoint_files, checkpoint_hashes, checkpoint_id, compare_tensor, decode, file_hashes,
                                   sha256, stored_chunks, tensor_sha256)
from llmscan.safetensors_io import FLOAT_DTYPES, CheckpointError

CSV_FIELDS = ["name", "layer", "kind", "status", "dtype", "before_dtype", "shape", "elements", "elements_changed",
              "max_abs_change", "l2_change", "l2_before", "relative_change", "non_finite_after", "before_sha256", "after_sha256"]


def _open(path):
    try:
        return open_checkpoint(path)
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None


def _source_of(export: Path, source: str | None) -> Path:
    if source:
        return Path(source)
    m = read_manifest(export)
    if not m or not m.get("source"):
        raise ops.OperationError(f"{export} has no llmscan manifest naming its source; pass source=")
    return Path(m["source"])


def diff(export: str | Path, source: str | Path | None = None, report: str | Path | None = None,
         top: int = 20, job: ops.Job | None = None) -> dict:
    """How `export` differs from `source` (default: the source its manifest names), tensor by tensor.

    Status per tensor comes from `llmscan.inventory.compare` (identical / changed / shape or dtype
    mismatch / present on one side only). Every changed float tensor gets exact statistics of the
    stored values. If the export has a manifest, the report also lists tensors that changed without
    being declared there, and declared tensors that did not change. `report` (a new `.json` or
    `.csv` path) receives one row per differing tensor; the result carries the `top` largest.
    """
    job = job or ops.Job()
    export = Path(export)
    src = _source_of(export, source)
    if report is not None:
        report = Path(report)
        if report.suffix.lower() not in (".json", ".csv"):
            raise ops.OperationError("report: use a .json or .csv path")
        container.refuse_output(report, src, export)
    with _open(src) as a, _open(export) as b:
        job.report(0.0, "comparing bytes")
        rows = inventory.compare(a, b)
        counts = {s: 0 for s in inventory.STATUSES}
        for r in rows:
            counts[r.status] += 1
        changed_rows = [r for r in rows if r.status == inventory.CHANGED]
        total = sum(r.numel for r in changed_rows) or 1
        done = 0
        details = []
        for r in rows:
            if r.status == inventory.IDENTICAL:
                continue
            d = {"name": r.name, "layer": r.layer, "kind": r.kind, "status": r.status,
                 "dtype": r.suspect_dtype or r.base_dtype, "shape": r.suspect_shape or r.base_shape, "elements": r.numel}
            if r.status == inventory.CHANGED:
                job.report(0.5 + 0.5 * done / total, r.name)
                rec = compare_tensor(a, b, r.name)
                rec.pop("identical")
                rec.pop("shape")
                d.update(rec)
                done += r.numel
            elif r.status in (inventory.SHAPE_MISMATCH, inventory.DTYPE_MISMATCH):
                d.update({"before_dtype": r.base_dtype, "before_shape": r.base_shape,
                          "before_sha256": tensor_sha256(a, r.name), "after_sha256": tensor_sha256(b, r.name)})
            details.append(d)
        params_total = sum(r.numel for r in rows)
        sq = sum((d.get("l2_change") or 0.0) ** 2 for d in details)
        sq_before = sum((d.get("l2_before") or 0.0) ** 2 for d in details)
        by_kind: dict[str, dict] = {}
        by_layer: dict[str, dict] = {}
        for d in details:
            for table, key in ((by_kind, d["kind"]), (by_layer, "none" if d["layer"] is None else str(d["layer"]))):
                e = table.setdefault(key, {"tensors": 0, "elements_changed": 0, "l2_change_sq": 0.0, "max_abs_change": 0.0})
                e["tensors"] += 1
                e["elements_changed"] += d.get("elements_changed") or 0
                e["l2_change_sq"] += (d.get("l2_change") or 0.0) ** 2
                e["max_abs_change"] = max(e["max_abs_change"], d.get("max_abs_change") or 0.0)
        for table in (by_kind, by_layer):
            for e in table.values():
                e["l2_change"] = math.sqrt(e.pop("l2_change_sq"))
        summary = {
            "tensors": len(rows), "status": {k: v for k, v in counts.items() if v},
            "parameters": params_total,
            "parameters_in_changed_tensors": sum(r.numel for r in changed_rows),
            "elements_changed": sum(d.get("elements_changed") or 0 for d in details),
            "max_abs_change": max((d.get("max_abs_change") or 0.0 for d in details), default=0.0),
            "l2_change": math.sqrt(sq),
            "relative_change_of_changed_tensors": math.sqrt(sq) / math.sqrt(sq_before) if sq_before else None,
            "non_finite_after": sum(d.get("non_finite_after") or 0 for d in details),
            "recast_only": sorted({f"{r.base_dtype}->{r.suspect_dtype}" for r in rows
                                   if r.status == inventory.IDENTICAL and r.base_dtype != r.suspect_dtype}),
            "resaved_as": sorted({r.resave_dtype for r in rows if r.resave_dtype}),
        }
        result = {"source": str(src), "export": str(export), "summary": summary, "by_kind": dict(sorted(by_kind.items())),
                  "by_layer": by_layer, "text": inventory.summarize(rows)}
        m = read_manifest(export)
        if m and isinstance(m.get("changed"), list):
            declared, actual = set(m["changed"]), {d["name"] for d in details}
            result["manifest"] = {"declared_changed": len(declared), "undeclared_changes": sorted(actual - declared),
                                  "declared_but_identical": sorted(declared - actual),
                                  "agrees": actual == declared}
    ranked = sorted(details, key=lambda d: -(d.get("l2_change") or 0.0))
    result["tensors"] = ranked[:top] if top else ranked
    result["tensors_omitted"] = max(0, len(ranked) - len(result["tensors"]))
    if report is not None:
        if report.suffix.lower() == ".json":
            atomic.write_text(report, json.dumps({**result, "tensors": details, "tensors_omitted": 0}, indent=2) + "\n")
        else:
            def write(tmp: Path):
                with open(tmp, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=csv_fieldnames(CSV_FIELDS), extrasaction="ignore")
                    w.writeheader()
                    for d in details:
                        w.writerow(encode_row({k: d.get(k, "") for k in CSV_FIELDS}))
            atomic.write(report, write)
        result["report"] = str(report)
    return result


def _compare_hashes(expected: dict, actual: dict) -> dict:
    return {
        "mismatched": sorted(k for k in expected if k in actual and actual[k] != expected[k]),
        "missing": sorted(k for k in expected if k not in actual),
        "unexpected": sorted(k for k in actual if k not in expected),
    }


def verify(export: str | Path, source: str | Path | None = None, tensors: bool = False, job: ops.Job | None = None) -> dict:
    """Recompute SHA-256 hashes and compare them with the export's manifest.

    Always checks every output file and the undo data. `source` (or `source=auto` to use the path
    in the manifest) also checks that the original still has the bytes it had when the export was
    made. `tensors=True` re-hashes each changed tensor to localize damage. The manifest is not
    signed: this detects corruption and accidental edits, not a forger who rewrites the manifest.
    """
    job = job or ops.Job()
    export = Path(export)
    m = read_manifest(export)
    if m is None:
        raise ops.OperationError(f"{export} has no llmscan manifest ({manifest_path(export)}); nothing to verify against")
    problems: list[str] = []
    job.report(0.0, "hashing export")
    out_cmp = _compare_hashes(m.get("output_sha256", {}), file_hashes(export))
    for kind, names in out_cmp.items():
        problems += [f"output file {n}: {kind}" for n in names]
    result: dict = {"export": str(export), "manifest": str(manifest_path(export)), "id": m.get("id"), "output": out_cmp}
    if m.get("undo"):
        up = undo_path(export)
        if not up.is_file():
            result["undo"] = "missing"
            problems.append("undo data is missing: rollback is not possible")
        else:
            ok = sha256(up) == m["undo"]["sha256"]
            result["undo"] = "ok" if ok else "mismatched"
            if not ok:
                problems.append("undo data does not match its recorded SHA-256")
    else:
        result["undo"] = "withheld" if m.get("undo_withheld") else "not recorded"
    if tensors and m.get("tensors"):
        bad = []
        with _open(export) as b:
            names = list(m["tensors"])
            for i, n in enumerate(names):
                job.report(0.5 + 0.3 * i / len(names), n)
                if n not in b.tensors or tensor_sha256(b, n) != m["tensors"][n].get("after_sha256"):
                    bad.append(n)
        result["changed_tensors_mismatched"] = bad
        problems += [f"tensor {n}: bytes differ from the manifest" for n in bad]
    if source:
        src = Path(m["source"]) if source == "auto" else Path(source)
        job.report(0.8, "hashing source")
        try:
            with _open(src) as a:
                src_cmp = _compare_hashes(m.get("source_sha256", {}), checkpoint_hashes(a))
        except ops.OperationError as e:
            src_cmp = {"error": str(e)}
            problems.append(f"source: {e}")
        else:
            for kind in ("mismatched", "missing"):
                problems += [f"source file {n}: {kind}" for n in src_cmp[kind]]
        result["source"] = {"path": str(src), **src_cmp}
    result["ok"] = not problems
    result["problems"] = problems
    return result


def _finite(ckpt, names, job, lo, hi) -> dict:
    bad = {}
    for i, n in enumerate(names):
        job.report(lo + (hi - lo) * i / max(1, len(names)), n)
        t = ckpt.tensors[n]
        if t.dtype not in FLOAT_DTYPES:
            continue
        count = 0
        for raw in stored_chunks(ckpt, n):
            v = decode(raw, t.dtype)
            count += int(v.size - int(np.isfinite(v).sum()))
        if count:
            bad[n] = count
    return bad


def validate(export: str | Path, source: str | Path | None = None, deep: bool = False, load: bool = False,
             prompt: str = "The capital of France is", max_new_tokens: int = 16, device: str = "auto",
             job: ops.Job | None = None) -> dict:
    """Check that an export is a well-formed, loadable checkpoint. Returns one entry per check.

    - `headers`: every weight file parses under the strict readers (sizes, offsets, no overlap).
    - `hashes`: the files match the manifest (skipped without a manifest).
    - `structure`: same tensor names, shapes and dtypes as the source (when the source is readable).
    - `finite`: no NaN/Inf in the changed tensors (`deep=True`: in every float tensor).
    - `config`: JSON files beside the weights parse.
    - `runtime` (`load=True`, needs the runtime extra and a model directory): the model loads,
      its log-probabilities on `prompt` are finite, and it generates `max_new_tokens` tokens.

    A passing result means these checks passed, not that the model behaves as intended.
    """
    job = job or ops.Job()
    export = Path(export)
    checks: list[dict] = []

    def add(name, status, detail="", **extra):
        checks.append({"check": name, "status": status, "detail": detail, **extra})

    try:
        b = open_checkpoint(export)
    except (CheckpointError, OSError) as e:
        add("headers", "fail", str(e))
        return {"export": str(export), "ok": False, "checks": checks}
    with b:
        add("headers", "pass", f"{len(b.files)} file(s), {len(b.tensors)} tensors",
            **({"set_aside": dict(b.ignored)} if b.ignored else {}))
        m = read_manifest(export)
        if m is None:
            add("hashes", "skip", "no llmscan manifest")
        else:
            v = verify(export, job=ops.Job(_stop=job._stop))
            add("hashes", "pass" if v["ok"] else "fail", "; ".join(v["problems"]) or "all files match the manifest")
        src = Path(source) if source else (Path(m["source"]) if m and m.get("source") else None)
        if src is None:
            add("structure", "skip", "no source to compare with")
        else:
            try:
                a = open_checkpoint(src)
            except (CheckpointError, OSError) as e:
                add("structure", "skip", f"source not readable: {e}")
            else:
                with a:
                    missing = sorted(set(a.tensors) - set(b.tensors))
                    extra = sorted(set(b.tensors) - set(a.tensors))
                    differ = sorted(n for n in set(a.tensors) & set(b.tensors)
                                    if (a.tensors[n].shape, a.tensors[n].dtype) != (b.tensors[n].shape, b.tensors[n].dtype))
                    bad = missing or extra or differ
                    add("structure", "fail" if bad else "pass",
                        f"{len(missing)} missing, {len(extra)} extra, {len(differ)} with another shape or dtype" if bad
                        else "same tensor names, shapes and dtypes as the source",
                        **({"missing": missing[:20], "extra": extra[:20], "differ": differ[:20]} if bad else {}))
        names = list(b.tensors) if deep or m is None else [n for n in m.get("changed", []) if n in b.tensors]
        bad = _finite(b, names, job, 0.3, 0.7)
        add("finite", "fail" if bad else "pass",
            f"{sum(bad.values())} NaN/Inf values in {len(bad)} tensors" if bad else f"{len(names)} tensors checked, all finite",
            **({"tensors": dict(list(bad.items())[:20])} if bad else {}))
        _, others = checkpoint_files(b)
        broken = []
        for rel, path in others.items():
            if path.suffix == ".json":
                try:
                    json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as e:
                    broken.append(f"{rel}: {e}")
        add("config", "fail" if broken else ("pass" if others else "skip"),
            "; ".join(broken) or (f"{sum(p.suffix == '.json' for p in others.values())} JSON files parse" if others else "single weight file"))
    if not load:
        add("runtime", "skip", "not requested (load=true)")
    elif not export.is_dir() or not (export / "config.json").is_file():
        add("runtime", "skip", "needs a model directory with config.json and a tokenizer")
    else:
        job.report(0.7, "loading with the runtime")
        try:
            from llmscan import runtime

            model = runtime.load(export, device=device)
            lp = model.logprobs(prompt)
            text = model.generate(prompt, max_new_tokens=max_new_tokens)
            finite = bool(np.isfinite(lp).all())
            ppl = float(np.exp(-lp.mean())) if finite and lp.size else None
            add("runtime", "pass" if finite and text.strip() else "fail",
                "loaded and generated" if finite and text.strip() else
                ("non-finite log-probabilities" if not finite else "empty generation"),
                prompt=prompt, generation=text, prompt_perplexity=ppl, device=model.device)
        except ImportError as e:
            add("runtime", "skip", str(e))
        except Exception as e:  # a model that fails to load is the finding, not a crash
            add("runtime", "fail", f"{type(e).__name__}: {e}")
    return {"export": str(export), "ok": all(c["status"] != "fail" for c in checks), "checks": checks}


def hash_checkpoint(model: str | Path, tensors: bool = False, job: ops.Job | None = None) -> dict:
    """SHA-256 of every file of a checkpoint, its weights id and structure id; optionally per tensor.

    `tensor_content_sha256` (with `tensors=True`) covers names, dtypes, shapes and tensor bytes
    only, so two files with the same weights but different headers or tensor order share it.
    """
    import hashlib

    from llmscan.patch.hashing import structure_sha256

    job = job or ops.Job()
    with _open(Path(model)) as c:
        weights, _ = checkpoint_files(c)
        job.report(0.0, "hashing files")
        hashes = checkpoint_hashes(c)
        out = {"model": str(model), "files": hashes, "weights_id": checkpoint_id(hashes, weights),
               "structure_sha256": structure_sha256(c), "tensors": len(c.tensors),
               "bytes": sum(p.stat().st_size for p in weights.values())}
        if tensors:
            per, h = {}, hashlib.sha256()
            names = sorted(c.tensors)
            for i, n in enumerate(names):
                job.report(0.5 + 0.5 * i / max(1, len(names)), n)
                t = c.tensors[n]
                per[n] = tensor_sha256(c, n)
                h.update(f"{n}\0{t.dtype}\0{'x'.join(map(str, t.shape))}\0{per[n]}\n".encode())
            out["tensor_sha256"] = per
            out["tensor_content_sha256"] = h.hexdigest()
    return out
