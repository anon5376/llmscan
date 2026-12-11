"""Write a canonical copy of a checkpoint and prove it is the same model.

`scrub` never touches the source. Levels:

  layout    every weight file is re-serialized in the reference layout (tensor order, compact
            header, zero padding), JSON files are rewritten with sorted keys, download records,
            version-control and hidden files are left out, links become regular files, and every
            file gets the same timestamp and mode. All parsed content is unchanged.
  standard  also drops content nothing reads at run time: free-form safetensors metadata,
            provenance fields in JSON, the text of Jinja comments, descriptive GGUF fields, training by-products, pickle
            copies of the weights and unknown files; NaN payloads become the canonical quiet NaN.
  strict    also drops documentation and turns -0 into +0.

`llmscan.io.write_like` deliberately preserves the source's layout and metadata, which is the
opposite of what a scrub needs, so the canonical layout is written here; values still move as
raw bytes, one 8 MiB chunk at a time, and the same manifest as `llmscan.patch.apply_edit` is
written. Peak memory: one file header plus one chunk, or one parsed JSON file.

`verify` compares two checkpoints tensor by tensor (dtype, shape and a SHA-256 of the stored
bytes; where bytes differ, the values, with NaN equal to NaN and -0 equal to +0) and file by file
(parsed JSON), and, when the runtime extra is installed, loads both and compares token ids and
next-token log-probabilities, which must be equal to the last bit.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import tempfile
import time
from pathlib import Path

import numpy as np

from llmscan import __version__, atomic, ops
from llmscan.patch import file_hashes, manifest_path
from llmscan.safetensors_io import FLOAT_DTYPES, CheckpointError, read_header
from llmscan.watermark.forensics import gguf_layout, st_layout, textfiles, values
from llmscan.watermark.forensics.common import classify

LEVELS = ("layout", "standard", "strict")
EPOCH = 315532800  # 1980-01-01T00:00:00Z, the earliest time a zip member can hold
DROP = {"layout": {"download-bookkeeping", "vcs", "hidden"},
        "standard": {"download-bookkeeping", "vcs", "hidden", "training-artifact", "other"},
        "strict": {"download-bookkeeping", "vcs", "hidden", "training-artifact", "other", "documentation"}}
PROBES = ["The capital of France is Paris, and the capital of Japan is",
          "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
          "In 1969, humans first walked on the Moon. The mission was called Apollo 11 and",
          "Zażółć gęślą jaźń — 東京 🙂 \t tabs  and   spaces\n\nnew paragraph"]


def write_safetensors(src: Path, dest: Path, level: str, job: ops.Job, base: float = 0.0, span: float = 1.0) -> dict:
    infos = st_layout.canonical_order(list(read_header(src).values()))
    _, header = st_layout.raw_header(src)
    meta = header.get("__metadata__")
    dropped = []
    if meta is not None and level != "layout":
        kept = {k: v for k, v in meta.items() if k in st_layout.STANDARD_METADATA and v in st_layout.STANDARD_METADATA[k]}
        dropped = sorted(set(meta) - set(kept))
        meta = kept or None
    if isinstance(meta, dict):
        meta = {k: meta[k] for k in sorted(meta)}
    raw = st_layout.canonical_header(infos, meta)
    total = sum(t.nbytes for t in infos) or 1
    done, changed = 0, []
    fix_nan, fix_zero = level != "layout", level == "strict"
    with src.open("rb") as f, dest.open("xb") as g:
        g.write(struct.pack("<Q", len(raw)) + raw)
        for t in infos:
            job.report(base + span * done / total, t.name)
            touched = False
            for chunk in values.iter_raw(f, t):
                if fix_nan and t.dtype in FLOAT_DTYPES:
                    new = values.canonicalize_bits(chunk, t.dtype, fix_nan, fix_zero)
                    if new is not None:
                        chunk, touched = new, True
                g.write(chunk)
            if touched:
                changed.append(t.name)
            done += t.nbytes
        g.flush()
        os.fsync(g.fileno())
    return {"dropped_metadata": dropped, "changed_tensors": changed}


def scrub_template(template: str) -> str:
    """Empty every Jinja comment, keeping the comment tag and its whitespace-control markers.

    The tag itself stays because removing it can change what renders: `-`/`+` markers, a trailing
    newline, and the `trim_blocks`/`lstrip_blocks` settings that transformers uses all act on the
    tag. What remains is the presence of an empty comment at a position, which `scan` reports.
    """
    def empty(m):
        body = m.group(0)[2:-2]
        left = body[:1] if body[:1] in ("-", "+") and len(body) > 1 else ""
        right = body[-1:] if body[-1:] in ("-", "+") and len(body) > 1 else ""
        if len(body) == 1 and body in "-+":
            left = body  # `{#-#}` is a left marker
        return "{#" + left + (" " + right if right else "") + "#}"
    return textfiles.JINJA_COMMENT.sub(empty, template)


def write_json(src: Path, dest: Path, level: str, role_config: bool) -> dict:
    data = src.read_bytes()
    try:
        obj, _ = textfiles.parse(data.decode("utf-8-sig"))
    except (ValueError, RecursionError):
        shutil.copyfile(src, dest)
        return {"copied_unparsed": True}
    obj = textfiles.plain(obj)
    dropped = []
    if isinstance(obj, dict) and role_config and level != "layout":
        dropped = sorted(k for k in obj if k in textfiles.NONFUNCTIONAL_KEYS)
        for k in dropped:
            del obj[k]
        if isinstance(obj.get("chat_template"), str):
            obj["chat_template"] = scrub_template(obj["chat_template"])
    dest.write_text(textfiles.canonical_json(obj), encoding="utf-8", newline="\n")
    return {"dropped_fields": dropped} if dropped else {}


def scrub(source: Path, out: Path, level: str, job: ops.Job) -> dict:
    if level not in LEVELS:
        raise ops.OperationError(f"level must be one of {', '.join(LEVELS)}")
    source, out = Path(source), Path(out)
    if out.exists() or out.is_symlink():
        raise ops.OperationError(f"{out} already exists; llmscan never overwrites a checkpoint")
    if not source.exists():
        raise ops.OperationError(f"{source}: no such file or directory")
    actions: dict[str, dict] = {}
    left_out: list[str] = []
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=out.parent, prefix=".llmscan-"))
    try:
        if source.is_file():
            build = work / out.name
            if source.name.lower().endswith(".gguf"):
                actions[source.name] = gguf_layout.rewrite(source, build, level, job.report)
            elif source.name.lower().endswith(".safetensors"):
                actions[source.name] = write_safetensors(source, build, level, job)
            else:
                raise ops.OperationError(f"{source}: scrub handles model directories, .safetensors and .gguf files")
            os.utime(build, (EPOCH, EPOCH))
            os.chmod(build, 0o644)
        else:
            build = work / "model"
            build.mkdir()
            files = [p for p in sorted(source.rglob("*")) if p.is_file()]
            rel = {p: p.relative_to(source).as_posix() for p in files}
            has_st = any(classify(r) == "weights" for r in rel.values())
            weights = [p for p in files if classify(rel[p]) == "weights"]
            total = sum(p.stat().st_size for p in weights) or 1
            done = 0
            for p in files:
                job.check()
                cls = classify(rel[p])
                if cls in DROP[level] or (cls == "pickle-weights" and has_st and level != "layout"):
                    left_out.append(rel[p])
                    continue
                dest = build / rel[p]
                dest.parent.mkdir(parents=True, exist_ok=True)
                if cls == "weights":
                    size = p.stat().st_size
                    if p.name.endswith(".gguf"):
                        act = gguf_layout.rewrite(p, dest, level)
                    else:
                        act = write_safetensors(p, dest, level, job, done / total, size / total)
                    done += size
                elif cls in ("model-json", "shard-index"):
                    act = write_json(p, dest, level, p.name not in ("vocab.json", "added_tokens.json", "tokenizer.json"))
                elif level != "layout" and p.name.endswith(".jinja"):
                    dest.write_text(scrub_template(p.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
                    act = {"comments_removed": True}
                else:
                    shutil.copyfile(p, dest)  # follows links: the copy is a regular file
                    act = {}
                if act:
                    actions[rel[p]] = act
            for p in sorted(build.rglob("*"), reverse=True):
                os.chmod(p, 0o755 if p.is_dir() else 0o644)
                os.utime(p, (EPOCH, EPOCH))
            os.chmod(build, 0o755)
            os.utime(build, (EPOCH, EPOCH))
        os.rename(build, out)
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None
    finally:
        shutil.rmtree(work, ignore_errors=True)
    record = {
        "llmscan": __version__, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": str(source.resolve()), "output": str(out.resolve()),
        "recipe": {"operation": "watermark.forensics.scrub", "level": level},
        "changed": sorted({t for a in actions.values() for t in a.get("changed_tensors", [])}),
        "actions": actions, "left_out": left_out,
        "source_sha256": file_hashes(source), "output_sha256": file_hashes(out),
    }
    # The manifest names the source, so it is written beside the output, never inside it.
    manifest = out.with_name(out.name + ".llmscan-patch.json")
    atomic.write_text(manifest, json.dumps(record, indent=2) + "\n")
    return {"output": str(out), "manifest": str(manifest), "level": level, "actions": actions, "left_out": left_out,
            "changed_tensors": record["changed"]}


# ---------------------------------------------------------------- verification

def _st_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*.safetensors") if p.is_file())


def _values_equal(a: bytes, b: bytes, dtype: str) -> tuple[bool, int]:
    """Numerically equal (NaN == NaN, -0 == +0)? Also the number of differing elements."""
    view = values.LAYOUT[dtype][0]
    x, y = np.frombuffer(a, view), np.frombuffer(b, view)
    diff = x != y
    n = int(diff.sum())
    if not n:
        return True, 0
    _, emask, mmask, smask, _ = values.LAYOUT[dtype]
    xd, yd = x[diff], y[diff]
    e, m, s = (np.array(v, dtype=view) for v in (emask, mmask, smask))
    both_nan = ((xd & e) == e) & ((xd & m) != 0) & ((yd & e) == e) & ((yd & m) != 0)
    both_zero = ((xd & ~s) == 0) & ((yd & ~s) == 0)
    return bool((both_nan | both_zero).all()), n


def compare_tensors(a: Path, b: Path, job: ops.Job) -> dict:
    """Tensor-by-tensor comparison of two safetensors checkpoints, independent of file layout."""
    ia, ib = {}, {}
    for f in _st_files(a):
        ia.update(read_header(f))
    for f in _st_files(b):
        ib.update(read_header(f))
    only_a, only_b = sorted(set(ia) - set(ib)), sorted(set(ib) - set(ia))
    meta_diff, byte_diff, value_diff = [], [], []
    names = sorted(set(ia) & set(ib))
    total = sum(ia[n].nbytes for n in names) or 1
    done = 0
    handles: dict = {}
    digest = hashlib.sha256()
    try:
        for n in names:
            job.report(done / total, n)
            ta, tb = ia[n], ib[n]
            done += ta.nbytes
            if (ta.dtype, ta.shape) != (tb.dtype, tb.shape):
                meta_diff.append(n)
                continue
            fa = handles.get(("a", ta.file)) or handles.setdefault(("a", ta.file), ta.file.open("rb"))
            fb = handles.get(("b", tb.file)) or handles.setdefault(("b", tb.file), tb.file.open("rb"))
            differs, numerically_equal = False, True
            digest.update(f"{n}:{ta.dtype}:{ta.shape}:".encode())
            for chunk_a, chunk_b in zip(values.iter_raw(fa, ta), values.iter_raw(fb, tb)):
                digest.update(chunk_a)
                if chunk_a != chunk_b:
                    differs = True
                    if ta.dtype in FLOAT_DTYPES:
                        numerically_equal &= _values_equal(chunk_a, chunk_b, ta.dtype)[0]
                    else:
                        numerically_equal = False
            if differs:
                (byte_diff if numerically_equal else value_diff).append(n)
    finally:
        for h in handles.values():
            h.close()
    return {"tensors": len(names), "bytes": total, "only_in_a": only_a, "only_in_b": only_b,
            "dtype_or_shape_differs": meta_diff, "bits_differ_values_equal": byte_diff, "values_differ": value_diff,
            "a_tensor_sha256": digest.hexdigest(),
            "identical": not (only_a or only_b or meta_diff or value_diff)}


def compare_json(a: Path, b: Path) -> dict:
    """Parsed-content comparison of the JSON files loaders read."""
    if a.is_file() or b.is_file():
        return {"files": 0, "differ": [], "identical": True}
    out, n = [], 0
    names = sorted({p.relative_to(a).as_posix() for p in a.rglob("*.json")} | {p.relative_to(b).as_posix() for p in b.rglob("*.json")})
    for rel in names:
        if classify(rel) not in ("model-json", "shard-index"):
            continue
        n += 1
        pa, pb = a / rel, b / rel
        if not (pa.is_file() and pb.is_file()):
            out.append({"file": rel, "difference": "present in only one"})
            continue
        try:
            oa = textfiles.plain(textfiles.parse(pa.read_bytes().decode("utf-8-sig"))[0])
            ob = textfiles.plain(textfiles.parse(pb.read_bytes().decode("utf-8-sig"))[0])
        except (ValueError, RecursionError):
            if pa.read_bytes() != pb.read_bytes():
                out.append({"file": rel, "difference": "unparsable and bytes differ"})
            continue
        if oa == ob:
            continue
        if isinstance(oa, dict) and isinstance(ob, dict):
            keys = sorted(k for k in set(oa) | set(ob) if oa.get(k, ...) != ob.get(k, ...))
            functional = [k for k in keys if k not in textfiles.NONFUNCTIONAL_KEYS]
            if functional == ["chat_template"] and isinstance(oa.get("chat_template"), str) and isinstance(ob.get("chat_template"), str) \
                    and scrub_template(oa["chat_template"]) == scrub_template(ob["chat_template"]):
                out.append({"file": rel, "difference": "chat template comments only", "functional": False})
            else:
                out.append({"file": rel, "difference": f"keys {keys[:10]}", "functional": bool(functional)})
        else:
            out.append({"file": rel, "difference": "content differs", "functional": True})
    return {"files": n, "differ": out, "identical": not any(d.get("functional", True) for d in out)}


def compare_runtime(a: Path, b: Path, job: ops.Job, prompts: list[str] | None = None) -> dict:
    """Load both directories and compare token ids, the rendered chat prompt and log-probabilities."""
    from llmscan import runtime
    from llmscan import runtime as _runtime
    torch = _runtime._torch()

    prompts = prompts or PROBES
    rows = []
    worst = 0.0
    tokens_equal = template_equal = True
    results = []
    for i, path in enumerate((a, b)):
        job.report(i / 2, f"loading {path.name}")
        torch.manual_seed(0)
        m = runtime.load(path, device="cpu")
        ids = [m.tokenizer(p).input_ids for p in prompts]
        chat = None
        if getattr(m.tokenizer, "chat_template", None):
            chat = m.tokenizer.apply_chat_template([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hello?"}],
                                                   add_generation_prompt=True, tokenize=False)
        logits = []
        for p in prompts:
            with torch.no_grad():
                logits.append(m.model(m.encode(p)).logits[0].float().cpu().numpy())
        gen = m.generate(prompts[0], max_new_tokens=16)
        results.append((ids, chat, logits, gen))
        del m
    (ia, ca, la, ga), (ib, cb, lb, gb) = results
    tokens_equal = ia == ib
    template_equal = ca == cb
    for p, x, y in zip(prompts, la, lb):
        d = float(np.max(np.abs(x - y))) if x.shape == y.shape else float("inf")
        worst = max(worst, d)
        rows.append({"prompt": p[:40], "tokens": int(x.shape[0]), "max_abs_logit_difference": d,
                     "bit_identical": bool(x.shape == y.shape and np.array_equal(x.view(np.uint32), y.view(np.uint32)))})
    return {"prompts": rows, "max_abs_logit_difference": worst, "token_ids_equal": tokens_equal,
            "chat_prompt_equal": template_equal, "greedy_continuation_equal": ga == gb, "greedy_continuation": ga,
            "identical": tokens_equal and template_equal and ga == gb and all(r["bit_identical"] for r in rows)}


def compare_gguf(a: Path, b: Path) -> dict:
    ta, tb = gguf_layout.tensor_digests(a), gguf_layout.tensor_digests(b)
    ka, kb = gguf_layout.kv_digests(a), gguf_layout.kv_digests(b)
    tensor_diff = sorted(n for n in set(ta) | set(tb) if ta.get(n) != tb.get(n))
    changed = sorted(k for k in set(ka) & set(kb) if ka[k] != kb[k])
    missing = sorted(set(ka) ^ set(kb))
    functional_missing = [k for k in missing if not gguf_layout.droppable(k) and k.startswith(gguf_layout.KNOWN_NAMESPACES + tuple(
        f"{v}." for v in [next((kv.value for kv in gguf_layout.parse(a).kvs if kv.key == "general.architecture"), "")] if v))]
    return {"tensors": len(ta), "tensors_differ": tensor_diff, "fields_changed": changed, "fields_in_only_one": missing,
            "functional_fields_in_only_one": functional_missing,
            "identical": not (tensor_diff or changed or functional_missing)}


def compare_gguf_runtime(a: Path, b: Path, prompts: list[str] | None = None) -> dict:
    """Next-token logits from llama.cpp for both files (needs the optional llama-cpp-python package)."""
    from llama_cpp import Llama

    out = []
    for path in (a, b):
        llm = Llama(model_path=str(path), n_ctx=256, logits_all=True, verbose=False, n_threads=4, seed=0)
        rows = []
        for p in (prompts or PROBES[:2]):
            llm.reset()
            toks = llm.tokenize(p.encode("utf-8"))
            llm.eval(toks)
            rows.append((toks, np.array(llm.scores[:len(toks)], dtype=np.float32).copy()))
        out.append(rows)
        del llm
    worst = 0.0
    same_tokens = True
    for (ta, la), (tb, lb) in zip(*out):
        same_tokens &= ta == tb
        worst = max(worst, float(np.max(np.abs(la - lb))) if la.shape == lb.shape else float("inf"))
    return {"max_abs_logit_difference": worst, "token_ids_equal": same_tokens, "identical": same_tokens and worst == 0.0}


def verify(a: Path, b: Path, job: ops.Job, run: str = "auto") -> dict:
    a, b = Path(a), Path(b)
    try:
        if a.name.lower().endswith(".gguf") and b.name.lower().endswith(".gguf"):
            out = {"format": "gguf", "tensors": compare_gguf(a, b)}
            if run != "no":
                try:
                    out["runtime"] = compare_gguf_runtime(a, b)
                except ImportError:
                    if run == "yes":
                        raise ops.OperationError("comparing GGUF outputs needs the llama-cpp-python package") from None
                    out["runtime"] = {"skipped": "llama-cpp-python is not installed"}
        else:
            out = {"format": "safetensors", "tensors": compare_tensors(a, b, job), "json": compare_json(a, b)}
            if run != "no" and a.is_dir() and b.is_dir():
                try:
                    out["runtime"] = compare_runtime(a, b, job)
                except ImportError as e:
                    if run == "yes":
                        raise ops.OperationError(str(e)) from None
                    out["runtime"] = {"skipped": str(e)}
            elif run == "yes":
                raise ops.OperationError("comparing outputs needs two model directories")
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None
    parts = [v for v in out.values() if isinstance(v, dict) and "identical" in v]
    out["functionally_identical"] = all(p["identical"] for p in parts)
    out["proof"] = ("stored values equal tensor by tensor"
                    + ("; loaded models give bit-identical logits" if out.get("runtime", {}).get("identical") else
                       "; outputs were not compared" if "identical" not in out.get("runtime", {}) else "; outputs differ"))
    return out
