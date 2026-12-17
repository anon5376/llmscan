"""Channels in the text files beside the weights: JSON configuration, tokenizer files and the
chat template. Layout (key order, whitespace, escapes, number spelling, duplicate keys) is free;
some fields are non-functional; some strings are free because nothing ever emits them.

Peak memory: one parsed JSON file (tokenizer.json is the largest, tens of MiB).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from llmscan.watermark.forensics.common import (ANOMALOUS, CANONICAL, INVISIBLE, VARIABLE, Finding, entropy_bits,
                                                 identifiers, log2_factorial)

# keys that record provenance and are not read when the model runs
NONFUNCTIONAL_KEYS = {"_name_or_path", "_commit_hash", "transformers_version", "_from_model_config", "name_or_path", "special_tokens_map_file",
                      "tokenizer_file", "_diffusers_version", "unsloth_version", "mergekit_version", "_attn_implementation_autoset"}
MAX_JSON_BYTES = 256 << 20


class _Dup(dict):
    pass


def _pairs(pairs):
    d = _Dup()
    d.dups = 0
    for k, v in pairs:
        if k in d:
            d.dups += 1
        d[k] = v
    return d


def parse(text: str):
    """Parsed JSON plus the number of duplicate keys anywhere in it (the last one wins on load)."""
    obj = json.loads(text, object_pairs_hook=_pairs)
    dups = 0
    stack = [obj]
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            dups += getattr(x, "dups", 0)
            stack.extend(x.values())
        elif isinstance(x, list):
            stack.extend(x)
    return obj, dups


def sort_keys(obj):
    """Recursively sorted copy. Maps whose values are all distinct integers (vocabularies) sort by value."""
    if isinstance(obj, dict):
        vals = list(obj.values())
        if vals and all(isinstance(v, int) and not isinstance(v, bool) for v in vals) and len(set(vals)) == len(vals):
            return {k: obj[k] for k in sorted(obj, key=lambda k: (obj[k], k))}
        return {k: sort_keys(obj[k]) for k in sorted(obj)}
    if isinstance(obj, list):
        return [sort_keys(x) for x in obj]
    return obj


def canonical_json(obj) -> str:
    """The canonical text of a JSON document: sorted keys, two-space indent, UTF-8, one trailing newline."""
    return json.dumps(sort_keys(obj), indent=2, ensure_ascii=False) + "\n"


def plain(obj):
    if isinstance(obj, dict):
        return {k: plain(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [plain(x) for x in obj]
    return obj


def key_order_bits(obj) -> tuple[float, int]:
    """(bits available in key order, number of maps whose keys are not sorted)."""
    bits, unsorted = 0.0, 0
    stack = [obj]
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            if len(x) > 1:
                bits += log2_factorial(len(x))
                keys = list(x)
                canon = list(sort_keys({k: (x[k] if isinstance(x[k], int) and not isinstance(x[k], bool) else 0) for k in keys})) \
                    if all(isinstance(v, int) and not isinstance(v, bool) for v in x.values()) else sorted(keys)
                unsorted += keys != canon
            stack.extend(x.values())
        elif isinstance(x, list):
            stack.extend(x)
    return bits, unsorted


def _strings(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield path, k
            yield from _strings(v, f"{path}.{k}" if path else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:2000]):
            yield from _strings(v, f"{path}[{i}]")
    elif isinstance(obj, str):
        yield path, obj


def _floats(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _floats(v, f"{path}.{k}" if path else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:2000]):
            yield from _floats(v, f"{path}[{i}]")
    elif isinstance(obj, float):
        yield path, obj


JINJA_COMMENT = re.compile(r"\{#.*?#\}", re.S)


def scan_template(template: str, where: str) -> list[Finding]:
    out = []
    comments = JINJA_COMMENT.findall(template)
    inv = len(INVISIBLE.findall(template))
    trailing = len(re.findall(r"[ \t]+\n", template))
    if comments:
        out.append(Finding("chat_template.comments", where, VARIABLE, None,
                           f"{len(comments)} Jinja comments ({sum(map(len, comments))} characters) that never reach the prompt"))
    if inv:
        out.append(Finding("chat_template.invisible_characters", where, ANOMALOUS, inv * 1.0,
                           f"{inv} zero-width or format characters in the template; these reach the prompt, so they also change behaviour",
                           "kept"))
    tags = len(re.findall(r"\{%|\{\{", template))
    out.append(Finding("chat_template.tag_whitespace", where, VARIABLE if trailing else CANONICAL, float(2 * tags),
                       f"{tags} template tags; whitespace inside tags and between adjacent control tags is free"
                       + (f"; {trailing} lines end in spaces" if trailing else ""),
                       "kept (reported; template text is copied unchanged unless a renderer proves equivalence)"))
    return out


def scan_json(path: Path, where: str, role: str) -> list[Finding]:
    """`role`: 'config' (check strings and fields), 'vocab' (layout only) or 'tokenizer' (layout, added tokens)."""
    out: list[Finding] = []
    size = path.stat().st_size
    if size > MAX_JSON_BYTES:
        return [Finding("json.unread", where, VARIABLE, None, f"{size} bytes: too large to parse here; not inspected", "kept")]
    data = path.read_bytes()
    if data.startswith(b"\xef\xbb\xbf"):
        out.append(Finding("json.byte_order_mark", where, VARIABLE, 1, "file starts with a UTF-8 byte order mark"))
        data = data[3:]
    try:
        text = data.decode("utf-8")
        obj, dups = parse(text)
    except (ValueError, RecursionError) as e:
        return out + [Finding("json.invalid", where, ANOMALOUS, None, f"not valid UTF-8 JSON ({e}); loaders will reject or ignore it", "kept")]
    canon = canonical_json(obj)
    bits, unsorted = key_order_bits(obj)
    if dups:
        out.append(Finding("json.duplicate_keys", where, ANOMALOUS, None,
                           f"{dups} duplicate keys: loaders keep the last value, the earlier ones are unread"))
    if text == canon:
        out.append(Finding("json.layout", where, CANONICAL, bits, "text equals the canonical serialization (sorted keys, 2-space indent)", "n/a"))
    else:
        same_order = json.dumps(plain(obj), indent=2, ensure_ascii=False)
        compact = json.dumps(plain(obj), separators=(",", ":"), ensure_ascii=False)
        ascii_variants = (json.dumps(plain(obj), indent=2), json.dumps(plain(obj), separators=(",", ":")), json.dumps(plain(obj)),
                          json.dumps(plain(obj), ensure_ascii=False), json.dumps(plain(obj), indent=4), json.dumps(plain(obj), indent=4, ensure_ascii=False),
                          json.dumps(plain(obj), indent=1), json.dumps(plain(obj), indent=1, ensure_ascii=False))
        body = text.rstrip("\n")
        standard_ws = body in (same_order, compact) or body in ascii_variants
        trailing_ws = len(re.findall(r"[ \t]+(\r?\n|$)", text))
        crlf = text.count("\r\n")
        out.append(Finding(
            "json.key_order", where, VARIABLE if unsorted else CANONICAL, bits,
            f"{unsorted} maps have keys in a non-sorted order" if unsorted else "all maps have sorted keys"))
        detail = "whitespace matches a standard serializer" if standard_ws else \
            "whitespace, escapes or number spellings match no standard serializer of this content"
        if trailing_ws:
            detail += f"; {trailing_ws} lines end in spaces or tabs"
        if crlf:
            detail += f"; {crlf} CRLF line endings"
        state = VARIABLE if standard_ws and not trailing_ws else (ANOMALOUS if trailing_ws > 3 else VARIABLE)
        out.append(Finding("json.whitespace", where, state, None, detail))
    if role == "vocab":
        return out
    if role == "tokenizer":
        added = obj.get("added_tokens") if isinstance(obj, dict) else None
        if isinstance(added, list) and added:
            out.append(Finding("tokenizer.added_tokens", where, VARIABLE, None,
                               f"{len(added)} added tokens; the text of any token the model never emits or receives is free", "kept"))
        return out
    # configuration-like files: fields and strings
    if isinstance(obj, dict):
        present = sorted(k for k in obj if k in NONFUNCTIONAL_KEYS)
        if present:
            shown = {k: obj[k] for k in present}
            out.append(Finding("json.provenance_fields", where, VARIABLE, None,
                               f"fields that record provenance and are not read at run time: {json.dumps(shown)[:300]}"))
        for key in ("added_tokens_decoder",):
            if isinstance(obj.get(key), dict):
                out.append(Finding("tokenizer.added_tokens", where, VARIABLE, None,
                                   f"{len(obj[key])} added tokens; the text of any token the model never emits or receives is free", "kept"))
        tmpl = obj.get("chat_template")
        if isinstance(tmpl, str):
            out.extend(scan_template(tmpl, where + ":chat_template"))
    hits = []
    for p, s in _strings(obj):
        if p.endswith("chat_template") or p.startswith("added_tokens_decoder"):
            continue
        for kind, excerpt in identifiers(s):
            hits.append(f"{p or '<key>'}: {kind} {excerpt!r}")
    if hits:
        out.append(Finding("json.identifier_strings", where, ANOMALOUS if any("invisible" in h for h in hits) else VARIABLE,
                           None, f"{len(hits)} identifier-shaped strings: " + "; ".join(hits[:5]),
                           "removed only when in a provenance field; otherwise kept and reported"))
    odd = [(p, v) for p, v in _floats(obj) if v == v and abs(v) not in (float("inf"),) and len(repr(v).replace("-", "").replace(".", "").lstrip("0").split("e")[0]) > 7]
    if odd:
        out.append(Finding("json.float_digits", where, VARIABLE, len(odd) * 30.0,
                           f"{len(odd)} numbers with more than 7 significant digits (low digits of a sampling or epsilon value are nearly free): "
                           + ", ".join(f"{p}={v!r}" for p, v in odd[:4]), "kept"))
    return out


def scan_text(path: Path, where: str) -> list[Finding]:
    out = []
    if path.stat().st_size > MAX_JSON_BYTES:
        return out
    data = path.read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return out
    if where.endswith(".jinja"):
        out.extend(scan_template(text, where))
    ids = identifiers(text) if not where.endswith(("merges.txt", "vocab.txt")) else []
    if ids:
        out.append(Finding("text.identifier_strings", where, VARIABLE, None,
                           f"{len(ids)} identifier-shaped strings, e.g. {ids[:3]}"))
    trailing = len(re.findall(r"[ \t]+\r?\n", text))
    if trailing and where.endswith((".md", ".txt", ".jinja")) and not where.endswith(("merges.txt", "vocab.txt")):
        out.append(Finding("text.trailing_whitespace", where, VARIABLE, float(trailing),
                           f"{trailing} lines end in spaces or tabs (about {entropy_bits(text[:0]) + trailing:.0f} free bits)"))
    return out
