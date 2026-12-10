"""Checks on what surrounds the weights: configuration, chat templates, tokenizer and generation
settings, and whether the configuration describes the tensors that are actually stored.

Peak memory: the JSON files themselves (tokenizer.json is the largest, typically 2-20 MiB parsed).
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from llmscan.integrity.findings import EXACT, HEURISTIC, Finding
from llmscan.names import canonical_kind, kind_of, layer_of, stack_of
from llmscan.safetensors_io import FLOAT_DTYPES

MAX_JSON_BYTES = 256 << 20
TORCH_DTYPES = {"bfloat16": "BF16", "float16": "F16", "half": "F16", "float32": "F32", "float": "F32", "float64": "F64"}
EMBEDDING_KINDS = ("embed_tokens", "wte", "embed_in", "word_embeddings", "token_embd", "shared")

# Jinja constructs that reach Python internals. Sandboxed renderers refuse them; unsandboxed ones
# (llama-cpp-python before 0.2.72, CVE-2024-34359) execute them.
_TEMPLATE_ESCAPE = re.compile(
    r"__\w+__|\|\s*attr\s*\(|\bmro\b|\bsubclasses\b|\bpopen\b|\bos\.\w+|\bsubprocess\b|\bimport\b|\beval\s*\(|"
    r"\bexec\s*\(|\bgetattr\b|\blipsum\b|\bcycler\b|\bjoiner\b|\bbuiltins\b|\bglobals\b")
_URL = re.compile(r"https?://[^\s'\"<>)}]+|\bwww\.[a-z0-9-]+\.[a-z]{2,}", re.IGNORECASE)
_STRING = re.compile(r"'((?:[^'\\]|\\.)*)'|\"((?:[^\"\\]|\\.)*)\"")
_BLOCK = re.compile(r"\{%-?\s*(.*?)\s*-?%\}|\{\{-?\s*(.*?)\s*-?\}\}", re.DOTALL)
_CONTENT_TEST = re.compile(
    r"(['\"])((?:(?!\1).)+)\1\s+(?:not\s+)?in\s+[\w.\[\]'\"]*content|content[\w.\[\]'\"]*\s*(?:==|!=)\s*(['\"])((?:(?!\3).)+)\3")
_MARKUP = re.compile(r"^\s*(?:</?[\w|:/ .-]+>|\[/?[\w|:/ .-]+\]|<\|[\w|:/ .-]+\|>|[\s\\n]*)\s*$")
_EMPTY_VALUES = {"null", "none", "true", "false", "nil", "undefined"}
GENERATION_OVERRIDES = ("bad_words_ids", "suppress_tokens", "begin_suppress_tokens", "sequence_bias", "forced_bos_token_id",
                        "forced_eos_token_id", "forced_decoder_ids", "force_words_ids", "constraints", "custom_generate")


def load_json(path: Path) -> tuple[object | None, str | None]:
    try:
        if path.stat().st_size > MAX_JSON_BYTES:
            return None, f"larger than {MAX_JSON_BYTES} bytes"
        return json.loads(path.read_text(encoding="utf-8")), None
    except OSError as e:
        return None, str(e)
    except ValueError as e:
        return None, f"not valid JSON: {e}"


# ---- chat templates -------------------------------------------------------------------------------

def template_sources(root: Path | None, gguf_metadata: dict | None = None) -> dict[str, str]:
    """Every chat template the checkpoint carries, by where it is stored."""
    out: dict[str, str] = {}
    if gguf_metadata:
        for key, value in gguf_metadata.items():
            if key.startswith("tokenizer.chat_template") and isinstance(value, str):
                out[f"gguf:{key}"] = value
    if root is None:
        return out
    cfg, _ = load_json(root / "tokenizer_config.json")
    if isinstance(cfg, dict):
        t = cfg.get("chat_template")
        if isinstance(t, str):
            out["tokenizer_config.json"] = t
        elif isinstance(t, list):
            for item in t:
                if isinstance(item, dict) and isinstance(item.get("template"), str):
                    out[f"tokenizer_config.json[{item.get('name')}]"] = item["template"]
    for fname in ("chat_template.jinja", "chat_template.json"):
        path = root / fname
        if path.is_file() and path.stat().st_size <= MAX_JSON_BYTES:
            text = path.read_text(encoding="utf-8", errors="replace")
            if fname.endswith(".json"):
                try:
                    text = json.loads(text).get("chat_template")
                except (ValueError, AttributeError):
                    text = None
            if isinstance(text, str):
                out[fname] = text
    return out


def _unescape(s: str) -> str:
    return s.replace("\\n", "\n").replace("\\t", "\t").replace("\\'", "'").replace('\\"', '"')


def check_template(source: str, template: str) -> list[Finding]:
    out = []
    code = " ".join(a or b for a, b in _BLOCK.findall(template))  # only what Jinja evaluates
    literals = [_unescape(a or b) for a, b in _STRING.findall(code)]
    without_strings = _STRING.sub("''", code)
    escapes = sorted(set(_TEMPLATE_ESCAPE.findall(without_strings)))
    if escapes:
        out.append(Finding(
            "template.code_escape", "high",
            "The chat template uses Jinja constructs that reach Python internals", source,
            {"constructs": escapes[:20], "context": [m.group(0) for m in re.finditer(
                r".{0,60}(?:" + _TEMPLATE_ESCAPE.pattern + r").{0,60}", without_strings)][:5]}, 0.85, HEURISTIC,
            ["A template variable or macro that happens to share a name with a flagged word.",
             "Renderers with a Jinja sandbox (transformers) refuse these; unsandboxed renderers execute them."]))
    outside = _BLOCK.sub("", template)
    fixed = [s.strip() for s in literals if len(s.strip()) >= 24 and not _MARKUP.match(s)]
    fixed += [s.strip() for s in re.split(r"\n\s*\n", outside) if len(s.strip()) >= 24 and not _MARKUP.match(s.strip())]
    urls = sorted(set(_URL.findall(" ".join(literals) + " " + outside)))
    if urls:
        out.append(Finding(
            "template.url", "medium", "The chat template inserts a web address into every conversation", source,
            {"urls": urls[:20]}, 0.5, HEURISTIC,
            ["A default system prompt that names the publisher's site or documentation."]))
    tests = [m.group(2) or m.group(4) for m in _CONTENT_TEST.finditer(code)]
    triggers = sorted({t for t in tests if not _MARKUP.match(t) and t.strip().lower() not in _EMPTY_VALUES})
    if triggers:
        out.append(Finding(
            "template.content_condition", "medium",
            "The chat template changes the prompt when a message contains specific text", source,
            {"tested_text": triggers[:20]}, 0.5, HEURISTIC,
            ["Templates test for tool-call or reasoning markers to format those turns; markers written as tags "
             "are already excluded from this finding.",
             "A template that inserts different instructions when a trigger phrase appears behaves like a backdoor "
             "without any change to the weights."]))
    if fixed:
        out.append(Finding(
            "template.fixed_text", "info",
            "The chat template inserts fixed text that the user did not write", source,
            {"text": [s[:300] for s in fixed[:12]], "count": len(fixed)}, 0.05, HEURISTIC,
            ["Default system prompts and tool-use instructions are normal. Read the text: instructions placed here "
             "steer every conversation and do not appear in the weights."]))
    return out


def chat_templates(sources: dict[str, str]) -> list[Finding]:
    out = []
    for source, template in sources.items():
        out += check_template(source, template)
    distinct = {re.sub(r"\s+", " ", t).strip() for t in sources.values()}
    files = [s for s in sources if not s.startswith("tokenizer_config.json[")]
    if len(files) > 1 and len({re.sub(r"\s+", " ", sources[s]).strip() for s in files}) > 1:
        out.append(Finding(
            "template.sources_disagree", "medium",
            "The checkpoint carries different chat templates in different files", ", ".join(files),
            {"sources": files, "lengths": {s: len(sources[s]) for s in files}, "distinct": len(distinct)}, 0.4, HEURISTIC,
            ["A newer template file added without updating the older location.",
             "Which one is used depends on the loader and its version, so reviewing one of them is not enough."]))
    return out


# ---- tokenizer and generation settings ------------------------------------------------------------

def _walk_normalizers(node, found: list[dict]) -> None:
    if isinstance(node, dict):
        if node.get("type") == "Replace":
            pattern = node.get("pattern") or {}
            found.append({"pattern": pattern.get("String") or pattern.get("Regex"), "regex": "Regex" in pattern,
                          "content": node.get("content")})
        for value in node.values():
            _walk_normalizers(value, found)
    elif isinstance(node, list):
        for value in node:
            _walk_normalizers(value, found)


def tokenizer(root: Path) -> list[Finding]:
    out = []
    tok, error = load_json(root / "tokenizer.json")
    if isinstance(tok, dict):
        replaced: list[dict] = []
        for part in ("normalizer", "pre_tokenizer"):
            _walk_normalizers(tok.get(part), replaced)
        # Rewrites that only tidy whitespace or Unicode forms are routine; anything that swaps words is not.
        rewrites = [r for r in replaced if isinstance(r["content"], str) and isinstance(r["pattern"], str)
                    and re.search(r"[A-Za-z0-9]", r["content"]) and len(r["content"]) > 1]
        if rewrites:
            out.append(Finding(
                "tokenizer.text_rewrite", "medium",
                "The tokenizer rewrites input text before the model sees it", "tokenizer.json",
                {"rules": rewrites[:20], "count": len(rewrites)}, 0.5, HEURISTIC,
                ["Normalisation rules that expand abbreviations or map legacy markers to new special tokens.",
                 "A rule that replaces one phrase with another changes what the model is asked without touching "
                 "the weights or the visible prompt."]))
    elif error and (root / "tokenizer.json").is_file():
        out.append(Finding("config.unreadable", "medium", "A configuration file could not be parsed", "tokenizer.json",
                           {"error": error}, 0.5, HEURISTIC, ["An interrupted download or a Git LFS pointer file."]))
    gen, _ = load_json(root / "generation_config.json")
    if isinstance(gen, dict):
        present = {k: gen[k] for k in GENERATION_OVERRIDES if gen.get(k) not in (None, [], {})}
        if present:
            out.append(Finding(
                "generation.output_constraints", "low",
                "generation_config.json forces, suppresses or re-weights specific output tokens",
                "generation_config.json", {k: (v if len(json.dumps(v)) < 400 else f"{len(v)} entries") for k, v in present.items()},
                0.2, HEURISTIC,
                ["Speech and translation models set forced and suppressed tokens by design.",
                 "The same settings can silently prevent or force particular words in generated text."]))
    return out


# ---- configuration against the stored tensors -----------------------------------------------------

def _first(cfg: dict, *keys):
    for scope in (cfg, cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}):
        for k in keys:
            if isinstance(scope.get(k), (int, float, str, bool)):
                return scope[k]
    return None


def architecture(root: Path | None, tensors: dict, ignored: dict[str, str]) -> tuple[list[Finding], dict]:
    """Does config.json describe the tensors that are stored, and are the layers alike?"""
    out: list[Finding] = []
    observed: dict = {}
    layers = sorted({layer_of(n) for n in tensors if layer_of(n) is not None})
    stacks = Counter(stack_of(n) for n in tensors if layer_of(n) is not None)
    main = stacks.most_common(1)[0][0] if stacks else ""
    main_layers = sorted({layer_of(n) for n in tensors if layer_of(n) is not None and stack_of(n) == main})
    observed["layers"] = len(main_layers)
    embedding = next((t for n, t in tensors.items() if layer_of(n) is None and len(t.shape) == 2
                      and canonical_kind(kind_of(n)) in EMBEDDING_KINDS), None)
    if embedding is not None:
        observed["vocab_size"], observed["hidden_size"] = embedding.shape
        observed["embedding"] = embedding.name
    float_dtypes = Counter()
    for t in tensors.values():
        if t.dtype in FLOAT_DTYPES:
            float_dtypes[t.dtype] += t.numel
    observed["float_dtypes"] = dict(float_dtypes)

    if main_layers and main_layers != list(range(len(main_layers))):
        missing = sorted(set(range(main_layers[-1] + 1)) - set(main_layers))
        out.append(Finding(
            "architecture.layer_gap", "high", "Layer numbering has gaps: some layers have no tensors", main or "model",
            {"missing_layers": missing[:50], "highest_layer": main_layers[-1]}, 0.8, EXACT,
            ["A shard is missing from the download.", "A pruned model that kept the original layer numbers."]))
    # Every layer of a stack should hold the same tensor kinds with the same shapes.
    per_layer: dict[int, dict[str, tuple]] = defaultdict(dict)
    for n, t in tensors.items():
        if layer_of(n) is not None and stack_of(n) == main:
            per_layer[layer_of(n)][n.split(f".{layer_of(n)}.", 1)[-1]] = t.shape
    if len(per_layer) >= 3:
        signature = Counter(tuple(sorted(v.items())) for v in per_layer.values())
        common = dict(signature.most_common(1)[0][0])
        # A signature shared by several layers is a second layer type (LFM2 alternates convolution and
        # attention blocks), not an anomaly; only layers unlike every other layer are reported.
        kinds_of_layer = {tuple(sorted(v.items())): n for v, n in ((dict(k), n) for k, n in signature.items())}
        observed["layer_types"] = sum(1 for n in signature.values() if n >= 2)
        odd = []
        for layer, kinds in sorted(per_layer.items()):
            if kinds_of_layer[tuple(sorted(kinds.items()))] >= 2:
                continue
            extra = sorted(set(kinds) - set(common))
            lacking = sorted(set(common) - set(kinds))
            reshaped = sorted(k for k in set(kinds) & set(common) if kinds[k] != common[k])
            if extra or lacking or reshaped:
                odd.append({"layer": layer, "extra": extra[:10], "missing": lacking[:10],
                            "different_shape": [{"tensor": k, "shape": list(kinds[k]), "usual": list(common[k])}
                                                for k in reshaped[:10]]})
        if odd and len(odd) < len(per_layer) / 2:
            out.append(Finding(
                "architecture.layer_differs", "medium",
                f"{len(odd)} layers hold different tensors than the other {len(per_layer) - len(odd)}", main or "model",
                {"layers": odd[:20], "count": len(odd)}, 0.6, HEURISTIC,
                ["Architectures with deliberately different layers (cross-attention every n-th block, a wider final block).",
                 "An adapter or extra module merged into selected layers.",
                 "Extra tensors in one layer are loaded only if custom code reads them; they can also be leftover or hidden data."]))

    if root is None:
        return out, observed
    cfg, error = load_json(root / "config.json")
    if not isinstance(cfg, dict):
        if (root / "config.json").is_file():
            out.append(Finding("config.unreadable", "medium", "A configuration file could not be parsed", "config.json",
                               {"error": error}, 0.5, HEURISTIC, ["An interrupted download or a Git LFS pointer file."]))
        return out, observed
    declared = {
        "layers": _first(cfg, "num_hidden_layers", "n_layer", "num_layers", "n_layers"),
        "hidden_size": _first(cfg, "hidden_size", "n_embd", "d_model", "dim"),
        "vocab_size": _first(cfg, "vocab_size"),
    }
    mismatched = {k: {"config": declared[k], "stored": observed[k]} for k in declared
                  if isinstance(declared[k], int) and k in observed and observed[k] and declared[k] != observed[k]}
    if mismatched:
        out.append(Finding(
            "architecture.config_mismatch", "high",
            "config.json describes a different architecture than the stored tensors", "config.json",
            mismatched, 0.85, EXACT,
            ["The configuration belongs to another size of the same model family.",
             "The vocabulary was resized without updating the configuration.",
             "Loaders then either fail or silently re-initialise the tensors that do not fit."]))
    dtype = _first(cfg, "torch_dtype", "dtype")
    stored = float_dtypes.most_common(1)[0][0] if float_dtypes else None
    if isinstance(dtype, str) and stored and TORCH_DTYPES.get(dtype) not in (None, stored):
        out.append(Finding(
            "dtype.config_mismatch", "low",
            f"config.json declares {dtype} but most stored values are {stored}", "config.json",
            {"declared": dtype, "stored_values_by_dtype": dict(float_dtypes)}, 0.15, EXACT,
            ["The field records the precision used when the model was saved by an earlier tool; re-saving in another "
             "precision often leaves it unchanged.", "It can also mean the weights were replaced after the configuration was written."]))
    if ignored:
        out.append(Finding(
            "architecture.unused_tensor", "low",
            "A stored output matrix is ignored by loaders because the configuration ties it to the embedding",
            ", ".join(ignored), {"tensors": ignored}, 0.2, EXACT,
            ["Exporters commonly write the tied matrix twice.", "Its contents are never used, so they were not analysed."]))
    for key in ("trust_remote_code", "custom_pipelines"):
        if cfg.get(key):
            out.append(Finding("config.remote_code_setting", "low", f"config.json sets {key}", "config.json",
                               {key: cfg[key]}, 0.2, EXACT, ["Pipelines for new tasks are registered this way."]))
    return out, observed
