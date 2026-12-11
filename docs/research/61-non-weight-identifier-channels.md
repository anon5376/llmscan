# 61. Identifier channels outside the weight values: census, scanner and scrub

Status: Preliminary (one author session; not yet reproduced by another session).
Pre-registration: H1, H2, H3 in [60](60-preregistration-team-c.md). Code:
`src/llmscan/watermark/forensics/`. Ops: `watermark.forensics.scan`, `.diff`, `.scrub`,
`.verify`, `.plant`.

## Question

Which parts of a distributed checkpoint can carry a per-download identifier without changing any
weight value, how many bits does each hold, can a recipient see them, and can a canonical copy
be written that provably computes the same function?

## Background

- **Established**: the safetensors file is an 8-byte length, a JSON header and the tensor bytes;
  the header may carry a free-form string map `__metadata__`, and the reference writer pads the
  header with spaces to an 8-byte boundary and stores tensors by dtype (larger alignment first), then name
  (safetensors README and `safetensors/src/tensor.rs`).
- **Established**: GGUF stores typed key/value metadata, tensor records, and tensor data at
  offsets aligned to `general.alignment` (default 32); the bytes between are padding
  (`ggml/docs/gguf.md`).
- **Established**: IEEE 754 leaves the payload and sign of a NaN, and the sign of zero, free
  without changing arithmetic comparisons; `-0.0 == 0.0`.
- **Established**: PyTorch zip checkpoints contain a per-save `.data/serialization_id`
  (`torch/serialization.py`, `caffe2/serialize/inline_container.cc`).
- **Established**: format-level steganography in model files is known (e.g. hiding payloads in
  low-order weight bits: Wang et al., "EvilModel", 2021; Gilkarov and Dubin, "Steganalysis of AI
  models LSB attacks", IEEE TIFS 2024). These concern weight bits; a systematic census of the
  *container* channels of safetensors and GGUF as per-recipient identifiers was not found.
  **Speculation** on novelty: literature was recalled, not systematically searched.

## Method

`scan` walks a file or directory with bounded memory (one header or JSON document plus 8 MiB of
tensor bytes) and emits one finding per channel with a state:

- `canonical`: the form the reference writer produces; carries nothing.
- `variable`: differs between ordinary files for ordinary reasons; could carry an identifier;
  one copy cannot tell.
- `anomalous`: a form no mainstream writer produces (non-space header padding, non-zero GGUF
  padding, trailing bytes, non-default NaN payloads, a stored head that differs from the
  embedding it is tied to, invisible Unicode characters, hidden files).

A lone copy gets `watermark-evidence` only for anomalous findings; variable channels give
`insufficient-evidence`. `diff` compares two or more copies channel by channel and tensor by
tensor; a difference in a channel that should be equal across downloads of one release is the
strong evidence. `scrub` writes a canonical copy; `verify` compares tensors (names, dtypes,
shapes, values; NaN equals NaN, -0 equals +0), the parsed JSON a loader reads, and, when the
runtime is installed, token ids, the rendered chat prompt, logits and a greedy continuation.
`plant` is the research fixture that writes an identifier into one named channel.

## Commands

CPU only (no GPU), torch 2.15.0+cpu, transformers 5.27.0, llama-cpp-python 0.3.38.

Models (snapshot directories of the Hugging Face cache):

| Model | Revision |
|---|---|
| HuggingFaceTB/SmolLM2-135M-Instruct | `12fd25f77366fa6b3b4b768ec3050bf629380bac` |
| HuggingFaceTB/SmolLM2-135M | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` |
| EleutherAI/pythia-70m | `a39f36b100fe8a5377810d56c3f4789b9c53ac42` |
| Qwen/Qwen2.5-0.5B | `060db6499f32faf8b98477b0a26969ef7d8b9987` |
| Qwen/Qwen3-0.6B | `c1899de289a04d12100db370d81485cdf75e47ca` |
| bartowski/SmolLM2-135M-Instruct-GGUF, `SmolLM2-135M-Instruct-Q8_0.gguf` | `09816acd5d99df7be770d85ea30822623dab342c` |

Census:

    llmscan run watermark.forensics.scan model=$SNAPSHOT            # add all=true for canonical rows

Per channel (`$CH` from the tables below; `$SRC` a snapshot directory or a .gguf file):

    llmscan run watermark.forensics.scrub  model=$SRC out=ref level=strict verify=no
    llmscan run watermark.forensics.plant  model=$SRC out=p channel=$CH identifier=user-4711
    llmscan run watermark.forensics.diff   'models=["'$SRC'","p"]'
    llmscan run watermark.forensics.scan   model=p
    llmscan run watermark.forensics.verify a=$SRC b=p run=yes
    llmscan run watermark.forensics.scrub  model=p out=s level=strict verify=yes
    # then compare sha256 of every file in s/ and ref/

## Results

### H2: published checkpoints are not canonical (Preliminary: holds on 5 of 5)

| Model | Verdict for the lone copy | Variable findings | Anomalous | Sum of stated capacities (bits) |
|---|---|---|---|---|
| SmolLM2-135M-Instruct | insufficient-evidence | 22 | 0 | 696,424 |
| SmolLM2-135M | insufficient-evidence | 17 | 0 | 696,006 |
| pythia-70m | insufficient-evidence | 17 | 0 | 713,258 |
| Qwen2.5-0.5B | insufficient-evidence | 16 | 0 | 2,391,734 |
| Qwen3-0.6B | insufficient-evidence | 15 | 0 | 2,391,762 |

- **Preliminary**: every repository has provenance fields (`transformers_version`,
  `_name_or_path` and similar), unsorted JSON key order, per-file timestamps and cache symlinks.
  "Not canonical" is therefore not evidence of fingerprinting; H2 holds.
- **Preliminary**: the capacity total is dominated by key order of the tokenizer vocabulary map
  in `tokenizer.json` (about 695,000 bits for SmolLM2): a JSON object with V keys can be written
  in V! orders and tokenizers load it identically.
- **Preliminary**: the safetensors header of SmolLM2-135M and pythia-70m is byte-identical to
  the canonical header our scrub writes (`safetensors.header.exact` is canonical). The reference
  writer leaves no slack; a deviation there is informative. Unused tensor-order capacity is
  1,813 bits (SmolLM2-135M, 272 tensors) and 485 bits (pythia-70m).
- **Preliminary**: the PyTorch zip in SmolLM2-135M-Instruct (`training_args.bin`) carries a
  40-digit `serialization_id` (`0636457737946401051300000026688448848563`). It is ordinary and
  it is per-save.

### H1: safetensors model directory, SmolLM2-135M-Instruct

"Outputs" are max absolute logit difference over the probe prompts, with equal token ids, equal
rendered chat prompt and equal greedy continuation unless noted.

| Channel | `diff` sees it | Lone-copy verdict | Marked vs original outputs | Scrubbed vs marked outputs | Scrubbed bytes equal scrubbed original |
|---|---|---|---|---|---|
| metadata | yes | insufficient | 0.0 | 0.0 | yes |
| tensor_order | yes | insufficient | 0.0 | 0.0 | yes |
| header_key_order | yes | insufficient | 0.0 | 0.0 | yes |
| header_padding | yes | watermark-evidence | 0.0 | 0.0 | yes |
| header_whitespace | yes | insufficient | 0.0 | 0.0 | yes |
| entry_key_order | yes | insufficient | 0.0 | 0.0 | yes |
| json_key_order | yes | insufficient | 0.0 | 0.0 | yes |
| json_whitespace | yes | watermark-evidence | 0.0 | 0.0 | yes |
| provenance_field | yes | insufficient | 0.0 | 0.0 | yes |
| timestamps | yes | insufficient | 0.0 | 0.0 | yes |
| extra_file (hidden file) | yes | watermark-evidence | 0.0 | 0.0 | yes |
| template_comment | yes | insufficient | 0.0 (reported "not identical": template text changed) | 0.0 | **no** |
| unknown_json_key | yes | insufficient | 0.0 (reported "not identical": a loader-visible key was added) | 0.0 | **no** |
| zero_sign | no capacity: no tensor has 16 exact zeros | | | | |
| tied_head | not present: no stored `lm_head.weight` | | | | |

pythia-70m: `zero_sign` and `tensor_order` both give diff = yes, 0.0 / 0.0 outputs, and scrubbed
bytes equal to the scrubbed original (strict level).

- **Preliminary**: H1 (a), (c), (d) hold for 11 of 13 available directory channels and for
  `zero_sign` on pythia-70m: bit-identical logits and a byte-identical canonical copy.
- **Negative**: H1(b) as written ("our scanner flags the channel") holds on a lone copy only
  for header padding, JSON whitespace and hidden files. Metadata, order, provenance and timestamp payloads
  look like ordinary variation in one copy. They are found only by `diff` against a second copy.
- **Negative**: `template_comment`. Scrub empties the comment (the identifier text is gone) but
  keeps the empty `{#- -#}` tag, because deleting a tag can change rendering (whitespace-control
  markers, `trim_blocks`). The presence of an empty comment at a position survives, so the
  scrubbed copy is not byte-identical to the scrubbed original. A randomized test of 44,590
  template/environment pairs found no rendering change from emptying.
- **Negative**: `unknown_json_key`. Scrub keeps keys it does not know in tokenizer and config
  JSON, because transformers passes unknown keys to the tokenizer or config object and custom
  code may read them. An identifier in an unknown key survives all scrub levels. `diff` reports
  it.
- **Preliminary**: `tied_head` (a stored head that differs from the tied embedding and is
  ignored at load) was exercised on synthetic weights in the unit tests only; none of the five
  real repositories stores a separate head.

### H3: GGUF, SmolLM2-135M-Instruct Q8_0

The file has 37 key/value fields (11 descriptive, dropped at standard level), 272 tensors,
49,152 tokens and 48,900 merges. Outputs are llama.cpp logits and token ids.

| Channel | `diff` sees it | Lone-copy verdict | Marked vs original outputs | Scrubbed vs marked outputs | Scrubbed bytes equal scrubbed original |
|---|---|---|---|---|---|
| gguf_kv | yes | insufficient | 0.0 | 0.0 | yes |
| gguf_kv_order | yes | insufficient | 0.0 | 0.0 | yes |
| gguf_padding | yes | watermark-evidence | 0.0 | 0.0 | yes |
| gguf_trailing | yes | watermark-evidence | 0.0 | 0.0 | yes |
| gguf_tensor_order | yes | insufficient | 0.0 | 0.0 | yes |

- **Preliminary**: H3 holds. llama.cpp ignores non-zero padding and trailing bytes.
- **Preliminary**: this file has only 8 padding bytes (after the header); every Q8_0 tensor is
  already a multiple of 32 bytes, so the padding channel is 64 bits here.

## Limitations

- "Functionally identical" is proven for stored tensor values and loader-visible JSON, and
  measured on a small probe set (a few prompts, one chat render, a 16-token continuation) for
  outputs. It is not a proof over all inputs for template or tokenizer changes; that is why
  `verify` refuses to call a changed template identical.
- Scrub at standard and strict levels drops files a loader does not read (README, training
  artifacts, pickles, download records). That removes channels and also removes documentation
  and licence text; the result lists what was left out.
- Not covered: tokenizer vocabulary changes that are functionally neutral (unreachable tokens,
  alternative merges), Unicode-equivalent strings inside reachable token text,
  `tokenizer.json` normalizer options, sharded checkpoints' shard assignment beyond reporting
  (scrub writes one canonical assignment but it was not exercised on a real sharded model),
  quantized GGUF weight values, ONNX, and HTTP-level identifiers (ETags, signed URLs) that never
  reach disk.
- Capacities are upper bounds from counting arrangements, not measured embedding rates.
- Nothing here inspects weight values beyond NaN payloads, zero signs and tied tensors; that is
  the other teams' scope and file 63.

## Open problems

- A reference corpus of canonical writer outputs per library version, so "variable" findings
  can be compared with what that writer version would have produced.
- Safe removal of unknown JSON keys (needs a per-architecture allowlist with tests).
