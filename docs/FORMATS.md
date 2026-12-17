# Checkpoint formats

What llmscan reads, decodes, edits, converts and hashes, per format and per tensor type. The
same data is available from `llmscan run formats.support` (add `model=<path>` to see it for the
tensor types of one checkpoint); `llmscan.io.formats` is the single source.

All of it is NumPy only. Nothing here imports torch, and nothing loads a whole model: files are
memory-mapped and tensors are read in bounded pieces.

## Containers

| Format | Read | Decode values | Edit (`write_like`) | Convert from | Convert to | Hash | Larger than RAM |
|---|---|---|---|---|---|---|---|
| safetensors file | yes | yes | yes | yes | yes | yes | yes |
| Sharded safetensors / Hugging Face directory | yes: `model.safetensors.index.json`, else every `*.safetensors` | yes | yes | yes | yes, with index json and the non-weight files | yes | yes |
| GGUF v2 / v3, little-endian, one file | yes | yes, for the types below | yes, for types with an encoder | yes | yes | yes | yes |
| Split GGUF (`-00001-of-0000N.gguf`) | no: merge with `llama-gguf-split --merge` | no | no | no | no | no | no |
| Big-endian GGUF, GGUF v1, GGML / GGJT | no | no | no | no | no | no | no |
| PyTorch pickle (`.bin`, `.pt`, `.pth`) | no: loading runs code from the file. Convert to safetensors first | no | no | no | no | no | no |

"Read" means the header, metadata, tensor list and raw bytes. "Decode" means float32 values
(`to_float32`, `iter_float32`, `iter_values`, `matrix_rows`), which every analysis operation uses.

## Tensor types

### safetensors

| Type | Decode | Write / edit | Notes |
|---|---|---|---|
| F64, F32, F16, BF16 | yes | yes | |
| F8_E4M3, F8_E5M2 | yes | yes | 8-bit floats (FP8). Decoded through a 256-entry table that matches `torch.float8_e4m3fn` / `float8_e5m2` code for code; written by rounding to the nearest representable value, saturating at the largest finite one |
| F8_E8M0 | yes | yes | power-of-two scale: no sign and no zero, so it only suits scale tensors |
| I8..I64, U8..U64, BOOL | no | copied | integer tensors are copied, hashed and compared as bytes |

### GGUF

| Type | Bits per weight | Decode | Write / edit | Encoder |
|---|---|---|---|---|
| F32, F16, BF16 | 32, 16, 16 | yes | yes | exact |
| F64 | 64 | yes | no | |
| Q8_0 | 8.5 | yes | yes | byte-identical to `gguf.quants` and to `llama-quantize` |
| Q4_0, Q4_1, Q5_0, Q5_1 | 4.5, 5, 5.5, 6 | yes | yes | byte-identical to `gguf.quants`; Q4_0 and Q5_0 also checked against `llama-quantize` |
| Q2_K, Q3_K, Q4_K, Q5_K, Q6_K | 2.625, 3.4375, 4.5, 5.5, 6.5625 | yes | yes | llmscan's own: valid blocks that llama.cpp runs, not byte-identical to `llama-quantize`, no importance matrix. Measured error is in the report |
| Q8_K, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0 | 9.125, 4.5, 4.25, 1.6875, 2.0625 | yes | no | decode only |
| Q8_1, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S | | no | no | bytes only: listed, hashed, copied |
| I8, I16, I32, I64 | | no | copied | |

Every decoder is checked value-for-value against `gguf.quants.dequantize`, on valid blocks and
on random bits (`tests/test_formats_quants.py`). Quantized tensors are decoded block by block:
`iter_float32(name, chunk)` rounds `chunk` down to whole blocks (32 or 256 values) and decodes
only the blocks of the piece; `matrix_rows` decodes only the blocks that cover the rows asked for.

Mixed files (the `_M` and `_S` presets, e.g. `q4_k_m`) are read tensor by tensor like any other.
llmscan writes "pure" files: one type for every weight matrix.

## Tensor names

GGUF renames tensors (`blk.3.attn_q.weight`). For the architectures in
`llmscan.io.names.ARCHITECTURES` (`llama`, which covers Llama, Mistral, TinyLlama and SmolLM2;
`qwen2`; `qwen3`) a GGUF checkpoint exposes `hf_names`, stored name -> Hugging Face name
(`model.layers.3.self_attn.q_proj.weight`). Conversions and value digests use the Hugging Face
names. Other architectures are read under their stored names and cannot be exported to GGUF by
llmscan; use llama.cpp's `convert_hf_to_gguf.py` for those.

For `llama`, llama.cpp also reorders the rows of every `q_proj` and `k_proj`. `row_order` on the
checkpoint and `iter_hf_float32` give the Hugging Face layout; `to_float32` and the other
readers return what the file stores. Conversions apply the permutation in both directions.

A Hugging Face model with tied embeddings stores no `lm_head.weight`; a GGUF made from it may
store `output.weight` as a copy. Exporting such a GGUF to safetensors writes both tensors.

## Operations

| Operation | From | To | What it does |
|---|---|---|---|
| `convert.precision` | safetensors, shards | safetensors, shards | change float precision (F64, F32, F16, BF16, F8_E4M3, F8_E5M2) and/or shard size (`max_shard_gb`); merges shards when no size is given |
| `export.safetensors` | GGUF | safetensors, shards | dequantize, rename to Hugging Face names; `config_from` copies config and tokenizer so transformers loads the result |
| `export.gguf` | safetensors, shards (llama, qwen2, qwen3) | GGUF | F32, F16, BF16 or a quantized type; `metadata_from` takes tokenizer and metadata from a GGUF of the same model |
| `convert.requantize` | GGUF | GGUF | another type for the weight matrices; metadata kept |
| `hash.tensors` | any readable | JSON manifest | per-tensor digest of stored bytes and of decoded values |
| `hash.verify` | any readable + manifest | | `field=bytes`: same storage. `field=values`: same values, matched by Hugging Face name, across formats |
| `formats.support` | | | this document as data |
| `llmscan.io.write_like(source, out, edit)` | safetensors, shards, GGUF | same format | streamed copy with edited tensors re-encoded in their stored type |

Type rules for GGUF output follow llama.cpp: one-dimensional tensors stay F32, matrices take the
target type. A matrix whose row width is not a multiple of 256 cannot hold a K-quant; it takes
the 32-value type llama.cpp falls back to (Q4_K -> Q5_0, Q5_K -> Q5_1, Q6_K -> Q8_0; Q2_K and
Q3_K -> Q4_0, where llama.cpp uses IQ4_NL), or F16 if that does not fit either.

Without `metadata_from`, `export.gguf` writes only the hyperparameters found in `config.json`.
The file is valid GGUF (the `gguf` package and llmscan read it), but llama.cpp cannot run it
because it has no tokenizer. With `metadata_from`, an F16 export reproduces
`convert_hf_to_gguf.py --outtype f16` byte for byte for the models listed in the report.

### Lossy and lossless directions

- F32 <-> F64, F16 -> F32, BF16 -> F32: exact.
- BF16 -> F16: not exact. F16 has a 5-bit exponent, so values below about 6e-5 lose bits and
  values above 65504 saturate. `hash.verify field=values` reports the tensors that changed.
- Any quantized type: lossy by design. Re-quantizing decoded Q8_0, Q4_0 or Q5_0 values to the
  same type reproduces them; K-quants are not stable under a second pass.
- Editing a quantized tensor through `write_like` re-encodes the whole tensor, so the unedited
  values of that tensor move to their nearest code again (unchanged for Q8_0, Q4_0, Q5_0).

## Memory, disk and large models

Nothing scales with model size. Measured numbers for a 15.2 GB checkpoint under a 1 GiB cgroup
limit are in the team report.

| Operation | Peak memory |
|---|---|
| open, list, read metadata | header size (the tokenizer arrays of a GGUF, a few MB to tens of MB) |
| `iter_bytes`, `iter_float32`, `iter_values`, `matrix_rows` | one piece: `chunk` values as float32 (16 MB at the default 4M values), plus the stored bytes of the piece |
| `to_float32`, `to_float64` | the whole tensor. Analysis code for large models should use the iterators |
| `hash.tensors`, `hash.verify` | one piece per worker; about 0.3 GB resident in total, mostly interpreter and page cache |
| `convert.precision`, `export.safetensors`, `export.gguf` to F32/F16/BF16/Q8_0/Q4_0/Q5_0 | about 3 pieces per worker (decoded, encoded, queued); 0.25 to 0.5 GB resident at defaults |
| `export.gguf`, `convert.requantize` to a K-quant | the K encoders work in float64 with several candidates per block: about 0.12 GB per worker at the default piece size. Lower `chunk_values` or `workers` to reduce it |
| `write_like` | the largest edited tensor as float32 plus its encoded bytes (the `edit` callback returns a whole tensor); kept tensors are copied in 4 MB pieces |

Mapped file pages are page cache: the kernel drops them under pressure, so they do not count
against the process even when the cgroup's `memory.peak` reads as the limit.

Disk: a conversion needs the size of its output and nothing else. There are no temporary copies
of the model. Tensors whose type does not change are copied byte for byte.

- **Resume and crash recovery.** A conversion writes `<out>.partial` and a small `<out>.journal`
  (a shard directory is built as `<out>.partial/`). The journal records how many tensors are
  complete and flushed to disk; it is updated after every 256 MB of output. Running the same
  command again truncates the partial file to the journal's offset and continues. The journal
  is keyed by the source files (path, size, mtime), the parameters and the output header, so a
  different command starts over instead of continuing someone else's file. `resume=false`
  always starts over. The output name appears only when the file is complete (`os.replace`).
- **Cancellation.** Progress is reported per piece; cancelling the job stops within one piece
  and leaves the partial file for a later resume.
- **Determinism.** Output bytes do not depend on `workers`, `chunk_values` (for element-wise
  types and for block types, whose pieces are whole blocks), or on whether the run was resumed.
  Tests compare interrupted-and-resumed output with uninterrupted output byte for byte.
- **Parallelism.** `workers` threads encode pieces while one thread writes in order. NumPy
  releases the GIL in the heavy parts; hashing opens one reader per worker.
- **Inputs are never written.** An existing output path is refused, as is one that resolves to
  the source. The partial file is opened without following links.

### Accelerators

The format layer runs on the CPU. Reading, hashing and conversion are limited by disk and
memory bandwidth, and the K-quant search is the only compute-heavy step; none of it uses CUDA,
Metal or ROCm today. Model execution on GPUs belongs to `llmscan.runtime`, which loads the
safetensors these operations write. A GPU K-quant encoder is possible future work, not present.

## Not supported, and why

- **Pickle checkpoints**: unpickling executes code. llmscan refuses them rather than sandbox them.
- **Split GGUF**: refused with a pointer to `llama-gguf-split --merge`.
- **IQ1/IQ2/IQ3 decoding**: these need llama.cpp's large codebook tables; tensors are still
  listed, hashed and copied.
- **Importance-matrix quantization and the mixed `_M`/`_S` presets** for writing.
- **Exporting other architectures to GGUF** (GPT-2, GPT-NeoX/pythia, Gemma, Phi, ...): the
  tensor layout differs per architecture and only llama, qwen2 and qwen3 are verified.
- **Building tokenizer metadata from `tokenizer.json`**: `metadata_from` is required for a
  runnable GGUF.
- **MLX, ONNX, exl2, AWQ/GPTQ and bitsandbytes layouts**: AWQ, GPTQ and bitsandbytes store
  packed integer tensors in safetensors; llmscan reads and hashes those bytes but does not
  reconstruct the weights.
