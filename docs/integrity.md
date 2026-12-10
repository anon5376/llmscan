# Integrity and forensic analysis

Two families of operations. `compare.*` needs the model the suspect claims to derive from;
`integrity.*` needs only the suspect. Both return evidence: every finding has the measurements it
rests on, a confidence, and the ordinary explanations that produce the same measurements.

**No findings does not mean the model is clean.** A backdoor trained into the weights has the
statistics of ordinary training, and an edit rounded to the checkpoint's precision leaves no
precision trace. Measured detection and false-alarm rates are in
[research/05-integrity-evaluation.md](research/05-integrity-evaluation.md).

```
llmscan run integrity.scan model=path/to/model                 # everything below, one report
llmscan run integrity.scan model=path/to/model weights=false   # files, code and metadata only (seconds)
llmscan run compare.scan base=path/to/base suspect=path/to/model out=scan-out
llmscan run compare.claim scan=scan-out claim=quantization
```

The same from Python: `llmscan.ops.run("integrity.scan", {"model": path})`.

## Operations

| Operation | What it reads | Peak memory |
|---|---|---|
| `integrity.files` | weight-file headers, shard index, directory listing | one header (≤ 16 MiB) |
| `integrity.pickles` | pickle opcodes of `.bin/.pt/.pth/.ckpt/.pkl` files and zip members; never unpickles | one opcode stream (≤ 256 MiB, usually < 1 MiB) |
| `integrity.code` | `auto_map` targets and every `.py` file, parsed with `ast`; never imported | one source file |
| `integrity.metadata` | config, chat templates, tokenizer normalizer, generation config, tensor table | the JSON files |
| `integrity.weights` *(experimental)* | every float tensor | one tensor as float32 + 24·n² bytes for its smaller side n (n ≤ 8192); token matrices and tensors over `max_tensor_mib` in 16 MiB blocks |
| `integrity.scan` *(experimental)* | all of the above | as `integrity.weights` |
| `integrity.manifest` | every file, SHA-256 | 1 MiB |
| `compare.inventory` | both checkpoints, byte comparison | two 1 MiB blocks |
| `compare.scan` | both checkpoints; ΔW per changed matrix | `max_memory_mib` (default 4096) across `jobs` workers; one tensor at a time when a single tensor exceeds it |
| `compare.claim` *(experimental)* | the CSVs of a finished `compare.scan` | the CSV rows |

All of them report progress per tensor or file and stop at the next tensor when cancelled.
Checkpoints are memory-mapped, so a model larger than RAM is read one tensor at a time.

## Findings

```json
{"check": "spectral.shared_null_direction", "severity": "medium", "title": "...", "subject": "model.layers",
 "evidence": {"aligned": 56, "writers": 56, "tensors": [...]},
 "confidence": 0.9, "confidence_basis": "measured",
 "alternatives": ["Directional ablation ... often disclosed by the publisher.", "..."]}
```

`severity` says how much attention the finding deserves if it is what it looks like. `confidence`
is the estimated chance that the observation reflects a change someone made to the files, rather
than how the model was trained or published. `confidence_basis` is `exact` (a fact about the bytes),
`measured` (a statistic whose false-alarm rate was measured on unmodified models) or `heuristic`.

| Check | Fires when | Default severity |
|---|---|---|
| `serialization.unreadable`, `.lfs_pointer` | a safetensors/GGUF file is truncated, has trailing bytes, overlapping or out-of-range tensors, or is a Git LFS pointer | high / medium |
| `serialization.index_mismatch`, `.shadowed_shards`, `.stray_shard`, `.index_size` | the shard index names missing shards, places a tensor in the wrong shard, omits stored tensors; a single file and shards coexist | high / medium / low |
| `serialization.multiple_formats`, `files.executable` | several weight formats side by side; executables, scripts or links leaving the directory | low / medium |
| `pickle.dangerous_import`, `.unknown_import`, `.malformed`, `.present` | a pickle would import code-execution, file or network functions; imports outside the tensor allow-list; cannot be parsed; is present at all | high / medium / medium / info |
| `code.remote_repository`, `.auto_map` | `auto_map` loads code from another repository; from this one | medium / low |
| `code.dynamic_execution`, `.encoded_payload`, `.install_command`, `.process_spawn`, `.network_access`, `.unsafe_loader`, `.unparseable` | custom code uses exec/eval/computed imports, long encoded literals, pip/curl/wget, subprocess, network libraries, pickle/ctypes | high … low |
| `template.code_escape`, `.content_condition`, `.url`, `.sources_disagree`, `.fixed_text` | the chat template reaches Python internals, branches on message text, inserts a URL, differs between files, inserts fixed text | high / medium / medium / medium / info |
| `tokenizer.text_rewrite`, `generation.output_constraints` | the tokenizer replaces words before tokenizing; generation config forces, bans or biases tokens | medium / low |
| `architecture.config_mismatch`, `.layer_gap`, `.layer_differs`, `.unused_tensor`, `dtype.config_mismatch` | config layer count, width or vocabulary differ from the tensors; a layer is missing; one layer holds other tensors than the rest | high … low |
| `numeric.nonfinite`, `.all_zero`, `.infinite_constant` | NaN or infinity anywhere; a whole matrix is zero; a one-value buffer holds infinity | high / medium / info |
| `dtype.peer_mismatch` | a tensor is stored in another float type than the same tensor in other layers | medium |
| `precision.inconsistent`, `.token_rows`, `.widened`, `.coarse_grid` | most float32 tensors hold only BF16 (or F16) values but some tensors or token rows hold more; all do; values sit on a coarse grid | medium / medium / info / info |
| `peers.rms`, `.kurtosis`, `.sv_ratio`, `.stable_rank` | a matrix departs from the same matrix in the three layers on each side by more than a fixed ratio and 8 robust deviations | medium (kurtosis: low) |
| `spectral.shared_null_direction` | at least four residual-stream writers have a near-zero singular value with the same left singular vector | medium |
| `tokens.large_rows`, `.zero_rows`, `.duplicate_rows` | token rows with a norm 12 robust deviations above the median; zero rows; bit-identical rows | medium / low / info |
| `provenance.manifest_mismatch` | file hashes differ from a manifest | high |

## Reference-based

`compare.scan` runs the same engine as `llmscan --base B --suspect S --out DIR` and writes the same
files. `compare.claim` then checks the scan against one stated modification (`identical`, `resave`,
`quantization`, `lora`, `abliteration`, `finetune`) and lists each observation that contradicts it.
A consistent result is weak evidence: an edit can be shaped to look like any of these.
