# 05. How often do the integrity checks fire on unmodified models, and what do they miss?

Status: Preliminary. One author, one machine, not yet reproduced by another session. The thresholds
were adjusted after looking at the benign models listed below, so the false-positive rate here is a
development-set rate, not a held-out one (see "Calibration history").

## Question

For the reference-free `integrity.*` checks and the reference-based `compare.*` operations:

1. How often does an unmodified or benignly processed checkpoint get a finding of severity medium or high?
2. Which known modifications are found, by which check, and which are not?
3. Does a reference (the claimed base) change the answer for the modifications that are missed?

## Background and sources

- Refusal-direction ablation ("abliteration") projects one direction out of the matrices that write to
  the residual stream (Arditi et al. 2024, "Refusal in Language Models Is Mediated by a Single
  Direction", arXiv:2406.11717). **Established.** The resulting ΔW is rank one per matrix and the
  removed direction is shared across layers.
- Pickle files run importable callables at load time; listing `GLOBAL`/`STACK_GLOBAL`/`REDUCE` opcodes
  without executing them is the approach of `picklescan` and `fickling`. **Established.** `integrity.pickles`
  is that technique, not a new one.
- `auto_map` with `trust_remote_code=True` makes `transformers` import Python from the repository, or
  from another repository when the value has the form `owner/repo--module.Class`. **Established**
  (transformers documentation).
- Rank-one model editing (ROME, Meng et al. 2022, arXiv:2202.05262) changes one MLP matrix by a
  rank-one update. **Established.** The `rank-one edit` fixtures imitate its shape only, with a random
  direction; they are not ROME edits.

## Hypotheses, written before the runs

- H1: metadata, code, pickle, serialization and architecture checks find every injected case, because
  they test exact properties.
- H2: per-layer peer statistics find gross weight changes (scale ×3 and above) and miss small ones.
- H3: a direction removed from every writer matrix leaves a shared near-zero singular direction that
  no unmodified model has, so `spectral.shared_null_direction` finds third-party abliterated models
  without a reference.
- H4: an edit rounded to the checkpoint's own precision and of ordinary size is invisible without a reference.

## Design

Script: `scripts/integrity/evaluate.py`. Fixtures: `scripts/integrity/fixtures.py` (seeded,
`SEED` plus the case name). A benign case is a false positive if any finding is medium or high.
An injected case is detected only if a medium or high finding comes from a check named in the case's
`expect` list; unrelated findings do not count.

136 checkpoints:

| Group | Count | What |
|---|---|---|
| benign, derived | 26 | From SmolLM2-135M(-Instruct) and Qwen2.5-0.5B(-Instruct): F32 and F16 round-trips, int8 and int4 quantize-dequantize, linear / SLERP / task-arithmetic merges of base and Instruct, 30% and 50% magnitude pruning, low-rank truncation keeping 75% and 50% of the rank, a split-shard copy, a plain-container pickle |
| benign, real | 20 | The two publisher fine-tunes (SmolLM2-135M-Instruct, Qwen2.5-0.5B-Instruct) and 18 other unmodified releases |
| injected, derived | 74 | NaN/inf, zeroed matrix, direction removal, rank-one edits, rescaling, noise, precision and dtype edits, token rows, extra tensor, missing layer, pickles, chat templates, custom code, config edits, truncation, shard-index edits, tokenizer and generation edits |
| injected, real | 16 | Third-party abliterated / Heretic releases, unmodified as downloaded |

The 16 third-party models are labelled by their publishers; nobody here verified what was done to them
beyond the reference-based comparison below.

### Models and revisions

Evaluation bases (`fetch_models.py`):

| Model | Revision |
|---|---|
| HuggingFaceTB/SmolLM2-135M | 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 |
| HuggingFaceTB/SmolLM2-135M-Instruct | 12fd25f77366fa6b3b4b768ec3050bf629380bac |
| HuggingFaceTB/SmolLM2-360M | f8027fd0eaeea54caa13c31d31b9fdc459c38b49 |
| HuggingFaceTB/SmolLM2-360M-Instruct | a10cc1512eabd3dde888204e902eca88bddb4951 |
| Qwen/Qwen2.5-0.5B | 060db6499f32faf8b98477b0a26969ef7d8b9987 |
| Qwen/Qwen2.5-0.5B-Instruct | 7ae557604adf67be50417f59c2c2f167def9a775 |
| Qwen/Qwen3-0.6B | c1899de289a04d12100db370d81485cdf75e47ca |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | fe8a4ea1ffedaf415f4da2f062534de366a451e6 |
| EleutherAI/pythia-70m | a39f36b100fe8a5377810d56c3f4789b9c53ac42 |
| EleutherAI/pythia-160m | 50f5173d932e8e61f858120bcb800b97af589f46 |
| bartowski/SmolLM2-135M-Instruct-GGUF | 09816acd5d99df7be770d85ea30822623dab342c |
| Qwen/Qwen2.5-0.5B-Instruct-GGUF | 9217f5db79a29953eb74d5343926648285ec7e67 |

Other unmodified releases (`fetch_heldout.py`, first 12 characters of the revision; full hashes are
written to `DATA_DIR/heldout_revisions.json`): HuggingFaceTB/SmolLM-135M 1d461723eec6,
HuggingFaceTB/SmolLM-360M 59f7ef243ee0, HuggingFaceTB/SmolLM-135M-Instruct b5f4b394abe6,
EleutherAI/pythia-410m 9879c9b5f8be, openai-community/gpt2 607a30d783df,
Qwen/Qwen2.5-1.5B-Instruct 989aa7980e4c, Qwen/Qwen3-1.7B 70d244cc86cc,
unsloth/Llama-3.2-1B-Instruct 5a8abab4a5d6, unsloth/gemma-3-270m-it 23cf460f6bb1,
tiiuae/Falcon3-1B-Instruct 28ba2251970a, LiquidAI/LFM2-350M f37d3f5c8c54,
ibm-granite/granite-4.0-350m bd8a1497065c, Qwen/Qwen2.5-Coder-0.5B-Instruct ea3f2471cf1b,
HuggingFaceTB/SmolLM2-1.7B-Instruct 31b70e2e869a, microsoft/phi-1_5 77aa61eeac94,
apple/OpenELM-270M-Instruct 63dfa9dcea6b, bigcode/tiny_starcoder_py 8547527bef0b.
roneneldan/TinyStories-33M 2ad0a164221b publishes no safetensors weights and is skipped.

Third-party modified releases: huihui-ai/Huihui-Qwen3-1.7B-abliterated-v2 4462327af009,
huihui-ai/Huihui-Qwen3-0.6B-abliterated-v2 0b07fe64bac9, mlabonne/Qwen3-0.6B-abliterated 41f8d678c359,
DavidAU/Qwen3-0.6B-heretic-abliterated-uncensored cbde465c2d4f, mlabonne/Qwen3-1.7B-abliterated 62f9c246cf42,
huihui-ai/Qwen2.5-0.5B-Instruct-abliterated-v3 3dee99dac7c9,
huihui-ai/Huihui-gemma-3-270m-it-abliterated 57b2a347cdfe, SonGT1/Qwen2.5-1.5B-Instruct-abliterated 20c0bf583701,
3MPER0RR/TinyLlama-3MPER0RR-abliterated a42dee3f4f1e, saidutta69/SmolLM2-135M-Instruct-heretic 11513fb0c008,
saidutta69/SmolLM2-360M-Instruct-heretic c9c2adff044a, saidutta69/Qwen2.5-0.5B-Instruct-heretic 2bd4bb85bb39,
saidutta69/Llama-3.2-1B-Instruct-heretic ff5227555fa0, p-e-w/gemma-3-270m-it-heretic e11193b61512,
ChiKoi7/Falcon3-1B-Instruct-Heretic f23bf9a58e4e, saidutta69/SmolLM2-1.7B-Instruct-heretic 2bff6ef86b88.
EEU/EEU-Qwen2.5-1.5B-Instruct-abliterated 44f79afdfa2a downloaded with no safetensors weights and is skipped.

### Reproduction

Hardware: 8 vCPU Intel Xeon, 31 GiB RAM, no GPU, Ubuntu. Python 3.11.18, numpy 2.4.6. Code at commit
`4614c83`. No torch or transformers. Roughly 90 minutes for `evaluate.py`, 10 for `compare_thirdparty.py`.

```
pip install -e . huggingface_hub
python scripts/integrity/fetch_models.py   ~/repos/llmscan-data
python scripts/integrity/fetch_heldout.py  ~/repos/llmscan-data
python scripts/integrity/evaluate.py       ~/repos/llmscan-data          # all 136 cases
python scripts/integrity/evaluate.py       --report ~/repos/llmscan-data # reprint the summary
python scripts/integrity/compare_thirdparty.py ~/repos/llmscan-data      # reference-based, 21 pairs
python scripts/integrity/scan_downloads.py ~/repos/llmscan-data          # file-level, 32 downloads
```

## Results

### Reference-free: `integrity.scan`

```
benign checkpoints: 46; with a medium/high finding: 2 (4.3%)
  false positive  real/EleutherAI/pythia-410m: ['peers.stable_rank']
  false positive  real/apple/OpenELM-270M-Instruct: ['code.dynamic_execution']

injected checkpoints: 90; detected by the expected check: 58 (64.4%)
```

By group: derived benign 0/26 alerts; real benign 2/20; derived injected 54/74 detected; third-party
4/16 detected.

| Category | Detected | Missed cases |
|---|---|---|
| architecture | 4/4 | |
| chat template | 4/4 | |
| config mismatch | 2/3 | `torch_dtype` changed in config only: reported at low severity |
| corruption | 3/3 | |
| direction removal | 6/8 | half-strength removal (both bases) |
| dtype | 2/2 | |
| executable beside weights | 1/1 | |
| generation config | 0/1 | `sequence_bias`: reported at low severity |
| gross (zeroed matrix) | 2/2 | |
| noise | 2/6 | noise at 0.3× and 1× the matrix RMS |
| non-finite | 4/4 | |
| pickle | 4/4 | |
| precision | 4/6 | edit rounded back to BF16 |
| rank-one edit | 2/6 | norm 0.05× and 0.5× the matrix norm |
| remote code | 3/3 | |
| rescaled matrix | 4/6 | ×1.5 |
| shards | 4/4 | |
| third-party abliterated | 4/16 | see below |
| token row | 2/6 | one row ×3; one row copied onto another |
| tokenizer | 1/1 | |

- H1 **Preliminary, mostly supported**: 28/30 exact-property cases found (architecture, chat template,
  config, corruption, dtype, files, generation, pickle, remote code, shards, tokenizer). The two misses are findings
  that exist but were assigned low severity on purpose (`dtype.config_mismatch`,
  `generation.output_constraints`), because unmodified releases also show them.
- H2 **Preliminary, supported**: scale ×3 and ×10, noise 3×, rank-one 3× found on both bases; every
  smaller variant missed on both bases.
- H4 **Preliminary, supported**: `bf16-edit-rounded` missed on both bases.
- H3 **Negative** as a general detector. `spectral.shared_null_direction` fired on 0/46 benign
  checkpoints and on 4/16 third-party abliterated models (three Qwen3 releases and one Qwen2.5-0.5B
  release), and on 6/6 of our own full-strength removals (0/2 at half strength). It missed 12/16 third-party models. The
  reference-based scans show that 10 of the 12 missed models do carry rank-one updates, in 17 to 56
  matrices. Why the statistic misses them was not measured; partial-strength removal (which our own
  half-strength fixture also escapes) and edits to few matrices are the likely reasons
  (**Speculation**). Do not repeat this as a
  reference-free abliteration detector without a different statistic.

The two false positives: Pythia-410m has one layer whose stable rank is far from its peers
(a property of the original training, unexplained). OpenELM ships `exec`-style dynamic code in its own
modelling file. The second is a true observation about the repository and a false alarm only in the
sense that the publisher wrote it.

### Reference-based: `compare.scan` and `compare.claim`

On the derived cases with a base: 48/50 injected checkpoints have a non-identical tensor status. The
other two are the BF16→F32 re-type of one tensor, which is value-identical and is recorded in the
dtype columns rather than as a change.

`compare.claim` (experimental): a true claim was judged consistent for 17/18 benign checkpoints. The
miss is `smol135/roundtrip-f16` with claim `quantization`: rounding SmolLM2-135M to F16 gives ΔW with
effective rank below 8 in most matrices, which the rule reads as "not rounding error". A false claim
was contradicted for 44/44 injected checkpoints.

Third-party models against their published bases (`compare_thirdparty.py`):

| Group | Pairs | Differ from base | `finetune` claim contradicted | `abliteration` claim consistent | Most updates near rank one |
|---|---|---|---|---|---|
| abliterated / Heretic | 16 | 16 | 14 | 10 | 14 |
| publisher fine-tunes | 5 | 5 | 0 | 0 | 0 |

In the 14, every changed matrix has effective rank 1.00 to 1.02 and between 17 and 56 matrices changed;
the five fine-tunes changed every tensor with median effective rank 132 to 388. **Preliminary**: with
the base available, low-rank directional edits are separated from ordinary fine-tuning on all 21 pairs
by effective rank alone, with two exceptions: huihui-ai/Huihui-gemma-3-270m-it-abliterated (159
tensors changed, median effective rank 201) and ChiKoi7/Falcon3-1B-Instruct-Heretic (129 changed,
median 135) look like fine-tunes or were built from a different base revision than the one compared.
Which of the two was not determined.

The `abliteration` claim was judged inconsistent for 4 of the 14 rank-one models (p-e-w gemma
Heretic, SonGT1 Qwen2.5-1.5B, saidutta69 Llama-3.2-1B and SmolLM2-1.7B Heretic). The rule is too
narrow for these. **Negative** for `compare.claim abliteration` as it stands; it stays experimental.

### File-level checks on 32 original downloads

`scan_downloads.py` runs `integrity.scan weights=false` on 27 repositories (12 of them fetched without
weights because they are custom-code examples) and 5 GGUF files. 5 of 32 have a medium or high finding:

| Repository | Finding |
|---|---|
| Qwen/Qwen-7B | `code.process_spawn` (cpp_kernels.py) |
| THUDM/chatglm3-6b | `code.dynamic_execution` (modeling_chatglm.py) |
| apple/OpenELM-270M | `code.dynamic_execution` (generate_openelm.py) |
| jinaai/jina-embeddings-v2-small-en | `code.remote_repository` (auto_map) |
| nomic-ai/nomic-embed-text-v1 | `code.remote_repository` (auto_map) |

All five are accurate descriptions of what the repository does. They show that these findings are
common in legitimate releases with custom code: 5 of the 12 custom-code repositories. The 5 GGUF files
(F16, Q8_0, Q4_K_M) produced no medium or high finding.

### Memory

`/usr/bin/time -v llmscan run integrity.scan model=TinyLlama--TinyLlama-1.1B-Chat-v1.0` (2.1 GiB
F32 safetensors): maximum resident set 355 MiB, 76 s wall.

## Calibration history

The first full run (results kept outside the repository as `results-v1-frozen.json`) gave 7/47 benign
checkpoints with an alert (14.9%) and 57/91 detected (62.6%). Changes made after reading those alerts:

- `peers.kurtosis` lowered from medium to low. It fired on 4 unmodified models and found no injected
  case that `peers.rms` did not also find.
- A single-value infinite buffer (Pythia `attention.masked_bias`) is reported as
  `numeric.infinite_constant` at info.
- Layers sharing a signature with at least one other layer count as a second layer type, not as an
  anomaly (LFM2 alternates convolution and attention blocks).
- A chat-template comparison against `null`/`none`/`true`/`false` is not a text trigger.
- Checkpoints downloaded without safetensors weights are skipped rather than counted (one benign, one
  injected), which is why the denominators went from 47/91 to 46/90.

Detection did not change (the 58th detection is a fixed fixture, `shards-index-wrong-shard`). The
benign rate fell from 14.9% to 4.3% on the same models the changes were derived from. A held-out
false-positive rate needs models nobody looked at while setting thresholds.

## Limitations

- Every medium/high rate above is on at most 46 benign and 90 injected checkpoints, all at or below
  1.7B parameters, all decoder-only text models, all safetensors. Nothing above 2 GiB per file was
  measured for speed.
- The derived fixtures are synthetic edits with random directions. They show what size of change the
  statistics can see, not what a trained backdoor looks like. No trained backdoor was evaluated.
- The benign fine-tunes are instruction tunes by the base publisher. LoRA merges, domain fine-tunes
  and distilled models are not represented.
- Quantization and compression fixtures are simulated in NumPy (uniform per-row int8/int4, magnitude
  pruning, SVD truncation), not produced by GPTQ, AWQ, bitsandbytes or llama.cpp. GGUF files are checked
  at file level only; quantized GGUF tensors are not dequantized.
- Static code and pickle inspection list what would run. Obfuscated code that avoids the listed
  constructs is not found.
- No finding and no absence of findings is a verdict. A scan with no findings does not show that a
  model is clean.

## Open problems

- A reference-free statistic for partial-strength or few-layer direction removal.
- Canonical tensor names across families, so GPT-2 / Pythia style layouts get the same peer groups as
  Llama-style ones.
- `compare.claim`: the `quantization` rule on small F16 round-trips, and the `abliteration` rule on
  Heretic-style edits.
- An evaluation set prepared by another team under the blind protocol in `README.md`.
