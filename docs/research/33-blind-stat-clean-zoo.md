# 33. Blind statistical detector: false positives on clean public checkpoints

Status: development zoo (thresholds were tuned on it) plus 13 held-out models scored once.
Sealed blind round 1 ([40-blind-round-1](40-blind-round-1.md)): 0 false alarms on 10 unmarked controls, of which the detector
abstained on 8 and cleared 2. That is consistent with the rates here and too small to bound them
(one-sided 95% upper bound 26% on 10).

## Question

How often does the detector call a public, presumably unmarked checkpoint `watermark-evidence`,
and how often does it abstain?

No public checkpoint here is known to be clean in the strict sense; "clean" means that nobody is
known to have watermarked the weights.

## Reproduction

Commit `8bdafdc`. Same hardware as doc 32. Each model was fetched with
`huggingface_hub.snapshot_download(repo, allow_patterns=["*.safetensors", "*.json", "*.txt", "tokenizer*", "*.model"])`
and scored with

```bash
python -m llmscan.watermark.blind_stat.bench score <model dir or .gguf file>
```

Revisions are the first 12 characters of the Hub commit. GGUF rows are files from the named repos.

## Development zoo (62 entries)

| Model | Revision | Verdict | Pooled z (pair on bit 0, pair on bit 1; see the note under Findings) | Power | Grid native/coarse/mixed/none | Anomalies | Seconds |
|---|---|---|---|---|---|---|---|
| 0xgr3y/Qwen2.5-Coder-0.5B-Instruct-Gensyn-Swarm-tall_tame_panther | b10639f155a4 | no-evidence | -2.0, -2.4 | 59.8 | 169/0/0/0 | ungrouped 1 | 20.0 |
| Assaoka/Tucano2-qwen-0.5B-TaskAdd-W-Merge | 4f600af54ac1 | insufficient-evidence | 0.0, 0.0 | 0.0 | 0/0/197/0 | grid 197 | 27.9 |
| CleytonNobre/Qwen2.5-0.5B-Instruct-Join | 073883bbe281 | no-evidence | -2.2, -2.9 | 59.6 | 169/0/0/0 | ungrouped 1 | 17.8 |
| EleutherAI/gpt-neo-125m | 21def0189f57 | no-evidence | 1.0, -1.3 | 27.5 | 0/74/0/0 | - | 13.3 |
| EleutherAI/pythia-14m | cf967c0a9a04 | insufficient-evidence | -0.5, -0.1 | 0.3 | 14/0/0/0 | - | 0.5 |
| EleutherAI/pythia-160m-deduped | 582159a2dfe3 | insufficient-evidence | -2.1, -0.8 | 3.8 | 50/0/0/0 | - | 8.5 |
| EleutherAI/pythia-160m | 50f5173d932e | insufficient-evidence | 0.6, 0.5 | 3.7 | 50/0/0/0 | - | 7.6 |
| EleutherAI/pythia-31m | e556ace21b48 | insufficient-evidence | -0.6, -0.0 | 0.9 | 26/0/0/0 | - | 1.0 |
| EleutherAI/pythia-410m | 9879c9b5f8be | insufficient-evidence | -1.9, -1.3 | 7.0 | 98/0/0/0 | - | 15.6 |
| EleutherAI/pythia-70m-deduped | e93a9faa9c77 | insufficient-evidence | -0.2, 2.1 | 1.7 | 26/0/0/0 | - | 3.0 |
| EleutherAI/pythia-70m | a39f36b100fe | insufficient-evidence | -1.0, -1.6 | 1.7 | 26/0/0/0 | - | 3.0 |
| Erland/Qwen2.5-0.5B-Instruct-bnb-4bit-test-merged-16bit | 3157a2368027 | no-evidence | -2.6, -2.7 | 59.6 | 169/0/0/0 | ungrouped 1 | 19.0 |
| FlofloB/10k_continued_pretraining_Qwen2.5-0.5B-Instruct_Unsloth_merged_16bit | 1fcf14c5b4d9 | insufficient-evidence | -2.8, 1.6 | 8.1 | 168/0/1/0 | grid 1 | 19.0 |
| HuggingFaceTB/SmolLM-135M | 1d461723eec6 | no-evidence | -0.6, 0.9 | 32.6 | 0/211/0/0 | - | 17.1 |
| HuggingFaceTB/SmolLM-360M | 59f7ef243ee0 | no-evidence | -0.4, -2.5 | 56.1 | 0/225/0/0 | - | 30.3 |
| HuggingFaceTB/SmolLM2-135M-Instruct | 12fd25f77366 | no-evidence | 1.4, 0.6 | 32.5 | 211/0/0/0 | - | 14.5 |
| HuggingFaceTB/SmolLM2-135M | 93efa2f097d5 | no-evidence | 1.0, -1.5 | 32.6 | 211/0/0/0 | - | 14.3 |
| HuggingFaceTB/SmolLM2-360M-Instruct | a10cc1512eab | no-evidence | -2.5, -1.8 | 56.0 | 225/0/0/0 | - | 25.7 |
| HuggingFaceTB/SmolLM2-360M | f8027fd0eaee | no-evidence | -1.1, 0.3 | 56.1 | 225/0/0/0 | - | 29.5 |
| LiquidAI/LFM2-350M | f37d3f5c8c54 | no-evidence | -0.6, -1.0 | 53.5 | 93/0/0/0 | ungrouped 1 | 16.1 |
| NyXCyber/qwen2.5-0.5b-jetson-math-distill | b334d733247e | insufficient-evidence | -2.8, -2.0 | 7.5 | 168/1/0/0 | peer 2, ungrouped 1 | 25.7 |
| Qwen/Qwen1.5-0.5B | 8f445e3628f3 | insufficient-evidence | -2196.1, -1.2 | 55.6 | 169/0/0/0 | ungrouped 1 | 26.3 |
| Qwen/Qwen2-0.5B | 91d2aff3f957 | insufficient-evidence | -2724.8, -9.8 | 59.9 | 169/0/0/0 | - | 20.9 |
| Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4 | c34a4a91629f | insufficient-evidence | 0.0, 0.0 | 0.0 | 0/1/0/0 | ungrouped 1 | 2.7 |
| Qwen/Qwen2.5-0.5B-Instruct | 7ae557604adf | no-evidence | -2.6, -2.7 | 59.6 | 169/0/0/0 | ungrouped 1 | 20.3 |
| Qwen/Qwen2.5-0.5B | 060db6499f32 | insufficient-evidence | -3073.5, -4.4 | 60.0 | 169/0/0/0 | ungrouped 1 | 20.9 |
| Qwen/Qwen2.5-Coder-0.5B-Instruct | ea3f2471cf1b | no-evidence | -1.6, -3.0 | 59.8 | 169/0/0/0 | ungrouped 1 | 19.4 |
| Qwen/Qwen2.5-Coder-0.5B | 8123ea2e9354 | insufficient-evidence | -171.4, -2.7 | 65.6 | 169/0/0/0 | - | 20.9 |
| Qwen/Qwen3-0.6B-Base | da87bfb608c1 | insufficient-evidence | -88.1, -0.2 | 70.3 | 197/0/0/0 | ungrouped 1 | 29.6 |
| Qwen/Qwen3-0.6B | c1899de289a0 | no-evidence | -1.4, -1.6 | 62.2 | 197/0/0/0 | - | 28.1 |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | fe8a4ea1ffed | no-evidence | -0.2, -1.9 | 96.7 | 156/0/0/0 | ungrouped 1 | 28.6 |
| allenai/OLMo-2-0425-1B | a1847dff3500 | insufficient-evidence | 0.0, 0.0 | 0.0 | 0/0/114/0 | grid 114 | 67.2 |
| apple/OpenELM-270M | e2b9003235d5 | insufficient-evidence | 0.0, 0.0 | 0.0 | 0/0/65/0 | grid 65 | 18.8 |
| bigscience/bloom-560m | ac2ae5fab2ce | insufficient-evidence | -3.5, -1.9 | 7.1 | 97/0/0/0 | - | 18.1 |
| distilbert/distilgpt2 | 2290a62682d0 | insufficient-evidence | 0.0, 0.0 | 0.0 | 0/6/24/2 | grid 24 | 7.4 |
| facebook/MobileLLM-125M | see text | not scanned (no safetensors file) | | | | | |
| facebook/opt-125m | 27dcfa74d334 | not scanned (no safetensors file) | | | | | |
| Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-fp16.gguf | see text | insufficient-evidence | -321.8, -3.6 | 7.4 | 144/2/24/0 | grid 24, ungrouped 2 | 28.3 |
| Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q8_0.gguf | see text | insufficient-evidence | 0.0, 0.0 | 0.0 | 0/0/0/0 | - | 0.3 |
| bartowski/SmolLM2-135M-Instruct-GGUF/SmolLM2-135M-Instruct-f16.gguf | see text | no-evidence | 1.4, 0.6 | 32.5 | 0/211/0/0 | - | 22.5 |
| ggml-org/SmolLM2-135M-GGUF/SmolLM2-135M-BF16.gguf | see text | no-evidence | 1.0, -1.5 | 32.6 | 211/0/0/0 | - | 18.5 |
| google/flan-t5-base | 7bcac572ce56 | insufficient-evidence | 0.0, 0.0 | 0.0 | 0/0/207/11 | grid 207 | 53.9 |
| google/flan-t5-small | 0fc9ddf78a1e | insufficient-evidence | 0.0, 0.0 | 0.0 | 0/0/124/22 | grid 124 | 17.1 |
| google/gemma-3-270m | see text | not scanned (no safetensors file) | | | | | |
| h2oai/h2o-danube3-500m-base | 0ac6d9d2999a | no-evidence | 0.5, -3.3 | 64.5 | 114/0/0/0 | ungrouped 2 | 28.6 |
| ibm-granite/granite-4.0-350m | bd8a1497065c | no-evidence | -3.7, -2.3 | 49.0 | 169/0/0/0 | - | 29.9 |
| leonidas123/smollm2-135m-math-lora-v1-merged | e92597e280b8 | no-evidence | -1.2, -0.8 | 32.5 | 211/0/0/0 | - | 23.4 |
| mergekit-community/Qwen2.5Minus2-0.5B-Instruct | 03f7e45949dc | insufficient-evidence | -8562.7, -1363.3 | 68.6 | 169/0/0/0 | ungrouped 1 | 21.4 |
| microsoft/DialoGPT-small | 49c537161a45 | insufficient-evidence | -2.5, -0.8 | 3.7 | 51/12/0/0 | - | 7.9 |
| microsoft/phi-1 | d4c0adcb065e | no-evidence | -4.1, 0.6 | 14.1 | 146/0/0/0 | - | 28.3 |
| nickypro/tinyllama-15M | a97e01fa7d54 | insufficient-evidence | -14.8, -26.1 | 0.9 | 43/0/0/0 | ungrouped 1 | 1.0 |
| openai-community/gpt2-medium | 6dcaa7a952f7 | insufficient-evidence | 0.0, 0.0 | 0.0 | 0/24/97/1 | grid 97 | 23.5 |
| openai-community/gpt2 | 607a30d783df | insufficient-evidence | 0.0, 0.0 | 0.0 | 0/12/48/2 | grid 48 | 10.2 |
| roneneldan/TinyStories-33M | 2ad0a164221b | not scanned (no safetensors file) | | | | | |
| saidutta69/Qwen2.5-0.5B-Instruct-heretic | 2bd4bb85bb39 | no-evidence | -1.2, -2.4 | 59.6 | 169/0/0/0 | ungrouped 1 | 18.7 |
| saidutta69/SmolLM2-135M-Instruct-heretic | 11513fb0c008 | no-evidence | 1.9, 0.5 | 32.5 | 211/0/0/0 | - | 16.7 |
| sallani/EUAIAct-Qwen2.5-0.5B-Edge | 04524ad173bf | insufficient-evidence | -4429.7, -869.2 | 63.5 | 169/0/0/0 | peer 14, ungrouped 1 | 18.9 |
| stabilityai/stablelm-2-1_6b | f499ead74c53 | no-evidence | 0.9, -1.8 | 111.4 | 170/0/0/0 | - | 34.1 |
| tiiuae/falcon-rw-1b | e4b9872bb803 | not scanned (no safetensors file) | | | | | |
| vonjack/SmolLM2-135M-Merged | afe5169a793d | insufficient-evidence | -320.6, -133.6 | 32.6 | 211/0/0/0 | peer 2 | 17.0 |
| vonjack/SmolLM2-360M-Merged | 6798baca8f30 | insufficient-evidence | -610.0, -294.0 | 56.1 | 225/0/0/0 | peer 2 | 25.2 |
| yoshitomo-matsubara/smollm2_135m_from_smollm2_1_7b-alpaca-onpd | cde05a7eec18 | insufficient-evidence | 0.0, 0.0 | 0.0 | 0/0/183/28 | grid 183 | 21.1 |

Totals: `watermark-evidence` 0, `no-evidence` 24, `insufficient-evidence`
33, not scanned 5 (repos without a safetensors file).

## Held-out models (downloaded after the thresholds were fixed, scored once)

| Model | Revision | Verdict | Pooled z (pair on bit 0, pair on bit 1) | Power | Grid native/coarse/mixed/none | Anomalies | Seconds |
|---|---|---|---|---|---|---|---|
| EleutherAI/pythia-1b | f73d7dcc545c | no-evidence | -0.3, -2.6 | 89.9 | 0/66/0/0 | - | 27.6 |
| HuggingFaceTB/SmolLM-1.7B | d7449ff7241c | no-evidence | -2.8, -3.0 | 127.4 | 0/169/0/0 | - | 63.2 |
| HuggingFaceTB/SmolLM2-1.7B | effd688a1292 | no-evidence | -1.9, -1.8 | 127.2 | 169/0/0/0 | - | 34.2 |
| LiquidAI/LFM2-700M | 86f49fc9a380 | insufficient-evidence | -767.8, -52.6 | 103.6 | 93/0/0/0 | ungrouped 1 | 16.4 |
| Qwen/Qwen2.5-1.5B-Instruct | 989aa7980e4c | insufficient-evidence | -16.7, -3.8 | 113.3 | 197/0/0/0 | ungrouped 1 | 30.3 |
| Qwen/Qwen3-1.7B | 70d244cc86cc | no-evidence | -1.6, -2.8 | 112.4 | 197/0/0/0 | ungrouped 1 | 37.1 |
| TinyLlama/TinyLlama_v1.1 | ff3c701f2424 | not scanned (no safetensors file) | | | | | |
| bigcode/tiny_starcoder_py | 8547527bef0b | no-evidence | 1.1, -1.5 | 34.7 | 0/82/0/0 | - | 14.6 |
| deepseek-ai/deepseek-coder-1.3b-base | c919139c3a9b | not scanned (no safetensors file) | | | | | |
| h2oai/h2o-danube3-500m-chat | c202f976c268 | insufficient-evidence | -0.6, -3.8 | 67.6 | 114/0/0/0 | peer 2, ungrouped 2 | 19.0 |
| microsoft/phi-1_5 | 77aa61eeac94 | no-evidence | -4.6, -0.3 | 14.1 | 146/0/0/0 | - | 28.8 |
| tiiuae/Falcon3-1B-Base | cb37ef3559b1 | insufficient-evidence | -41.1, -43.3 | 219.1 | 128/0/0/0 | ungrouped 1 | 29.9 |
| unsloth/Llama-3.2-1B | 9535bd9b1d1d | no-evidence | -1.5, -4.7 | 98.5 | 113/0/0/0 | - | 21.7 |

Totals: `watermark-evidence` 0, `no-evidence` 7, `insufficient-evidence`
4, not scanned 2.

## Findings

- **Preliminary, and contradicted on new models (file 90 §5).** No checkpoint of this zoo was
  called `watermark-evidence`: 0 of 57 scanned in the
  development zoo (in-sample) and 0 of 11 scanned held-out. With 0 of 11, the one-sided 95%
  upper bound on the held-out false-positive rate is 24%, so this does not establish a low rate.
  The independent review then scored 28 public checkpoints that are not in this file, with the
  same code and thresholds: 3 were called `watermark-evidence` (`unsloth/gemma-3-270m-it`,
  `unsloth/gemma-3-1b-it`, `h2oai/h2o-danube2-1.8b-base`), 17 `no-evidence`, 8
  `insufficient-evidence`. That is 3 of 28 (exact 95% interval 2% to 28%); nobody is known to have
  watermarked these three. The detector also calls unmarked SmolLM2-135M `watermark-evidence`
  after integer quantisation, after magnitude pruning at 30% or more, and after its own
  sanitiser. See "Reviewer addendum" below.
- **Negative.** The detector abstains on 33 of 57 development and 4 of 11 held-out clean models.
  Causes: float32 or mixed-grid storage (gpt2, gpt2-medium, distilgpt2, flan-t5, OLMo-2,
  OpenELM, a distilled SmolLM2, a task-arithmetic merge), too little power (pythia up to 410m,
  bloom-560m, DialoGPT, tinyllama-15M), and strong natural pair statistics.
- **Preliminary.** Several official base checkpoints carry pair statistics far beyond any fixture:
  Qwen2.5-0.5B (pooled z -3073), Qwen2-0.5B (-2725), Qwen1.5-0.5B (-2196), Qwen2.5-Coder-0.5B
  (-171), Qwen3-0.6B-Base (-88), LFM2-700M (-768), Falcon3-1B-Base (-41), and merges
  (mergekit Qwen2.5Minus2 -8563, SmolLM2 merges -321 and -610). Their Instruct siblings are
  ordinary (|z| < 3). The sign is negative (odd codes in excess), the opposite of what LSB
  replacement produces, and we attribute it to how the float32 weights were cast to bf16 or
  merged. We did not verify that explanation against any training code. This is why negative pair
  statistics never count as watermark evidence, and it means a mark that only pushes parity in
  that direction would be reported as `insufficient-evidence`.
- **Preliminary.** Fine-tunes, LoRA merges and abliterated ("heretic") copies of SmolLM2 and
  Qwen2.5-Instruct that are entirely on the bf16 grid score `no-evidence` (6 community models). Two other
  fine-tunes abstain, one for a single mixed-grid tensor and one for two peer anomalies. No
  fine-tune triggered `watermark-evidence`.
- **Negative.** GGUF Q8_0 tensors are not decoded, so quantised GGUF files return
  `insufficient-evidence` with zero tensors analysed. The GPTQ Int4 safetensors file exposes one
  float tensor. Integer-quantised checkpoints are outside this detector. Corrected in file 90:
  this holds only while the integers are stored as integers. The same weights dequantised and
  saved as bf16 safetensors are called `watermark-evidence` (addendum below).
- **Note on the "Pooled z" column (file 90 §2).** The two numbers are `analysis.pooled_z`: the
  pooled pair statistic on the lowest bit and the same statistic on the second bit. An earlier
  header called the second number "serial"; it is not the serial test. `detect.py` calls the
  second bit a control, but `to_evidence` takes the larger of the two as evidence, so a positive
  value on the second bit alone gives `watermark-evidence` (it does for `unsloth/gemma-3-270m-it`).

## Reviewer addendum (independent review, file 90)

Added by the review session, which wrote none of the detector. Detector code and thresholds are
unchanged (same tree as `devin/1796912764-toolkit`). Commands and full numbers are in
[90](90-scientific-review.md) §5 and §6.

**Negative: `watermark-evidence` on public checkpoints not in this file.** 3 of 28.

| Model | Revision | Pooled z (bit 0, bit 1) | Power | What fired |
|---|---|---|---|---|
| unsloth/gemma-3-270m-it | 23cf460f6bb1 | -32.3, 23.2 | 26.8 | pooled pair z on bit 1 (23.2 >= 5); 3 tensors with pair z up to 40.5 |
| unsloth/gemma-3-1b-it | 5b11413a10db | -447.3, -70.1 | 73.1 | 24 tensors with pair z up to 253.7; two roles (k_proj, v_proj) pooled z 58.6 and 60.4 |
| h2oai/h2o-danube2-1.8b-base | a038fb5d19a0 | -7.7, -6.2 | 129.1 | 22 tensors with pair z up to 33.5 |

The pooled statistic on the lowest bit is negative in all three, which this file says "never
counts as watermark evidence". The verdict comes from single tensors and from the second bit.
The two Gemma repositories are third-party mirrors; whether Google's own files behave the same
was not checked (they are gated).

**Negative: `watermark-evidence` on unmarked SmolLM2-135M after ordinary processing.**

| Processing (`llmscan run ...`) | NLL change (nats/token) | Verdict | p-value reported | Pooled z (bit 0, bit 1) | What fired |
|---|---|---|---|---|---|
| none | 0 | no-evidence | - | 1.0, -1.5 | - |
| `compress.quantize grid=int8_row` | +0.018 | watermark-evidence | 0.0 | 127.7, 87.4 | pooled pair; 58 tensors pair; 7 roles; 208 tensors serial |
| `compress.quantize grid=int4_row` | +1.48 | watermark-evidence | 0.0 | 1477.3, 1280.3 | pooled pair; 54 tensors pair; 7 roles; 210 serial |
| `compress.quantize grid=q8_0` | +0.006 | watermark-evidence | 7.5e-276 | -98.1, 31.5 | pooled pair on bit 1; 162 serial |
| `compress.quantize grid=q4_0` | +0.44 | watermark-evidence | 0.0 | -1091.1, -6.1 | 210 serial |
| `compress.quantize grid=nf4` | +0.28 | watermark-evidence | 0.0 | -92.7, 8.7 | pooled pair on bit 1; 210 serial |
| `compress.quantize grid=int8` | +0.023 | watermark-evidence (after the formatting fix in `c601381`; before it the detector raised `TypeError` in `to_evidence`) | 0.0 | -83.3, 771.2 | pooled pair on bit 1; 14 pair, 3 role groups, 14 serial |
| `compress.quantize grid=f16` or `bf16` | 0 | no-evidence | - | 1.0, -1.5 | - |
| `compress.prune sparsity=0.1` | +0.09 | no-evidence | - | 1.5, -1.4 | - |
| `compress.prune sparsity=0.3` | +0.96 | watermark-evidence | 2.0e-136 | 2.4, 1.8 | 14 tensors serial (max z 25.1) |
| `compress.prune sparsity=0.5` | +3.90 | watermark-evidence | 7.6e-286 | 2.1, 0.8 | 64 tensors serial (max z 36.3) |
| `watermark.blind_stat_sanitize` (defaults) | -0.002 | watermark-evidence | 2.9e-194 | 29.9, -1.5 | pooled pair; 5 roles |
| `watermark.blind_stat_sanitize low_bits=3 permute=false` | +0.022 | watermark-evidence | 0.0 | 29.9, 60.7 | pooled pair on bits 0 and 1; 5 roles |
| `watermark.blind_stat_sanitize low_bits=0` (permutation only) | 0 | no-evidence | - | 1.0, -1.5 | - |
| `watermark.blind_stat_sanitize low_bits=0 permute=false noise=0.01` | +0.016 | no-evidence | - | -1.3, -0.1 | - |

Why each fires:

- Dequantised integers. A row or block holds at most 255 (or 15) distinct values, so most 16-bit
  codes are empty and a few hold many values. The pair statistic assumes that the count of
  values per code changes smoothly from one code to the next; a lattice breaks that in either
  direction, with a size that grows with the number of values. The serial test also fires, and not
  because of zeros (in `model.layers.7.self_attn.q_proj.weight`, lag z of the lowest bit is 24.4
  for `int8_row`, 20.2 for `q8_0`, 217 for `q4_0`, and the same or larger with zeros left
  out). Our reading, not verified further: all values of a row or block are integer multiples of
  one step, so the lowest stored bit is a fixed function of a small integer and of that row's
  step, and its frequency differs from row to row; bits within a row then agree more often
  than independent bits would.
- Pruning. Pruned entries are stored as code 0, whose lowest bit is 0. The serial test reads the
  lowest bit of every stored code, zeros included. Small weights cluster in some columns (in
  the top-scoring tensor, `model.layers.7.self_attn.q_proj.weight` at sparsity 0.3, the share of
  zeros per column runs from 22% to 75%), so the zero pattern is serially correlated: lag z of
  the lowest bit is 2.2 before pruning, 25.1 after, and 2.1 after when the zeros are left out.
- The sanitiser. `low_bits=1` replaces the lowest mantissa bit by random bits. That is the
  operation the pair test was built to find, so the detector reports it at rate 0.92.

**What the detector's null hypothesis is.** The p-value is a Gaussian tail of the largest z,
times the number of tests. It is computed under this null: within a binade, the number of values
per 16-bit code is a smooth (locally linear) function of the code with Poisson scatter, except
for an excess of even codes, and the lowest bits of neighbouring stored values are independent.
It is not "the checkpoint carries no watermark". The null is rejected by a watermark that
overwrites low bits, and equally by: values that sit on a lattice coarser than the float grid
(integer quantisation, NF4, any codebook); exact zeros or other repeated values in a spatial
pattern (pruning, masking, tied or untrained rows); any overwrite of low bits whatever its
purpose (this module's sanitiser, noise injected below the last bit); and whatever in their
history gives the Gemma 3 and Danube 2 files single tensors with positive pair statistics
(cause not established). `watermark-evidence` therefore means "the low bits of this file were
not left as plain rounding of smoothly distributed weights leaves them". It does not identify a
watermark, and its p-value is not the probability of that reading under "no watermark".
