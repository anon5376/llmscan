# 33. Blind statistical detector: false positives on clean public checkpoints

Status: development zoo (thresholds were tuned on it) plus 13 held-out models scored once.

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

| Model | Revision | Verdict | Pooled z (pair, serial) | Power | Grid native/coarse/mixed/none | Anomalies | Seconds |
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

| Model | Revision | Verdict | Pooled z (pair, serial) | Power | Grid native/coarse/mixed/none | Anomalies | Seconds |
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

- **Preliminary.** No clean checkpoint was called `watermark-evidence`: 0 of 57 scanned in the
  development zoo (in-sample) and 0 of 11 scanned held-out. With 0 of 11, the one-sided 95%
  upper bound on the held-out false-positive rate is 24%, so this does not establish a low rate.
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
  float tensor. Integer-quantised checkpoints are outside this detector.
