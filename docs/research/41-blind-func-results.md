# 41. Blind structural/functional analysis: results (Team D2)

Status: development-fixture results. **No sealed blind evaluation has been run**; nothing here is
independently validated, and every operation stays `experimental=True`.
Hypotheses and predictions: file 40 (committed in `35fd0b1`, before any detector code).
Limits and theory: file 42.

## Setup

- Hardware: 8-core Intel Xeon VM, 31 GiB RAM, no GPU. torch 2.15.0+cpu, transformers 5.27.0.
- Models: public Hugging Face checkpoints, revisions pinned in
  `src/llmscan/watermark/blind_func/experiments/revisions.json`.
- Scripts: `src/llmscan/watermark/blind_func/experiments/` (paths inside are the author's; see its README).
- Fixtures: `blind_func/devfix.py`, written by the same team that wrote the detectors. They are
  development fixtures, not an evaluation set.
- Capability: perplexity, KL and top-1 agreement on the first 16 x 256 tokens of WikiText-2 raw test.

Fixture schemes:

| Scheme | Kind | What it writes |
|---|---|---|
| `perm` | invented | 64 bits in the order of MLP neuron pairs |
| `scale` | invented | 64 bits as `exp(+/-eps)` up/down rescaling of gated-MLP neurons, `rep` neurons per bit |
| `uchida` | published (Uchida et al. 2017), applied post hoc | 64 bits readable through a secret random projection of 4 `down_proj` matrices |
| `spread` | published idea (Cox et al. 1997) | keyed +/-1 pattern of relative amplitude `alpha` added to 4 `down_proj` matrices |
| `inert` | invented | 64 bits in 8 embedding rows of ids the tokenizer cannot produce, at norm `beta` x typical row norm |
| trigger fingerprint | published idea (instructional fingerprinting, Xu et al. 2024) | 12 random tokens -> `" 0x5EED-7731."`, 40 fine-tuning steps |

## E1. Natural scale-gauge balance of public checkpoints (Preliminary)

`r_i = log|up_i| - log|down_:,i|` per MLP neuron, per layer. On 26 development checkpoints:
layer MAD 0.01-0.12; outliers concentrate in the weakest neurons; within one model the layer medians
stay within 0.3 of each other. The absolute level is not universal: about 0 for Llama, Qwen, SmolLM,
and +0.6 to +1.2 for Gemma 3 270M. P2a's assumption "balanced around 0" is false for Gemma.

## E2. False positives on clean public checkpoints

Command: `python experiments/heldout.py experiments/batchN.txt` (runs `watermark.blind_func_scan`).
"Evaluable" counts checkpoints where the gauge detector gave a verdict other than
`insufficient-evidence` or an error. Three batch-1 models (SmolLM2-135M, Qwen2.5-0.5B, pythia-70m)
sit under directory names the script does not look for and were scanned by hand (E3).

| Detector version | Set | Role | Checkpoints | Evaluable | `watermark-evidence` |
|---|---|---|---|---|---|
| gauge v1 | batch 2 (+2 without safetensors) | held out | 24 | 20 | 3: `unsloth/gemma-3-270m-it`, `Locutusque/TinyMistral-248M`, `Aculi/Tinyllama-2B` |
| gauge v2 | batch 1 | development | 26 | 21 | 0 |
| gauge v2 | batch 2 | **used to design v2**, no longer held out | 22 | 20 | 1: `Aculi/Tinyllama-2B` |
| gauge v2 | batch 3 | held out | 24 | 19 | 0 |

- **Negative**: gauge v1 failed P2a (3/20 = 15% > 10%) on its first held-out set. Its threshold on
  the absolute layer median was fitted to Llama/Qwen-like families.
- v2 compares each layer's median with the model's other layers (limit 0.5). **Preliminary**: 0/19 on
  batch 3. Batch 3 is weaker evidence than its size suggests: many entries are re-uploads or light
  fine-tunes of the same bases (identical gauge scores, e.g. 0.5521 for four SmolLM2-360M variants).
  Distinct weight sets in batch 3 number about 12. With 0 of ~12, the 95% upper bound on the
  false-positive rate is about 22%.
- **Negative, kept**: `Aculi/Tinyllama-2B` (a 44-layer merge) is still flagged by v2. Layers 16-37
  have median +3.5 to +3.8 and MAD 0.2-0.3; the rest sit at 0.0 with MAD 0.01. The detector reports a
  real structural anomaly; its cause is a merge of differently parameterized models, which the
  Evidence lists as an alternative. We did not tune it away.
- Precisions covered: F32, F16, BF16. Not covered: GGUF (error: no .safetensors), bitsandbytes 4-bit
  (`U8`) and FP8 (`F8_E4M3`): gauge returns `insufficient-evidence`.
- The inert-row detector returned `no-evidence` on every clean checkpoint with >= 8 unreachable
  rows (Qwen2.5, Qwen3, DeepSeek-R1-Distill, pythia, stablelm; 23 across the three batches, 11 of
  them outside development) after one development fix (a distance floor for collapsed rows; before
  it, a Qwen3 and a DeepSeek checkpoint were flagged). P3a holds on these, with the floor fitted on some of the same models. It is
  `insufficient-evidence` for Llama, SmolLM, TinyLlama, Gemma, danube (no unreachable rows).
- Peak RSS of the whole scan loop: 356 MiB (largest model 3.9 GB on disk); 0.4-5 s per checkpoint.

## E3. Detection on development fixtures

Scale mark, `python experiments/sweep_scale.py` (eps in units of the layer MAD `s`; owner BER 0.0 in every row):

| Model | rep | eps = 0.5s | 1s | 2s | 3s | 4s | 6s | 10s |
|---|---|---|---|---|---|---|---|---|
| SmolLM2-135M | 8 | miss | miss | miss | hit, 6/8 | hit, 8/8 | hit, 8/8 | hit, 8/8 |
| Qwen2.5-0.5B | 8 | miss | miss | hit, 6/8 | hit, 8/8 | hit, 8/8 | hit, 8/8 | hit, 8/8 |
| both | 1 | miss | miss | miss | miss | miss | miss | miss |

("n/8" = marked tensors among the 8 highest-localization tensors.)
- P2b **refuted in part**: at eps = 2s the mark is found on one of two models, and never with one
  neuron per bit, at any amplitude up to 10s. A mark must move a population (>= 2% of a layer's
  ordinary-strength neurons) to be seen. The "invisible at <= 0.5s" half holds.

Other schemes through `watermark.blind_func_scan` (SmolLM2-135M unless noted):

| Fixture | Owner's verifier | Scan verdict |
|---|---|---|
| `perm` | BER 0.00 | no-evidence (score identical to clean, 0.2431) |
| `uchida` | BER 0.00 | no-evidence (0.2431) |
| `spread` alpha 0.02 / 0.1 | z = 1880 / 1881 | no-evidence (0.2431) |
| `inert` on Qwen2.5-0.5B, beta 0.005 / 0.02 | BER 0.00 | no-evidence |
| `inert` on Qwen2.5-0.5B, beta 0.05 / 0.2 / 0.5 | BER 0.00 | watermark-evidence (score 1.15 / 4.61 / not recorded), the 8 rows listed |
| `inert` on pythia-70m, beta 0.2 / 0.5 | BER 0.00 | no-evidence |

- P1a holds (permutation is invisible, by symmetry).
- P3b **refuted**: detection needs the written rows to stand out from the other unreachable rows.
  Qwen's are collapsed to a point, so anything above 5% of a row norm shows; pythia-70m's are
  spread like ordinary rows and hide the mark. Writing at "natural inert-row norm" on Qwen means
  beta near 0, which is missed.
- **Negative**: Uchida-style and spread-spectrum marks in ordinary weights are not detected by
  anything we built.

## E4. Canonicalization as removal (SmolLM2-135M)

Command: `python experiments/exp_removal.py SmolLM2-135M`. Clean perplexity 25.447.

| Fixture | Verifier before | Scan before | Verifier after `watermark.canonicalize` | Same verifier with alignment to the owner's copy | KL / top-1 vs marked |
|---|---|---|---|---|---|
| perm | BER 0.000 | no-evidence | BER 0.562 | not re-measured | 7.9e-5 / 0.994 |
| scale 4s | BER 0.000 | evidence 3.69 | BER 0.391 | not built | 7.9e-5 / 0.993 |
| scale 1s | BER 0.000 | no-evidence | BER 0.391 | not built | 7.9e-5 / 0.993 |
| uchida | BER 0.000 | no-evidence | BER 0.562 | BER 0.000 | 8.0e-5 / 0.994 |
| spread 0.02 | z 1880 | no-evidence | z -0.4 | z 1873 | 7.9e-5 / 0.996 |
| spread 0.1 | z 1881 | no-evidence | z -0.3 | z 1876 | 8.0e-5 / 0.996 |

- P1b, P2c: positional verifiers fall to chance (0.39-0.56 BER). The fp32 in-memory logit change is
  2e-4 (< 1e-3), but the checkpoint is stored in bf16 and re-rounding gives KL 8e-5 nats/token,
  perplexity 25.437 vs 25.447, top-1 agreement 0.993. The "max |logit change| < 1e-3" prediction
  **fails for the written bf16 file** (max 1.66 on SmolLM2-135M, 0.41 on Qwen2.5-0.5B).
- P1c holds for Uchida and spread: an owner who aligns to their own copy reads the mark at full
  strength. **Canonicalization is not removal of a value-space mark.**
- Side effect: the gauge score of a canonicalized checkpoint rises from 0.24 to 0.54. Exact balance
  is itself not a natural state, so a canonicalized checkpoint is recognizable as processed.
- Function preservation was also checked on random Llama (GQA), Qwen2 (biases) and GPT-NeoX models
  (`tests/test_blind_func_runtime.py`). Real-model coverage: SmolLM2-135M and Qwen2.5-0.5B only.

## E5. Gradient stationarity on generic text (Negative)

`python experiments/exp_station.py`: split-half gradient agreement on 96 x 128 WikiText tokens,
4 marked and 4 control `down_proj` tensors.

| Tensor | clean | uchida | spread 0.02 | spread 0.1 |
|---|---|---|---|---|
| marked, layer 0 | 0.0262 | 0.0263 | 0.0263 | 0.0261 |
| marked, layer 7 | 0.0234 | 0.0234 | 0.0235 | 0.0234 |
| marked, layer 14 | 0.0323 | 0.0323 | 0.0323 | 0.0321 |
| marked, layer 21 | 0.0354 | 0.0354 | 0.0355 | 0.0359 |
| control, layer 19 | 0.1040 | 0.1040 | 0.1041 | 0.1038 |

P4b **refuted** at the amplitudes tested (0.02 and 0.1; 0.25 was not run): the marked tensors are
unchanged to the third decimal, and clean tensors differ from each other by 5x. Pretrained
checkpoints are not at a stationary point of WikiText loss, so there is no baseline to depart from.
H6 (self-sampled gradients) was not tested separately.

## E6. Noise as blind removal (Negative)

`python experiments/exp_noise.py`. Noise on all 2-D non-embedding weights of SmolLM2-135M;
Fisher diagonal from 48 self-samples (no external data).

| Noise | Relative size | KL | Perplexity (clean 25.45) | Uchida BER | Spread z |
|---|---|---|---|---|---|
| isotropic | 0.03 | 0.054 | 27.2 | 0.000 | 1057 |
| isotropic | 0.10 | 0.45 | 41.3 | 0.000 | 377 |
| isotropic | 0.20 | 2.29 | 267 | 0.000 | 192 |
| isotropic | 0.30 | 5.90 | 10,275 | 0.000 | 129 |
| Fisher-shaped | 0.015 | 0.011 | 25.9 | 0.000 | 1493 |
| Fisher-shaped | 0.044 | 0.106 | 28.9 | 0.000 | 754 |
| Fisher-shaped | 0.088 | 0.49 | 43.3 | 0.000 | 403 |
| Fisher-shaped | 0.146 | 2.06 | 216 | 0.000 | 245 |

P5a **refuted**: the model is destroyed before either verifier fails, and Fisher shaping gives no
advantage at matched KL. P5b was not run.

## E7. Random-prompt attractor probe

Statistic: fraction of 512 random 12-token prompts whose greedy 12-token continuation is the single
most common one. `python experiments/exp_fp.py probe ...` and `llmscan run watermark.blind_attractor`.

| Checkpoint | Top-continuation fraction | Verdict (limit 0.15) |
|---|---|---|
| SmolLM2-135M + naive trigger fingerprint | 0.369 | watermark-evidence; the string shown is the secret response |
| SmolLM2-135M + fingerprint trained with negative examples | 0.037 | no-evidence (owner's trigger still works) |
| clean, 11 development checkpoints (v1) | 0.010-0.059 | no-evidence |
| clean, 10 held-out checkpoints (v1, through the op) | 0.012-0.098, and 0.209 for `unsloth/gemma-3-270m` | 9 no-evidence, **1 false positive** |
| `unsloth/gemma-3-270m`, `-it`, TinyMistral-248M, llama-160m (v2) | 0.002, 0.002, 0.016, 0.059 | no-evidence |
| SmolLM2-135M + naive fingerprint (v2) | 0.369 | watermark-evidence |

- **Negative**: probe v1 flagged clean Gemma 3 270M on first contact (1/10 held out). Its most common
  continuation was 24 newlines, a decoding loop. v2 ignores continuations with fewer than 3 distinct
  tokens. v2 was designed on that failure and has **no held-out false-positive measurement**; a
  fingerprint whose response repeats one token is now missed by construction.
- Cost: 6-50 s and 0.6-4.9 GB RSS per model (135M-600M parameters, fp32 on CPU).

- P7a: 1 fixture, not the 3 predicted; **Preliminary**. P7b holds on its one fixture. P7c holds.
- The limit 0.15 was set after seeing the 11 clean development values (max 0.059). Under v2 the highest clean value seen is 0.059.
- The probe does no optimization over inputs. Gradient-based trigger search was not built.

## Scorecard against file 40

| Prediction | Outcome |
|---|---|
| P1a | holds on fixtures |
| P1c | holds for uchida and spread; not re-measured for perm |
| P1b | holds for the verifier; logit bound fails on bf16 files |
| P2a | failed for v1 (3/20); v2 0/19 on a held-out set with many near-duplicates |
| P2b | partly refuted (needs rep >= 8 and eps >= 2-3s) |
| P2c | holds in fp32 memory, fails on bf16 files |
| P3a | holds on 23 clean checkpoints after one development fix |
| P3b | refuted (depends on how the clean unreachable rows are distributed) |
| P3c | not tested (no row-reset edit was built) |
| P4a, P4c | not tested |
| P4b | refuted |
| P5a | refuted |
| P5b, P6 | not tested |
| P7a-c | consistent, on one fixture each |
| H8 | consistent: the same factor on every layer changes no verdict (unit test) |

## Not done

- Sealed blind evaluation: no blind checkpoints were received. No calibration of confidence
  (`Evidence.confidence` and `p_value` are left empty on purpose), no held-out watermark families.
- Fixtures on a second architecture family beyond SmolLM2/Qwen2.5 for removal; nothing above 2B parameters.
- Removal of inert-row marks; removal of behavioural fingerprints.
- GGUF and integer-quantized checkpoints.
