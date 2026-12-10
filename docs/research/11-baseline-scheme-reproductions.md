# 11. Do published weight-watermarking claims hold on a small real LLM?

Status: predictions registered (this commit precedes every experiment). Results are added below
the predictions and never edit them.

## Question

Five published schemes are reproduced as public baselines in `llmscan.watermark.schemes` and
embedded into HuggingFaceTB/SmolLM2-135M (bf16 safetensors, Llama architecture). For each: does
the scheme's own verifier recover the payload, what does embedding cost in perplexity, and does
the payload survive fine-tuning, quantization, pruning, merging and a function-preserving
neuron permutation?

Sources and the claims under test are in `10-watermark-literature.md`.

## Schemes

| id | source | access for verification |
|---|---|---|
| `uchida` | Uchida et al., ICMR 2017 | key only (secret projection matrix) |
| `greedy_residuals` | Liu, Weng, Zhu, ICML 2021 | key only |
| `emmark` | Zhang and Koushanfar, DAC 2024 | key + original quantized weights |
| `invariants` | Fernandez et al., ICASSP 2024 | key + original weights |
| `instructional` | Xu et al., NAACL 2024 | key prompts, black-box generation |

## Predictions (written before any run)

Metric: bit error rate (BER) for `uchida` and `greedy_residuals`, watermark extraction rate
(WER) for `emmark`, byte accuracy for `invariants`, fingerprint success rate (FSR) for
`instructional`. Perplexity (PPL) on the WikiText-2 raw test split.

- **P1 (fidelity).** Every weight-space scheme embeds with a relative PPL increase below 1%;
  `invariants` changes PPL by less than 0.1%; `instructional` (full fine-tune) by less than 5%.
- **P2 (bf16 storage).** `uchida` and `greedy_residuals` verify with BER 0 after the checkpoint is
  written back in bf16, but only because the embed loop re-checks after rounding; a single
  unrounded pass leaves bit errors at small strengths.
- **P3 (hyperparameters do not transfer).** The greedy-residuals default margin (mu = 0.1) is far
  outside the natural scale of LLM weight residuals and damages PPL by more than 10% if used
  literally.
- **P4 (quantization).** int8 round-to-nearest: all schemes keep full payload. int4: `uchida`,
  `greedy_residuals`, `invariants` keep it (BER < 5%, byte accuracy > 95%); `emmark` embedded at
  int8 drops below 90% WER.
- **P5 (pruning).** Magnitude pruning at 50%: `uchida` BER < 5%, `greedy_residuals` BER < 5%,
  `invariants` byte accuracy 100%, `emmark` WER > 90%. At 50% the 135M model itself is badly
  damaged (PPL more than doubles), so pruning is not a capability-preserving removal here.
- **P6 (fine-tuning).** Full fine-tuning (AdamW, lr 2e-5, 300 steps, WikiText-2 train):
  `uchida`, `greedy_residuals`, `invariants` keep full payload; `emmark` WER falls below 90%
  because updates exceed half a quantization step; `instructional` FSR stays at or above 50% at
  lr 2e-5 and falls below 50% at lr 1e-4.
- **P7 (merging).** Linear interpolation with the clean base at t = 0.5: `uchida` and
  `greedy_residuals` keep BER < 5% (margin halves but sign survives); `emmark` WER falls to near
  chance for +-1 steps; `instructional` FSR falls below 50%; `invariants`-marked weights merged
  with the unpermuted base give a broken model (PPL more than 10x).
- **P8 (function-preserving permutation).** A random FFN-neuron permutation, which leaves
  PPL unchanged, takes `uchida` and `greedy_residuals` to BER near 0.5 when the marked tensor is
  an FFN matrix, `emmark` to chance WER, `invariants` to chance byte accuracy, and leaves
  `instructional` FSR unchanged.
- **P9 (overwriting).** Embedding a second `uchida` payload with a different key leaves the first
  at BER < 5% when payload bits (256) are far fewer than the projected dimension (1536).
- **P10 (detectability side effect).** Direct `uchida` embedding at the strength needed for
  robustness does not measurably change the marked tensor's standard deviation (< 1%), unlike
  the train-time regularizer analysed by Wang and Kerschbaum (ICASSP 2019).
