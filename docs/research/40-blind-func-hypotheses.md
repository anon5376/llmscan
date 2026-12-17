# 40. Blind single-checkpoint watermark analysis: structural and functional approach (Team D2)

Status: hypotheses and predictions, committed before any detector code or experiment.
Results go in `41-blind-func-results.md`; theory and limits in `42-blind-func-limits.md`.

## Question

Given one checkpoint and nothing else (no clean copy, no other copies, no algorithm, no key,
no verifier, no localization, no prior that a watermark exists), what can be concluded about
weight-embedded identifying information from *what the network computes*, rather than from raw
weight statistics, and when is the honest answer "insufficient evidence"?

## Background and sources

- **Established.** White-box weight watermarks: Uchida et al., "Embedding Watermarks into Deep
  Neural Networks", ICMR 2017 (projection of weights to bits via a secret matrix, trained in
  with a regularizer). DeepSigns (Rouhani et al., ASPLOS 2019) embeds in activations.
- **Established.** Function-preserving reparameterizations (permutation of hidden units,
  rescaling of homogeneous pairs) defeat position-dependent white-box verifiers: Lv et al.,
  "A Robustness-Assured White-Box Watermark in Neural Networks", IEEE TDSC 2023; Yan et al.,
  "Rethinking White-Box Watermarks on Deep Learning Models under Neural Structural
  Obfuscation", USENIX Security 2023. Weight matching can undo permutations when a reference
  is available: Ainsworth et al., "Git Re-Basin", ICLR 2023.
- **Established.** Conservation laws from continuous symmetries under gradient flow, and their
  breaking by weight decay: Du, Hu & Lee, NeurIPS 2018 (layers automatically balanced);
  Kunin et al., "Neural Mechanics", ICLR 2021. For a rescaling symmetry `u -> c u, d -> d/c`,
  gradient flow conserves `|u|^2 - |d|^2`; weight decay drives it to zero.
- **Established.** Model fingerprints as backdoors: Xu et al., "Instructional Fingerprinting of
  LLMs", NAACL 2024; Russinovich & Salem, "Hey, That's My Model! Introducing Chain & Hash",
  2024. Trigger reverse-engineering: Wang et al., "Neural Cleanse", S&P 2019.
- **Established.** Undetectable backdoors exist in white-box models under standard
  cryptographic assumptions: Goldwasser, Kim, Vaikuntanathan & Zamir, FOCS 2022.
- **Established.** Square-root law of steganographic capacity: Ker, 2007; Filler, Ker &
  Fridrich, 2009. Le Cam's two-point bound: the best test's summed error is `1 - TV(P0, P1)`.
- **Established.** Diagonal Fisher as a parameter-importance / KL proxy: Kirkpatrick et al.
  (EWC) 2017; Matena & Raffel, "Merging Models with Fisher-Weighted Averaging", 2022.
  Fine-tuning / pruning as removal attacks: Liu et al., "Fine-Pruning", 2018.
- **Established.** The expected score vanishes: `E_{x~p_theta}[grad log p_theta(x)] = 0`.

## Reasoning: decompose a checkpoint into gauge, inert part and function

A checkpoint `theta` determines a function `f_theta`. Write `theta = (g, phi)` where `g` is the
position along the orbit of function-preserving symmetries (neuron permutations, scale gauges
of homogeneous pairs, norm-weight / next-linear rescaling, Q/K and V/O per-head rescaling) and
`phi` determines the function. Split the function part further into the part that is exercised
by reachable inputs and the part that is not (rows of token ids the tokenizer never emits,
neurons that never fire). Information an embedder places in the checkpoint lives in one or
more of three channels:

1. **Gauge channel** (`g`): invisible to every input; removable for free by moving to a
   canonical gauge; detectable only if natural training leaves a characteristic gauge.
2. **Inert channel**: invisible to reachable inputs; removable for free by resetting it;
   detectable only if training dynamics leave the inert part in a characteristic state
   (inert parameters receive no data gradient, so they stay at init, decay, or collapse).
3. **Functional channel**: changes the function. Either on-distribution (then it costs
   capability and competes with ordinary fine-tuning noise) or off-distribution (a trigger).

Reference-free principle used throughout: the checkpoint contains its own replicated units
(layers, heads, neurons, rows). Under an exchangeability assumption, the units the embedder did
not touch serve as the null population for the ones it did ("internal reference"). This
fails by construction when the embedding is homogeneous across all units.

## Hypotheses and falsifiable predictions

Numbers are thresholds fixed now; results are compared against them as written.

**H1 (permutation gauge: undetectable, removable against positional verifiers only).**
Natural neuron order is exchangeable, so a watermark encoded purely in a permutation of MLP
neurons or attention heads has TV = 0 from clean.
- P1a: no detector of ours reaches AUC > 0.6 separating permuted from unpermuted fixtures.
- P1b: canonicalization (sorting units by a function-defined key) takes a positional
  verifier's bit accuracy to chance (0.5 +/- 0.1) with max |logit change| < 1e-3 in fp32.
- P1c: a verifier that holds the original weights and re-aligns by weight matching recovers
  >= 0.95 bit accuracy after canonicalization (gauge removal does not defeat aligning owners).

**H2 (scale gauge carries a natural balance signature).** In clean SwiGLU models the per-neuron
log ratio `r_i = log |up_i| - log |down_:,i|` is unimodal within a layer with robust spread
`s_L` (MAD-based).
- P2a: across >= 10 clean public checkpoints, a per-layer bimodality/outlier test at nominal
  FPR 0.05 flags <= 10% of checkpoints.
- P2b: a scale-gauge watermark `c_i = exp(+/- eps)` is detected with TPR >= 0.9 at that FPR when
  `eps >= 2 s_L`, and at AUC < 0.6 when `eps <= 0.5 s_L`.
- P2c: canonical rebalancing (`|up_i| = |down_:,i|`) is exactly function-preserving in fp32
  (max |logit change| < 1e-3) and takes a scale-gauge verifier to chance.

**H3 (inert but structured).** Embedding / lm_head rows of tokens the tokenizer can never
emit are functionally inert on reachable inputs and, in clean models, homogeneous.
- P3a: on >= 10 clean public checkpoints with such rows, a robust outlier test over those rows
  flags no row in >= 90% of checkpoints.
- P3b: 64 bits written into <= 8 inert rows at norm matched to the natural inert-row norm are
  detected (verdict watermark-evidence) in >= 90% of fixtures, with the written rows ranked
  top-8 in localization.
- P3c: resetting inert rows to the inert-row centroid changes reachable-token logits by < 1e-3
  (untied) and takes the fixture verifier to chance.

**H4 (displacement from stationarity localizes post-hoc additive edits).** A post-hoc additive
edit `delta` (no retraining) moves a trained tensor off a stationary point of the language
modeling loss on generic text; the per-tensor gradient-to-curvature score
`s_T = |g_T|^2 / sum(F_T)` (diagonal empirical Fisher) is then elevated.
- P4a: on clean pretrained checkpoints, >= 95% of tensors have robust z (MAD across tensors of
  the same kind) < 4.
- P4b: for a spread-spectrum edit of relative amplitude `alpha = 0.25` (fraction of the
  tensor's std) on 2 tensors, both rank in the top 3 of their kind; at `alpha = 0.02` they do not.
- P4c (predicted negative): after 50 steps of healing fine-tuning, localization precision
  falls below 0.5. Benign fine-tunes will raise s_T broadly (an alternative explanation the
  Evidence must list).

**H5 (on-distribution Fisher leaves cheap room off the watermark's protection).** At an equal
on-distribution KL budget, noise shaped by `1/(F + lambda)` disturbs a watermark verifier
more than isotropic noise.
- P5a: for random-projection (Uchida-style) and spread-spectrum verifiers, at the budget where
  isotropic noise leaves bit error rate < 5%, Fisher-shaped noise gives BER >= 25% while
  measured KL on held-out generic text stays within 1.5x the budget.
- P5b: for a trigger fingerprint (instruction fingerprint trained in by fine-tuning), Fisher-
  shaped noise at equal generic-text KL reduces trigger success more than isotropic noise.
- Ruled out by construction: this is a removal method; it says nothing about presence.

**H6 (self-sampled data is uninformative for stationarity).** Because the expected score is
zero, the mean gradient of `-log p_theta` on the model's own samples is noise of order
`n^{-1/2}` for clean and watermarked checkpoints alike.
- P6: the self-sample gradient norm ratio (watermarked / clean) on the same fixtures lies in
  [0.8, 1.25] for n >= 256 samples, while the generic-text ratio (H4) exceeds 2 for alpha=0.25.

**H7 (functional fingerprints leave an attractor).** Fine-tuning a trigger -> response
fingerprint raises the response's probability in unrelated contexts.
- P7a: with 8 trigger/response pairs and no regularization data, an unconditional-sampling
  recurrence scan (N = 512 samples) surfaces the response string as the top anomalous
  high-confidence recurrent n-gram in >= 2 of 3 fixtures.
- P7b (predicted negative): with regularization data mixed in, the scan fails (<= 1 of 3).
- P7c: on clean models the scan's top strings are boilerplate (code, licenses, repeats), so the
  scan returns insufficient-evidence rather than watermark-evidence by default.

**H8 (internal reference fails on homogeneous embeddings).** Any detector of ours that uses the
checkpoint's own units as null returns no-evidence or insufficient-evidence (never a correct
localization) when the same perturbation is applied to every unit of a kind.

## Design

- Fixtures (developed here, dev-only, never the sealed set): published-style Uchida
  projection watermark (post-hoc and trained-in), spread-spectrum additive, instruction
  fingerprint; invented: permutation gauge, scale gauge, inert-row writing. Real models:
  SmolLM2-135M, Qwen2.5-0.5B(-Instruct), pythia-70m/160m. Each fixture keeps its own verifier.
- Clean set for false positives: >= 10 public checkpoints across families, sizes, precisions,
  fine-tunes, merges, quantized.
- Baselines: isotropic noise at matched KL; random localization; a detector that always says
  insufficient-evidence (to score calibration against).
- Capability: perplexity on held-out generic text, greedy-generation agreement, max logit change.
