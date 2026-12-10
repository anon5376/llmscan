# 30. Blind single-checkpoint watermark analysis, statistical approach: hypotheses

Team D1. Pre-registration: this file was committed before any detector, fixture or removal code
was written and before any measurement was taken. Results go in `32-blind-stat-results.md`,
theory in `31-blind-stat-limits.md`. Predictions here are never edited after the fact; a
prediction that fails is recorded as failed in file 32.

## Question

Given one checkpoint and nothing else (no base model, no second copy, no algorithm, no key, no
verifier, no knowledge of where or whether a mark exists), what can statistics of the stored
numbers alone say about an embedded watermark, and what can be removed?

## Approach

Treat the checkpoint as a steganographic cover. The only available reference is the checkpoint
itself: its own number format, its own higher bit-planes, its own other layers. Every test below
is therefore *self-referential*: it predicts one part of the checkpoint from another part and
measures the surprise.

Background (labels per `README.md`):

- **Established.** LSB replacement in images is detectable because it equalises pairs of values
  (2k, 2k+1): Westfeld & Pfitzmann 1999 (chi-square attack); Fridrich, Goljan & Du 2001 (RS);
  Dumitrescu, Wu & Wang 2003 (sample pairs). LSB matching (±1) defeats these (Ker 2005).
- **Established.** Quantisation index modulation leaves a periodic value histogram (Chen &
  Wornell 2001).
- **Established.** Uchida et al. 2017 embed bits through a projection regulariser in one layer;
  Wang & Kerschbaum 2019 detect it from the changed weight standard deviation of that layer.
- **Established.** Spread-spectrum marks with a correlating verifier gain sqrt(N) over additive
  noise (Cox et al. 1997).
- **Established.** Trained weight matrices have heavy-tailed spectra, not Marchenko–Pastur bulks
  (Martin & Mahoney 2021); an i.i.d. perturbation of entry variance s² on an m×n matrix has
  singular values in [s(√n−√m), s(√n+√m)] (Marchenko & Pastur 1967; Bai & Yin 1993).
- **Established.** MLP neuron permutations and attention-head permutations leave a transformer's
  function unchanged; a secret permutation can therefore carry a fingerprint.
- **Established.** Adam-trained networks have a privileged (neuron) basis; entries are
  heavier-tailed in that basis than in a rotated one (Elhage et al. 2023, "Privileged bases in
  the transformer residual stream").

## Hypotheses and falsifiable predictions

Notation: N weights in a tensor, p mantissa bits (BF16 7, F16 10, F32 23), σ_w the tensor's
standard deviation, α the watermark amplitude per weight.

### H1. Rounding-grid provenance localises post-hoc edits (expected: strong)

Many F32 checkpoints were produced from lower precision (BF16/F16) or from a quantiser, so
their values lie on a coarser grid. Any later additive edit leaves that grid.

- P1.1 In a clean F32 file that sits on a coarser grid, the off-grid fraction is exactly 0 in
  every tensor. In a natively F32 file it is ≥ 0.99 in every large tensor. Mixed states
  (0 < fraction < 0.9 in a tensor, or some tensors on-grid and others not) occur in < 2 % of
  clean public checkpoints.
- P1.2 An additive watermark applied in F32 to a BF16-origin model is detected with zero false
  negatives at any amplitude that changes the stored value, and localised to the exact weights.
- P1.3 The test has no power when the watermarked model is re-rounded to its grid before
  release (a one-line counter-measure). Prediction: detection rate equals the false-positive rate.

### H2. Pairs-of-values structure survives in floating point at low precision only (uncertain)

Rounding a smooth density to a float grid gives mantissa counts n_j that are smooth in j within
a binade. LSB replacement makes n_2k ≈ n_2k+1 and doubles the step between pairs.

- P2.1 The aligned-vs-shifted pair statistic (file 31, §3) has z ≈ 0 on clean BF16 and F16
  tensors: |z| < 4 in ≥ 99 % of clean tensors with N ≥ 10⁶.
- P2.2 Full-rate LSB replacement with an encrypted (uniform) payload is detected in BF16 tensors
  with N ≥ 10⁶ (z > 6), marginally in F16 only at N ≳ 10⁸ (whole-model pooling), and **not** in
  F32 at any size available (power ≈ size). Scaling law: z ∝ √N · 2⁻ᵖ.
- P2.3 LSB matching (±1 ulp) at the same rate is not detected by this statistic in any format.
- P2.4 Structured payloads (unencrypted, repeated identifier) are detected in every format,
  including F32, by bit-plane bias/serial-correlation tests, at any embedding rate ≥ 10⁴ bits.
- P2.5 Clean F32 low mantissa bit-planes of natively trained checkpoints are indistinguishable
  from uniform: bias |p̂−½| < 5/√N, lag-1..64 autocorrelation within ±5/√N.

### H3. Histogram periodicity reveals lattice (QIM) embedding (expected: moderate)

- P3.1 The characteristic-function scan max_Δ |mean exp(2πi w/Δ)| over Δ ≫ ulp is at the
  1/√N noise level for clean float tensors, and ≈ 1 for dequantised (int-grid) tensors.
- P3.2 QIM on a fraction f of a tensor's weights gives a peak ≈ f at the lattice step;
  detectable for f·√N > 6. Benign whole-tensor quantisation gives peak ≈ 1 in *every* tensor
  with per-tensor steps; the detector must report those as "insufficient-evidence" (a quantised
  model), not as watermark evidence, unless the grid is partial or coexists with off-grid values.
- P3.3 Dithered QIM with a secret dither known only to the embedder is still periodic and still
  detected; QIM followed by sub-step noise ≥ Δ/2 is not.

### H4. Peers bound the noise floor of a layer (expected: weak, narrow)

Same-kind matrices in neighbouring layers predict each other's scale-free statistics (excess
kurtosis, smallest-singular-value ratio σ_min/σ_median, stable rank, tail index) up to a
depth-smooth trend. A watermark confined to one or a few tensors shows as a robust-z outlier
against its peers.

- P4.1 On clean models the leave-one-out robust z of these statistics, after removing a
  quadratic depth trend, exceeds 6 for < 1 % of tensors once the first and last two blocks are
  excluded.
- P4.2 An i.i.d. additive mark in one matrix is detected when it lifts σ_min above the peers'
  floor: predicted threshold α/σ_w ≈ 0.05–0.2 (it must be comparable to the peer-to-peer
  dispersion of σ_min/σ_w), i.e. only at amplitudes large enough to visibly damage the model.
  At α/σ_w ≤ 0.01 power equals size.
- P4.3 The same mark applied to *all* peers is not detected by peer comparison at any amplitude
  below the absolute floor of P4.2 (self-reference has no reference left).
- P4.4 A rank-1..8 additive mark (LoRA-style fingerprint) at relative Frobenius norm ≤ 0.05 is
  not separable from the natural heavy-tailed top of the spectrum (power ≈ size).

### H5. Privileged-basis loss reveals rotations; permutations are invisible (expected: split)

- P5.1 A secret permutation of MLP neurons or of heads changes no statistic that is a symmetric
  function of neurons; every detector here has power exactly equal to its size (theorem, file 31
  §1), and we will verify the statistics are bit-identical where expected.
- P5.2 A secret orthogonal rotation of the residual stream (function-preserving where the
  architecture allows) destroys the privileged basis: entrywise excess kurtosis of every
  residual-reading/writing matrix falls toward 0, and an F32-from-BF16 grid is lost (H1).
  Prediction: clean models have median entry kurtosis > 0.5 in > 90 % of such matrices; rotated
  ones < 0.1.

### H6. A sub-noise spread-spectrum mark with an owner-held base is neither detectable nor blindly removable (expected: strong negative)

- P6.1 A ±α pseudo-random mark over all weights with α/σ_w = 10⁻³ is detected by none of H1–H5
  when released on the cover's own grid (power ≈ size).
- P6.2 Its informed verifier (correlate W' − W_base with the key) still returns z > 10 after:
  re-rounding F32→BF16, low-bit randomisation, Gaussian noise at 10 α, 8-bit per-channel
  quantisation, and (with realignment by the verifier) neuron permutation.
- P6.3 Therefore no blind sanitiser in this package removes it while keeping perplexity within
  1 % of the watermarked model. If one does, P6 is falsified.

### H7. Removal does not require detection, for fragile and index-keyed marks (expected: strong)

- P7.1 Low-bit re-randomisation removes LSB payloads (verifier bit error rate → 0.5) with
  perplexity change < 0.1 % even when detection (H2) fails, e.g. F32 encrypted payloads.
- P7.2 Random neuron permutation removes any static index-keyed mark whose verifier does not
  realign (Uchida-style projection read at fixed positions: bit error rate → ≈ 0.5), with
  logits equal up to float rounding (max |Δ logit| < 10⁻³).
- P7.3 Neither removes a mark whose verifier realigns or correlates against a held base (H6).

### H8. Calibration and abstention

- P8.1 With thresholds fixed on a development zoo, the family-wise false-positive rate on a
  disjoint set of ≥ 20 clean public checkpoints (different families, sizes, precisions,
  fine-tunes, merges, quantised) is ≤ 5 % per checkpoint.
- P8.2 The honest verdict on most F32-native or uniformly quantised checkpoints is
  "insufficient-evidence", not "no-evidence": the detectors cannot exclude H6/H5.1-type marks,
  and say so.

## Design fixed in advance

- Covers: HuggingFaceTB/SmolLM2-135M, Qwen/Qwen2.5-0.5B, EleutherAI/pythia-70m and -160m,
  TinyLlama/TinyLlama-1.1B-Chat-v1.0, plus the clean zoo of H8.
- Fixture families (our own implementations, kept in `blind_stat/fixtures.py`, used only for
  development; the sealed team's fixtures are separate): LSB replacement (encrypted /
  structured), LSB matching, QIM (full, partial, dithered), additive spread spectrum (one
  layer, all layers; released off-grid and on-grid), Uchida-style projection embedding by
  direct optimisation on weights, low-rank additive, neuron permutation, residual rotation.
- Each fixture has its own verifier with a bit-error-rate or z-score output; removal is judged
  only by that verifier plus perplexity/logit change measured through `llmscan.runtime`.
- Thresholds are set from the clean development zoo only, then frozen (commit hash recorded)
  before the held-out clean zoo and any blind checkpoint are scored.
- Baselines: (a) global bit-plane monobit test; (b) per-tensor std z-score against peers (Wang
  & Kerschbaum-style, made reference-free).
