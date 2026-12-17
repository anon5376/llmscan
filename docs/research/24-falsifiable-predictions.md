# 24. Predictions, written before the experiments

Committed before any experiment in file 25 was run. Each prediction has a threshold; "falsified
if" states the observation that would refute it. P1-P12 are tested by this team in
`llmscan.watermark.theory` (file 25). P13-P18 are for the empirical and blind-evaluation teams.
Models for P1-P12: HuggingFaceTB/SmolLM2-135M, Qwen/Qwen2.5-0.5B, EleutherAI/pythia-70m.
"rms" is the root mean square of the tensor concerned.

| # | Prediction | Source | Falsified if |
|---|---|---|---|
| P1 | In released BF16/F16 checkpoints, the lowest stored mantissa bit of weight matrices (≥ 1e5 elements) is uniform: bias z-score `|z| < 4` in ≥ 95% of matrices. Hence the hypothesis of 21.2c holds and encrypted LSB marks are undetectable there. | 21.2c | more than 5% of such matrices have `|z| ≥ 4` |
| P2 | Synthetic Gaussian host: the energy test's power matches `Φ(√(n/2) ε²/σ² − z_α)` within 3 Monte-Carlo standard errors at `ε/σ = c n^{-1/4}`, `c ∈ {0.5, 1, 2}`; at `c = 0.5`, `α + β ≥ 0.91`. Real host: a ±ε mark at `ε = 0.5 n^{-1/4} rms` moves the tensor's rms and kurtosis by less than 5% of the spread of those statistics across same-kind tensors of the model, while a keyed informed verifier decodes 64 bits with zero errors. | 21.3 | power off by more than 3 s.e.; or the real-host shift exceeds 5% of the natural spread; or any bit error |
| P3 | SmolLM2-135M, all weight matrices: a ±ε mark at `ε = 1e-3 rms` raises mean next-token NLL by less than 0.01 nats, while isotropic Gaussian noise at the level 23.2 requires to erase a 64-bit identity from it (`σ_a = ε√(n/(4 ln N))`, about 0.8 rms) raises NLL by more than 2 nats. Informed bit error under noise matches `Q(ε√n_b/σ_a)` within 3 s.e. | 23.2, 23.3 | mark costs ≥ 0.01 nats; or the erasing noise costs ≤ 2 nats; or the error rate is off |
| P4 | Real host matrices, uniform grid of step Δ: (a) informed bit error after deterministic rounding equals `½(1 − ε/Δ)^{n_b}` within 3 s.e.; (b) dithered rounding at the same Δ gives an error at least 10× larger whenever (a) predicts < 1e-2 and `ε√n_b/Δ < 1`; (c) a sub-half-ulp F32 mark on a BF16 checkpoint is removed bit-exactly by casting back to BF16. | 23.4 | any of (a)-(c) fails |
| P5 | Rank-one spike `θuvᵀ`: on a Gaussian matrix of the same shape and rms the top singular value separates (s1/s2 > 1.1) iff `θ > σ(mn)^{1/4}` within ±20% of the threshold. On real weight matrices, a spike at `θ = 2σ(mn)^{1/4}` (σ = rms) does not become the top singular value in ≥ 90% of matrices tested. | 21.5 | Gaussian transition off by > 20%; or the spike is top in > 10% of real matrices |
| P6 | For a dense i.i.d. ±ε mark on real matrices with `m ≥ 2.5 n` (after transposing if needed), `s_min(w') ≥ 0.9 ε(√(m−n) − √n)` in every trial. | 22.6 | any violation |
| P7 | SwiGLU models: the within-layer standard deviation of `b_j = log‖up_j‖ − log‖down_j‖` is below 0.5 in ≥ 90% of layers, so a rescaling with log-factor spread 0.5 at least doubles the within-layer variance. | 22.7 | natural std ≥ 0.5 in more than 10% of layers |
| P8 | Privileged basis: the coefficient of variation of per-residual-dimension column norms of the token embedding falls by at least 2× after a random orthogonal rotation of the residual basis. | 22.7 | falls by less than 2× |
| P9 | Real MLP layers: after a random neuron permutation, per-neuron rescaling (log-factor spread 0.5) and added noise of 1e-3 rms, matching against the clean layer recovers every neuron; a position-coded 64-bit mark then decodes with zero errors after alignment and at chance (40-60% bit agreement) without it. | 23.1 | any neuron mismatched; or errors after alignment; or above-chance decoding without it |
| P10 | SmolLM2-135M: KL per token between clean and marked next-token distributions scales as ε² (log-log slope in [1.7, 2.3] over `ε/rms ∈ [1e-3, 3e-2]`), and at `ε = 1e-3 rms` is below 1e-4 nats, so a 64-bit identity needs more than 4e5 sampled tokens to cross the bottleneck. | 23.6 | slope outside the range; or KL ≥ 1e-4 |
| P11 | Layers are not exchangeable: for at least half of the tensor kinds, per-layer rms or excess kurtosis has rank correlation `|ρ| > 0.5` with depth. | 22.5 | fewer than half |
| P12 | Neuron permutation, SwiGLU scaling, value/output head-basis change and residual signed permutation each change the logits by less than 1e-3 (max abs, float32) relative to logit scale ~10 on a real model. | file 20 | any exceeds 1e-3 |

## For the empirical teams (C, D) and the sealed evaluation (E)

| # | Prediction | Falsified if |
|---|---|---|
| P13 | On sealed fixtures whose marks are (i) per-recipient training/fine-tuning noise, (ii) encrypted payloads in low bits that are uniform in the clean model, or (iii) keyed ±ε with `ε < 0.5 rms n^{-1/4}`, every blind detector has AUC in [0.45, 0.55] at any sample size the evaluation can afford. | a frozen detector reaches AUC > 0.6 on any of the three with a held-out clean set from the same pipeline |
| P14 | Blind detectors that do reach AUC > 0.9 on a family do so through one of the seven properties in the table of file 22; none succeeds on a family lacking all seven. | a detector succeeds and no listed property explains it (this would be a discovery) |
| P15 | Detectors calibrated on one model family lose calibration on a held-out architecture or precision: at a nominal 5% false-positive rate the realized rate on held-out clean checkpoints falls outside [2%, 10%], unless the detector uses a deterministic channel (22.1) or within-layer exchangeability (22.5a). | calibration transfers within [2%, 10%] for a moment- or spectrum-based detector |
| P16 | No weight-space remover with capability loss below 0.05 nats NLL defeats an informed verifier of a dense spread-spectrum mark that cost the embedder ≥ 1e-3 nats, on models with n ≥ 1e8. | such a remover drives the original verifier to chance |
| P17 | Casting or rounding to the format the clean model was released in removes, per the original verifier, every mark confined below half a step of that format, and removes no mark embedded on-grid. | a sub-half-step mark survives; or an on-grid mark is removed |
| P18 | Neuron/head permutation and scaling defeat every position-indexed verifier and no verifier that aligns to the clean copy first. | an aligning verifier is defeated by an exact symmetry |
