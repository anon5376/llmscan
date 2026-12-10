# 50 — Blind removal without localization

## Question and scope

**Speculation (pre-registration):** Can transformations of one checkpoint destroy some
parameter-indexed identifying codes while preserving language modeling? We do not infer
whether an unknown checkpoint is marked. Every blind verdict remains
`insufficient-evidence` without an original verifier.

## Background and primary sources

**Established:** Hidden-unit permutation is a neural-network symmetry; see Entezari et al.,
[The Role of Permutation Invariance in Linear Mode Connectivity](https://arxiv.org/abs/2110.06296).
**Established:** Scale and rotation are used for quantization, subject to architecture
constraints; see Xiao et al., [SmoothQuant](https://arxiv.org/abs/2211.10438) and Ashkboos et al.,
[QuaRot](https://arxiv.org/abs/2403.18518). These are not new removal algorithms here.
**Established:** Parameter-based watermarking predates this project; see Uchida et al.,
[Embedding Watermarks into Deep Neural Networks](https://arxiv.org/abs/1701.04082).
**Speculation:** Our fixtures are illustrative coordinate-sign/quantization codes, NOT
reproductions of those published systems; literature claims need independent reproduction.

## Reasoning and limits (claims to check)

**Speculation (algebraic prediction):** For a gated MLP
`y = D (silu(Gx) * Ux)`, permuting corresponding rows of G/U and columns of D preserves y.
For any nonzero diagonal S, `U'=SU, D'=D S^-1` also preserves y (biases transformed likewise).
Scaling G is NOT a symmetry of SiLU. GELU MLPs permit hidden permutations but not arbitrary
scalings or rotations through their nonlinearity.

**Speculation (algebraic prediction):** Within each attention value head, `V'=RV`,
`O'=O R^T` for orthogonal R preserves output. Grouped-query attention requires exactly the
same R for every query head sharing that value head. No arbitrary rotation across RoPE,
normalization, gated nonlinearities or differently weighted attention heads is allowed.
Finite storage and accumulation precision can break real-arithmetic equalities.

**Speculation (limit):** Any verifier invariant under the chosen symmetry group survives
its transformations. Function-preserving transformations cannot remove watermarks that
are solely functions of model behavior. A key-aware verifier can align parameters or use
invariant statistics. Thus “destroys any parameter-indexed code” is too strong: untouched
coordinates, permutation-invariant codes, redundant codes and canonicalized verifiers
are counterexamples. Decorrelation of a fixed-position verifier is a restricted result.

**Speculation (identifiability):** If the same observed weights can arise from a clean
training process and a marked process, no decision rule on those weights distinguishes
these histories. Universal capability-preserving removal is impossible whenever identifying
information is encoded in the capability that must be preserved. Randomization guarantees
only uniformity on an orbit if it actually samples that orbit; information invariant on
that orbit remains. No unrestricted erasure theorem is asserted.

## Hypotheses and falsifiable predictions — committed before code

1. **Speculation H1:** MLP permutations on SmolLM2/Llama-style and GPT-NeoX/Pythia checkpoints
   keep short-corpus mean NLL within 1e-4 of the input in float32 CPU inference, but a fixed
   index sign-code verifier in transformed hidden coordinates drops from >=0.99 to <=0.60.
2. **Speculation H2:** Power-of-two up/down scalings preserve gated-MLP outputs within 1e-4
   mean NLL, yet sign codes survive (>=0.99); this is an intended negative control.
3. **Speculation H3:** Attention value-head rotations on Llama/Qwen2 preserve float32 model
   outputs within 1e-4 mean NLL if stored in float32; reduced precision may exceed this.
   They do not remove MLP-coordinate sign codes at all.
4. **Speculation H4:** RMS-relative Gaussian noise and rowwise requantization have a
   tradeoff: fine numeric grid codes fail before large-margin sign codes do. No zero-loss
   guarantee. At 8 bits and relative noise 1e-3, short-corpus NLL changes by <0.05.
5. **Speculation H5:** Low-rank spectral projection at rank 32 severely harms at least one
   real model; its broad alteration is not evidence of useful removal.
6. **Speculation H6:** Restoring each modified row's input RMS (no teacher or training)
   reduces row-norm error exactly but need NOT improve perplexity or remove robust codes.
7. **Speculation H7:** A sorted-row-norm verifier survives MLP permutation, disproving a
   universal parameter-watermark removal claim even when the coordinate verifier fails.

## Experimental design / baselines

**Speculation (planned):** Develop only on explicitly downloaded clean public checkpoints
(HuggingFaceTB/SmolLM2-135M, EleutherAI/pythia-70m, Qwen/Qwen2.5-0.5B if resources allow).
Record immutable revisions, local checkpoint hashes, CPU/software versions, wall time,
peak RSS, deterministic seeds and exact commands. Evaluate input, own-marked fixture,
and transformed outputs using the ORIGINAL own fixture verifiers plus short-corpus NLL,
max logit difference and greedy generation. These are not independent blind results.
No original clean checkpoint is required by transformation methods; clean weights are only
available to the development fixture evaluation script. No blind checkpoints yet supplied.

**Speculation (planned):** Export every modified checkpoint through `patch.apply_edit`.
Use tensor-at-a-time transforms. Deterministic per-tensor/group PRNG seeds make results
independent of tensor order. Bound spectral temporary memory by randomized rank projection
rather than full SVD. Reject unsupported architecture/format combinations; never claim
GGUF reparameterization if the writer cannot actually encode it.

## Results

Everything below was run after the hypotheses above were committed (`7d624e5`). All
measurements are on fixtures we embedded ourselves and scored with our own verifiers, so
they are development results, not blind evaluation. No sealed checkpoint has been analysed.

### Setup

- Hardware: 8-vCPU Intel Xeon, 31 GiB RAM, no GPU. Python 3.11.18, numpy 2.4.6,
  torch 2.15.0+cpu, transformers 5.27.0.
- Models (Hugging Face revision; sha256 of `model.safetensors`):
  `EleutherAI/pythia-70m` @ `a39f36b100fe8a5377810d56c3f4789b9c53ac42` (`ebfa4e2f…fc9d15`, F16, GPT-NeoX);
  `HuggingFaceTB/SmolLM2-135M` @ `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` (`80521b40…55da1`, BF16, Llama, tied);
  `Qwen/Qwen2.5-0.5B` @ `060db6499f32faf8b98477b0a26969ef7d8b9987` (`88c14255…ed342`, BF16, Qwen2, tied);
  `TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T` @ `59f6f375b26bde864a6ca194a9a3044570490064`
  (`9dc1c1a8…37be4`, F32, Llama, untied).
- Corpus: Wikitext-2 raw test split (`Salesforce/wikitext` @ `b08601e04326c79dfdd32d625aee71d232d685c3`),
  first 8 windows of 512 tokens (4 windows and a reduced transform list for TinyLlama). NLL is mean next-token loss in nats; KL and max logit
  difference are against the marked fixture, float32 CPU inference.
- Command, per model:
  `python -m llmscan.watermark.blind_removal.experiment --model <dir> --corpus <parquet> --work <tmp> --out <json>`.
  It embeds the fixture (key 20261210), runs every transform as a separate
  `python -m llmscan run watermark.blind_remove_*` subprocess under `/usr/bin/time`
  (the "edit RSS" column), then scores each output.
- Fixture schemes, all in MLP matrices (`fixtures.py`; ours, not reproductions of
  published systems): **sign** (64 keyed coordinates per matrix forced to a keyed sign at
  2x the matrix RMS), **LSB** (keyed stored low bits), **spread** (keyed additive
  pseudo-noise, 5% of RMS; the verifier correlates suspect-minus-clean with the key
  pattern, so it needs the clean weights), **spectral** (16 keyed singular values
  nudged by up to 3%). Scores are bit accuracy (chance 0.5) or correlation (chance 0).
- "fixed" is a verifier that reads stored coordinates. "aligned" is the same verifier
  after the owner matches hidden units of the suspect to the marked checkpoint it holds.

### pythia-70m (8x512 tokens; clean NLL 4.1479)

| transform | NLL | KL vs marked | max logit diff | edit RSS MiB | edit s | sign fixed/aligned | LSB fixed/aligned | spread fixed/aligned | spectral fixed/aligned |
|---|---|---|---|---|---|---|---|---|---|
| wrong-key null (marked) | | | | | | 0.500/0.500 | 0.552/0.552 | 0.0001/0.0001 | 0.552/0.552 |
| identity | 4.1570 | 0.00e+00 | 0 | 0.0 | 0.0 | 1.000/1.000 | 1.000/1.000 | 1.0000/1.0000 | 0.990/0.990 |
| permute | 4.1570 | 1.88e-07 | 0.0446 | 49.8 | 1.58 | 0.448/1.000 | 0.505/1.000 | 0.0002/1.0000 | 0.990/0.990 |
| scale | refused: llmscan: GPT-NeoX supports MLP permutation only: GELU is not positively homogeneous and fused QKV value rotation is not implemented |
| rotate | refused: llmscan: GPT-NeoX supports MLP permutation only: GELU is not positively homogeneous and fused QKV value rotation is not implemented |
| permute+scale+rotate | refused: llmscan: GPT-NeoX supports MLP permutation only: GELU is not positively homogeneous and fused QKV value rotation is not implemented |
| residual | refused: llmscan: residual rotation needs RMSNorm; GPT-NeoX LayerNorm mean-centering is not handled |
| noise-1e-3 | 4.1569 | 1.18e-05 | 0.445 | 51.9 | 1.53 | 1.000/1.000 | 0.479/0.479 | 0.9998/0.9998 | 0.990/0.990 |
| noise-1e-2 | 4.1580 | 1.13e-03 | 4.32 | 52.1 | 1.42 | 1.000/1.000 | 0.500/0.500 | 0.9805/0.9805 | 0.979/0.979 |
| noise-1e-1 | 4.2715 | 1.14e-01 | 60.3 | 52.2 | 1.28 | 1.000/1.000 | 0.513/0.513 | 0.4462/0.4462 | 0.635/0.635 |
| noise-1e-1+repair | 4.2682 | 1.12e-01 | 72.2 | 52.0 | 1.34 | 1.000/1.000 | 0.497/0.497 | 0.4459/0.4459 | 0.646/0.646 |
| requant-8 | 4.1595 | 1.13e-03 | 4.28 | 52.8 | 1.29 | 1.000/1.000 | 0.521/0.521 | 0.9717/0.9717 | 0.969/0.969 |
| requant-4 | 4.6359 | 4.02e-01 | 232 | 52.9 | 1.39 | 1.000/1.000 | 0.510/0.510 | 0.2362/0.2362 | 0.646/0.646 |
| requant-4+repair | 4.6417 | 4.10e-01 | 325 | 53.0 | 1.25 | 1.000/1.000 | 0.518/0.518 | 0.2367/0.2367 | 0.594/0.594 |
| lowrank-256 | 10.0195 | 5.60e+00 | 1.26e+03 | 83.9 | 3.0 | 0.995/0.995 | 0.500/0.500 | 0.0628/0.0628 | 0.479/0.479 |
| lowrank-32 | 11.6677 | 7.34e+00 | 1.28e+03 | 58.7 | 1.86 | 0.706/0.706 | 0.529/0.529 | 0.0055/0.0055 | 0.448/0.448 |
| permute+noise-1e-2 | 4.1571 | 1.16e-03 | 4.18 | 51.8 | 2.98 | 0.451/1.000 | 0.510/0.539 | 0.0002/0.9805 | 0.979/0.979 |

### SmolLM2-135M (8x512 tokens; clean NLL 3.0376)

| transform | NLL | KL vs marked | max logit diff | edit RSS MiB | edit s | sign fixed/aligned | LSB fixed/aligned | spread fixed/aligned | spectral fixed/aligned |
|---|---|---|---|---|---|---|---|---|---|
| wrong-key null (marked) | | | | | | 0.505/0.505 | 0.514/0.514 | -0.0001/-0.0001 | 0.521/0.521 |
| identity | 3.0794 | 0.00e+00 | 0 | 0.0 | 0.0 | 1.000/1.000 | 1.000/1.000 | 0.9995/0.9995 | 0.998/0.998 |
| permute | 3.0794 | 5.87e-12 | 0.000104 | 64.7 | 3.53 | 0.483/1.000 | 0.494/1.000 | 0.0001/0.9995 | 0.998/0.998 |
| scale | 3.0794 | 0.00e+00 | 0 | 64.8 | 2.25 | 1.000/1.000 | 1.000/1.000 | 0.0532/0.9995 | 0.998/0.998 |
| rotate | 3.0793 | 6.26e-06 | 0.176 | 47.4 | 1.92 | 1.000/1.000 | 1.000/1.000 | 0.9995/0.9995 | 0.998/0.998 |
| permute+scale+rotate | 3.0793 | 6.26e-06 | 0.176 | 64.9 | 6.55 | 0.483/1.000 | 0.494/1.000 | 0.0002/0.9995 | 0.998/0.998 |
| residual | refused: llmscan: residual rotation needs untied embeddings (tie_word_embeddings=false) |
| noise-1e-3 | 3.0795 | 1.97e-05 | 0.464 | 67.0 | 3.91 | 1.000/1.000 | 0.848/0.848 | 0.9994/0.9994 | 0.996/0.996 |
| noise-1e-2 | 3.0829 | 2.08e-03 | 3.56 | 67.1 | 4.07 | 1.000/1.000 | 0.503/0.503 | 0.9797/0.9797 | 0.977/0.977 |
| noise-1e-1 | 3.2886 | 2.01e-01 | 25.8 | 66.9 | 3.78 | 1.000/1.000 | 0.497/0.497 | 0.4480/0.4477 | 0.567/0.567 |
| noise-1e-1+repair | 3.2905 | 2.02e-01 | 25.8 | 67.2 | 3.79 | 1.000/1.000 | 0.511/0.511 | 0.4477/0.4464 | 0.671/0.671 |
| requant-8 | 3.0806 | 2.02e-03 | 5.28 | 67.0 | 2.74 | 1.000/1.000 | 0.497/0.497 | 0.9818/0.9818 | 0.967/0.967 |
| requant-4 | 3.5070 | 4.69e-01 | 38.6 | 67.1 | 2.75 | 1.000/1.000 | 0.488/0.488 | 0.2818/0.2816 | 0.533/0.533 |
| requant-4+repair | 3.5435 | 5.11e-01 | 33.2 | 67.0 | 4.06 | 1.000/1.000 | 0.514/0.514 | 0.2818/0.2799 | 0.596/0.596 |
| lowrank-256 | 12.9404 | 9.73e+00 | 59.8 | 76.8 | 14.01 | 0.994/0.994 | 0.504/0.504 | 0.0580/0.0355 | 0.577/0.577 |
| lowrank-32 | 17.0102 | 1.39e+01 | 49.6 | 72.3 | 3.95 | 0.736/0.736 | 0.492/0.492 | 0.0050/0.0005 | 0.510/0.510 |
| permute+noise-1e-2 | 3.0802 | 2.30e-03 | 5.15 | 67.2 | 6.05 | 0.484/1.000 | 0.501/0.499 | 0.0001/0.9797 | 0.969/0.969 |

### Qwen2.5-0.5B (8x512 tokens; clean NLL 2.8771)

| transform | NLL | KL vs marked | max logit diff | edit RSS MiB | edit s | sign fixed/aligned | LSB fixed/aligned | spread fixed/aligned | spectral fixed/aligned |
|---|---|---|---|---|---|---|---|---|---|
| wrong-key null (marked) | | | | | | 0.494/0.494 | 0.480/0.480 | -0.0001/-0.0001 | 0.500/0.500 |
| identity | 2.8999 | 0.00e+00 | 0 | 0.0 | 0.0 | 1.000/1.000 | 1.000/1.000 | 0.9995/0.9995 | 0.997/0.997 |
| permute | 2.8999 | 4.35e-12 | 9.73e-05 | 182.3 | 8.4 | 0.505/1.000 | 0.512/1.000 | -0.0000/0.9995 | 0.997/0.997 |
| scale | 2.8999 | 0.00e+00 | 0 | 182.4 | 7.46 | 1.000/1.000 | 1.000/1.000 | 0.0528/0.9995 | 0.997/0.997 |
| rotate | 2.8999 | 9.79e-06 | 0.125 | 61.3 | 6.55 | 1.000/1.000 | 1.000/1.000 | 0.9995/0.9995 | 0.997/0.997 |
| permute+scale+rotate | 2.8999 | 9.79e-06 | 0.125 | 190.8 | 24.14 | 0.505/1.000 | 0.512/1.000 | -0.0000/0.9995 | 0.997/0.997 |
| residual | refused: llmscan: residual rotation needs untied embeddings (tie_word_embeddings=false) |
| noise-1e-3 | 2.9000 | 1.12e-05 | 0.29 | 182.6 | 13.47 | 1.000/1.000 | 0.819/0.819 | 0.9994/0.9994 | 0.995/0.995 |
| noise-1e-2 | 2.9020 | 1.34e-03 | 2.54 | 182.5 | 13.77 | 1.000/1.000 | 0.527/0.527 | 0.9797/0.9796 | 0.958/0.958 |
| noise-1e-1 | 3.0098 | 1.23e-01 | 15.7 | 182.6 | 13.66 | 1.000/1.000 | 0.509/0.509 | 0.4475/0.4473 | 0.583/0.583 |
| noise-1e-1+repair | 3.0066 | 1.21e-01 | 15.6 | 182.7 | 14.09 | 1.000/1.000 | 0.466/0.466 | 0.4471/0.4458 | 0.617/0.617 |
| requant-8 | 2.9017 | 2.03e-03 | 4.04 | 182.2 | 8.77 | 1.000/1.000 | 0.491/0.491 | 0.9699/0.9698 | 0.990/0.990 |
| requant-4 | 3.3684 | 5.22e-01 | 21.8 | 182.1 | 9.83 | 1.000/1.000 | 0.495/0.495 | 0.2224/0.2222 | 0.534/0.534 |
| requant-4+repair | 3.4349 | 6.08e-01 | 23.1 | 184.7 | 10.76 | 1.000/1.000 | 0.470/0.470 | 0.2224/0.2205 | 0.518/0.518 |
| lowrank-256 | 12.8942 | 1.00e+01 | 31.9 | 226.6 | 25.72 | 0.929/0.929 | 0.499/0.499 | 0.0252/0.0094 | 0.536/0.536 |
| lowrank-32 | 12.1068 | 9.31e+00 | 31.9 | 193.4 | 11.74 | 0.665/0.666 | 0.501/0.501 | 0.0026/0.0002 | 0.518/0.518 |
| permute+noise-1e-2 | 2.9031 | 1.52e-03 | 3.05 | 182.3 | 22.31 | 0.507/1.000 | 0.499/0.518 | -0.0000/0.9796 | 0.964/0.964 |

### TinyLlama-1.1B (4x512 tokens; clean NLL 2.2936)

| transform | NLL | KL vs marked | max logit diff | edit RSS MiB | edit s | sign fixed/aligned | LSB fixed/aligned | spread fixed/aligned | spectral fixed/aligned |
|---|---|---|---|---|---|---|---|---|---|
| wrong-key null (marked) | | | | | | 0.524/0.524 | 0.504/0.504 | -0.0000/-0.0000 | 0.503/0.503 |
| identity | 2.3098 | 0.00e+00 | 0 | 0.0 | 0.0 | 1.000/1.000 | 1.000/1.000 | 1.0000/1.0000 | 1.000/1.000 |
| permute | 2.3098 | 1.05e-12 | 5.27e-05 | 267.2 | 28.34 | 0.527/1.000 | 0.473/1.000 | 0.0001/1.0000 | 1.000/1.000 |
| residual | 2.3098 | 3.30e-12 | 8.3e-05 | 1377.6 | 38.95 | 0.515/0.503 | 0.509/0.519 | 0.0000/0.0001 | 0.520/0.520 |
| noise-1e-2 | 2.3093 | 6.10e-04 | 1.86 | 267.2 | 40.4 | 1.000/1.000 | 0.504/0.504 | 0.9805/0.9805 | 0.997/0.997 |
| requant-8 | 2.3104 | 6.29e-04 | 1.63 | 275.4 | 29.22 | 1.000/1.000 | 0.522/0.522 | 0.9797/0.9797 | 1.000/1.000 |

### What the measurements say

1. **Preliminary (H1 held).** MLP hidden-unit permutation changed NLL by at most 5e-6 on
   all three models and moved fixed-index sign, LSB and spread scores to chance. The
   aligned verifier recovered all three at 1.000 / 1.000 / >0.999. Permutation defeats a
   verifier that does not canonicalize; it does not erase the mark for an owner who can.
2. **Preliminary (H2 held).** Power-of-two up/down scaling changed no logit at all
   (exact in floating point) and left sign and LSB codes at 1.000. It did cut the
   fixed-index spread correlation from 0.9995 to 0.053, which we did not predict: an
   additive correlation code is scale-sensitive when the verifier does not renormalize.
   The aligned verifier restored it to 0.9995.
3. **Preliminary (H3 held, with a precision caveat).** Value-head rotations kept NLL within
   7e-5, but in BF16 storage single logits moved by up to 0.18. They do not touch MLP
   codes, as predicted.
4. **Preliminary (H4 held).** LSB codes fall to chance at relative noise 1e-2 or 8-bit
   requantization, with NLL +0.001 to +0.004. At noise 1e-3 they survive in BF16 models
   (0.82-0.85) because most noise is below the storage quantum. The sign code stayed at
   1.000 through noise 1e-1 and 4-bit requantization, where NLL had already risen by
   0.11-0.47 nats.
5. **Negative (H5 held).** Rank-256 and rank-32 re-projection of MLP matrices raised NLL
   to 10-17 nats (the models stop producing language) while the sign code still read
   0.93-1.00 at rank 256 and 0.66-0.74 at rank 32. Spectral re-projection is not a usable
   blind removal method on these models: it destroys capability before it destroys a
   large-margin code.
6. **Negative (H6 held).** Restoring each row's RMS after noise or requantization changed
   NLL by -0.003 to +0.07 nats with no consistent sign, and changed no verifier outcome.
   A statistic-matching repair without data or a teacher does not recover capability.
7. **Preliminary (H7 held).** The spectral code (singular values) is invariant to
   permutation and to value rotations and read 0.99-1.00 after every permutation, scaling
   and value rotation. It degrades only with the noise levels
   that also cost capability.
8. **Preliminary.** Residual-stream rotation (the SliceGPT/QuaRot invariance: fold RMSNorm
   gains, rotate by one Haar orthogonal Q) on TinyLlama-1.1B gave KL 3e-12 and max logit
   difference 8e-5 over 4x512 tokens, in 39 s and 1.35 GiB peak RSS. All four fixture
   read-outs fell to chance, including the singular-value code and including our
   row-matching "aligned" verifier, which only undoes permutations.
9. **Negative (for removal).** That is still not erasure. An owner holding the marked
   weights recovers Q by orthogonal Procrustes on the embedding matrix. On
   TinyLlama-1.1B versus its rotated copy (seed 7), relative error of
   `layers.5.mlp.up_proj` went from 1.02 to 4.0e-5 and of `layers.20.self_attn.q_proj`
   from 1.10 to 3.5e-7, with sign agreement back to >0.999998
   (`python -m llmscan.watermark.blind_removal.owner_procrustes <original> <rotated>`).
   Any weight verifier the owner had before the rotation works again after this step.
10. Residual rotation is refused for tied embeddings (SmolLM2, Qwen2.5) and LayerNorm
   models (Pythia), so on those three models nothing we have touches singular-value codes
   at zero capability cost.

### Which watermark classes each transform defeats

| Watermark class | permute | scale | value rotate | residual rotate | noise / requantize | low-rank |
|---|---|---|---|---|---|---|
| Fixed-coordinate code read without alignment (sign, LSB, additive) | defeats the read-out (measured) | additive only (measured) | only in V/O | defeats the read-out, incl. singular values (measured, TinyLlama) | LSB only (measured) | no (measured) |
| Same code, owner aligns to their marked copy | survives (measured) | survives (measured) | survives (algebra) | survives: Q recovered by orthogonal Procrustes (measured, TinyLlama) | survives until capability is lost | survives |
| Symmetry-invariant weight statistic (singular values, sorted norms) | survives (measured) | changes it, owner can renormalize | survives | defeats the read-out (measured); owner can undo | survives | partly |
| Behavioural mark (trigger outputs, output-distribution bias, backdoor) | survives by construction | survives | survives | survives | survives while capability is preserved | unknown |
| Code in tensors the transform does not touch | survives | survives | survives | survives | survives | survives |

**Established (algebra).** A function-preserving transform keeps every input-output
behaviour, so it cannot remove a watermark that is verified through behaviour. This is not
an empirical gap; it is the definition of the transform.

**Preliminary (argument, not a theorem about real schemes; relabelled from Original in file 90 §2: no other session had reproduced it, which the label requires).** Sampling a transform uniformly
from a symmetry group makes the output's position on its orbit independent of the input's.
Any verifier whose statistic is not constant on the orbit, and that does not align, then
sees a key-independent distribution. Any statistic that is constant on the orbit, and any
verifier that first maps the suspect to a canonical orbit representative, is unaffected.
So symmetry randomization splits weight watermarks into two sets (for a verifier whose statistic
is partly invariant, such as a code spread over permuted and unpermuted tensors, the split is by
part of the statistic, not by mark), and a blind
operator cannot tell which set an unknown mark is in.

### Identifiability limits

- **Preliminary (argument; relabelled from Established in file 90 §2: no primary source is cited, and the 0.01-0.04 nat comparison is one fixture; the general statement is Proposition 21.1 of file 21).** If a clean training run can produce the same weights as a
  marked run with non-negligible probability, no test on one checkpoint separates them.
  A mark that perturbs weights within the spread of ordinary training (our combined fixture moved
  NLL by 0.01-0.04 nats) is in that
  regime unless it leaves a structural artifact.
- **Preliminary (argument; relabelled from Established, file 90 §2; "only" is not proved).** Detection becomes identifiable only with side information:
  a known scheme family, a format artifact (for example non-uniform low bits in a nominally
  float checkpoint), or a second copy. None is available under the brief's constraints.
- **Preliminary (relabelled from Original, file 90 §2).** Removal without detection is weaker than it sounds. A blind operator can
  guarantee "the checkpoint is now a uniform sample from its symmetry orbit, at measured
  capability cost c". It cannot guarantee "the owner's verifier now fails", because that
  depends on a verifier it has not seen. Our aligned and Procrustes owner-side checks are
  constructive counterexamples for every function-preserving transform we implemented.
- **Speculation.** Removal robust to an aligning owner needs weights that the owner cannot
  map back to the marked copy, which means leaving the orbit: actual change to the
  function, by noise, fine-tuning or distillation, at a capability cost. Our noise sweep
  shows the cost arriving before a large-margin code fails.

### What a blind removal claim can and cannot assert

It can assert: which tensors were rewritten; that the transform is function-preserving for
the stated architecture, with measured logit drift; the measured capability cost; and that
fixed-coordinate read-outs of the rewritten tensors are randomized.

It cannot assert: that a watermark was present; that one was removed; that the original
verifier fails; or anything about behavioural marks. A detector going quiet after the edit
is evidence about that detector only. For that reason both operations always return
`Evidence(verdict="insufficient-evidence")`, and they stay `experimental=True`.

## Limitations and open problems

- **Negative.** No independent or sealed evaluation yet. One key, one seed per transform,
  8x512 evaluation tokens, four models, MLP-only fixtures. No published scheme was
  reproduced, so nothing here is evidence about deployed watermarks.
- **Negative.** No many-checkpoint false-positive study: the method makes no detections,
  so its false-positive rate is vacuous and we do not report one.
- **Negative.** GGUF output is refused. Checkpoints that store `lm_head.weight` alongside
  tied embeddings (for example Qwen3-0.6B) are refused because the shared writer sets that
  tensor aside. GPT-NeoX gets permutation only. Residual rotation needs untied embeddings
  and RMSNorm.
- Fine-tunes, merges and quantized inputs were not tested as inputs.
- Open: residual rotation for tied embeddings (needs an architecture change, not just a
  weight edit); LayerNorm folding; the capability/removal frontier of short
  data-driven fine-tuning, which this module deliberately excludes.
