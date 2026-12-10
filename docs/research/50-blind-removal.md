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

## Results, ablations, limitations and open problems

**Preliminary:** No experiments performed at pre-registration. True held-out family,
architecture, size, precision and independently sealed verifier evaluation remain required.
Many-clean-checkpoint false-positive rates are inapplicable to an unconditional abstaining
removal method: it makes no positive detections, localizations or calibrated probabilities.
Report abstention and do not present a vacuous zero FPR as useful detection accuracy.
