# 23. Bounds on blind removal

Removal is judged by the scheme's verifier (file 20). The three verifier strengths give three
different answers, so every statement names its verifier.

## Proposition 23.1 (symmetry re-randomization removes nothing from an aligning verifier). Preliminary (proof)

Let `g ∈ G` be function-preserving and let the suspect be `g·w' + z` with `w' = w + δ`.

(a) *Permutations.* Let `r_i` be the concatenated parameters of unit `i` in the clean `w`
(scale-normalized if scalings are in play). If `min_{i≠j} ‖r_i − r_j‖ > 2 max_i ‖δ_i + z_i‖`,
nearest-neighbour matching of suspect units to clean units recovers the permutation exactly.

(b) *Scalings and head bases.* Given the unit correspondence, the scaling `c_i` or the matrix
`B` solves an overdetermined linear least-squares problem (`d` equations per unknown for a
scaling, `d_model/d_head` per unknown for a head basis) and is recovered with relative error
`O(‖δ + z‖/‖w‖)`.

(c) Hence `I(M; g·W' + Z | W, K) = I(M; W' + Z' | W, K)` up to the alignment error, with `Z'`
the pulled-back noise: against V-aligning, symmetry re-randomization has zero effect.
Against V-blind and V-informed verifiers that index parameters by position, a uniformly random
unit permutation reduces a position-coded mark to chance.

*Proof.* (a) Unit `π(i)` of the suspect is within `max‖δ_i + z_i‖` of `r_i` and farther than
that from every other `r_j` by the triangle inequality. (b) Linear regression. (c) `g` is then a
known bijection. ∎

**Established**: structural obfuscation defeats published non-aligning white-box verifiers
(Yan et al. 2023). The proposition is the other half: it is a property of those verifiers, not
of the information. Whether real units are separated enough is prediction P9.

## Theorem 23.2 (additive noise: converse and achievability). Preliminary (proof)

Let the remover output `w' + Z`, `Z ~ N(0, σ_a² I_n)`, possibly followed by any processing
(rounding, casting, a format change). Let the mark be `δ_M`, `M` uniform on `[N]`, with
`E‖δ_M − E δ_M‖² = n ε̄²`. Then for V-informed (and so for every verifier):

    I(M; output | W, K) ≤ n ε̄² / (2 σ_a²)   nats,
    P[M̂ ≠ M] ≥ 1 − (n ε̄² / (2σ_a²) + ln 2) / ln N.

Conversely, with a random `±ε` codebook and nearest-codeword decoding,
`P[M̂ ≠ M] ≤ N exp(−n ε² / (4 σ_a²))`.
So identification survives when `σ_a² ≤ n ε² / (4 ln(N/p))` and fails (error ≥ ½) when
`σ_a² ≥ n ε² / (ln N − 2 ln 2)`: the critical noise is

    σ_a* ≍ ε √(n / ln N).

*Proof.* Converse: given `(W, K)` the channel is `δ_M → δ_M + Z`, `n` parallel Gaussian
channels; `I ≤ ½ Σ_i ln(1 + Var(δ_{M,i})/σ_a²) ≤ Σ_i Var(δ_{M,i}) / (2σ_a²)`; post-processing
cannot increase it (data processing); Fano's inequality gives the error bound. Achievability:
two codewords differ in about `n/2` coordinates by `2ε`, distance `ε√(2n)`; pairwise error
`Q(ε√(n/2)/σ_a) ≤ exp(−nε²/4σ_a²)`; union bound. ∎

The noise needed is per coordinate `√(n/ln N)` times the mark's amplitude: for `n = 1.3e8`,
`N = 2^64`, a factor 1 700. This is the general Gaussian watermarking game in its simplest
instance (**Established**: Cohen & Lapidoth 2002, "The Gaussian watermarking game"; Moulin &
O'Sullivan 2003, "Information-theoretic analysis of information hiding"), where the capacity is
positive unless the attacker's distortion is of the order of the host's own energy.

## Corollary 23.3 (capability cost; the value of localization). Preliminary (proof under a quadratic model)

Assume `L(w + x) − L(w) ≈ ½ xᵀ H x` with `H ⪰ 0` over the range of perturbations considered.
A random-sign mark costs `D_w = ½ ε² tr H`; isotropic noise costs `D_a = ½ σ_a² tr H`. By 23.2,
removal needs

    D_a / D_w = σ_a² / ε² ≳ n / ln N.

If the remover knows a set `S` of `s` coordinates containing the mark, noise on `S` only needs
`D_a/D_w ≳ s / ln N` (with `tr H` restricted to `S` on both sides). If it knows the mark's
direction up to sign, `D_a / D_w ≈ 1`. Shaping the noise by curvature does not help against a
mark shaped the same way: with `D_w = ½ δᵀHδ` and `D_a = ½ tr(HΣ)`,
`min_Σ max_δ ½ δᵀ Σ^{-1} δ = n D_w / (2 D_a)` (substitute `u = H^{1/2} δ`, `Σ' = H^{1/2} Σ H^{1/2}`;
the inner maximum is `2D_w / λ_min(Σ')` and `tr Σ' = 2D_a` is best spent evenly).

Reading: **blind noise removal pays a factor `n / ln N` in capability loss over the embedder;
localization to `s` coordinates reduces it to `s / ln N`.** Localization is worth exactly `n/s`.
Without it, removal by noise is infeasible for any mark that cost the embedder more than a
fraction `ln N / n` of the loss the remover can tolerate (prediction P3).

## Proposition 23.4 (requantization). Preliminary (proof)

Let `Q_Δ` round to a uniform grid of step `Δ` (the argument is per binade for floats), and let
a bit `b ∈ {±1}` be embedded in a block of `n_b` coordinates as `δ_i = b ε s_i`, `0 < ε < Δ`.

(a) *Snap to the source grid.* If the clean `w` is on the grid and `ε < Δ/2`, then
`Q_Δ(w + δ) = w`: the mark is removed exactly, the output is the clean checkpoint, and the
capability cost is zero. No detection is needed.

(b) *Deterministic rounding of an off-grid host leaves a Z-channel.* If the clean values are
uniformly placed within their cells, then for V-informed, `D_i = Q_Δ(w_i + δ_i) − Q_Δ(w_i)` is
`b s_i Δ` with probability `ε/Δ` and 0 otherwise, never of the wrong sign. The bit is decoded
without error unless every `D_i` is zero, so

    P[bit error] = ½ (1 − ε/Δ)^{n_b} ≈ ½ exp(−n_b ε / Δ).

Removal by plain rounding needs `Δ ≳ n_b ε`, linear in the block length, not `√n_b`.

(c) *Dithered rounding* (`Q_Δ(w' + U)`, `U` uniform on a cell, unknown to the verifier) is an
additive-noise channel of variance about `Δ²/6` on top of rounding, and the error is
`≈ Q(ε √n_b / (Δ/√6 · c))` with `c` of order one: removal needs only `Δ ≳ ε √n_b`.

*Proof.* (a) `|δ_i| < Δ/2`. (b) `w_i + b ε s_i` crosses a rounding boundary iff `w_i` lies
within `ε` of it on the appropriate side, probability `ε/Δ`, and the crossing is in direction
`b s_i`. (c) The dither randomizes the boundary independently of `w`. ∎

So a deterministic format conversion is a weak eraser against an informed verifier (weaker than
Gaussian noise of the same variance by a factor `√(Δ/ε)` in amplitude), a randomized one is as
strong as noise, and snapping to the grid the model was *originally* released on is free and
exact for sub-half-step marks. Prediction P4.

## Proposition 23.5 (training-noise fingerprints). Preliminary (proof)

For the scheme of 21.2b with nearest-copy verification, a displacement `x` causes
misidentification iff `⟨x, w_{m'} − w_m⟩ > ½ ‖w_{m'} − w_m‖²` for some `m' ≠ m`. A remover does
not know the other copies. If the directions to them are uniform on the sphere given `x` and
the copies are at distance `Δ`, misidentification needs

    ‖x‖ ≳ Δ √n / (2 √(2 ln N)).

Any displacement orthogonal to the other copies' directions never causes misidentification,
whatever its size. Weight-space perturbation bounded in norm therefore cannot remove such a
fingerprint; and making the verifier answer ⊥ ("not one of ours") requires leaving the copy's
neighbourhood, i.e. `‖x‖` of the order of the distance between unrelated training runs.

*Proof.* `‖w_m + x − w_{m'}‖² < ‖x‖²` rearranges to the stated inequality; for a uniform
direction `u`, `⟨x, u⟩` is approximately `N(0, ‖x‖²/n)`; union bound over `N`. ∎

## Theorem 23.6 (a function bottleneck removes weight-space information). Preliminary (proof)

Let the remover train a fresh student (initialization and optimizer independent of `w'`) using
only `T` tokens sampled from the suspect model, `y_t ~ f_{w'}(· | x_t)`, where each context
`x_t` may depend on earlier samples and on public data. Then for every verifier, including
V-aligning with white-box access to the student,

    I(M; student | W, K) ≤ I(M; y_{1:T} | W, K) ≤ Σ_t E KL(f_{w+δ_M}(·|x_t) ‖ f̄(·|x_t)) ≤ T κ,

with `f̄` the average over `M` and `κ = max_{m, x} KL(f_{w+δ_m}(·|x) ‖ f̄(·|x))` over the
contexts used. By Fano, identification among `N` recipients needs `T ≥ (ln N − ln 2·…)/κ`
tokens; if `Tκ < ½ ln N − ln 2` the error is at least ½.

*Proof.* The student is a function of the transcript and independent randomness (data
processing); chain rule for mutual information over tokens; each term is the conditional mutual
information of one sample, bounded by the maximal divergence to the mixture. ∎

Notes. (i) Soft-label distillation (full logits) has no such bound: real-valued outputs can
carry the mark verbatim. The bound needs sampled tokens, or logits with added noise.
(ii) For an additive mark, `κ = O(‖δ‖²)` (prediction P10), so marks cheap in weight space leak
almost nothing per token. (iii) Function-space fingerprints (trigger-response pairs, e.g. Xu et
al. 2024, "Instructional fingerprinting of large language models") have large `κ` only on
trigger contexts; contexts that never reach a trigger contribute zero. (iv) The capability cost
is the distillation gap, which is not bounded by this theory and is large in practice. This is
the one universal remover: its guarantee does not depend on the scheme, and its cost does not
depend on the mark.

## Theorem 23.7 (no blind certificate of removal). Preliminary (proof)

Let `R` be any blind remover and `C(w', R(w'))` any procedure that outputs "removed". If `C`
fires with probability `p` on marked inputs of the 21.2b scheme, it fires with the same
probability `p` on clean inputs, and by 23.5 the claim is false on the marked ones unless `R`
moves the checkpoint by the distance between unrelated training runs.

*Proof.* The laws of the input are identical in the two cases. ∎

A removal claim is therefore always relative to a named class of schemes and verifiers, and can
only be confirmed by the original verifier. A detector going silent after removal is not
evidence: for the fragile-channel classes it is implied, and for the others it is uninformative.

## What blind removal can and cannot do

| Mark class | Remover | Verifier defeated | Capability cost | Guarantee |
|---|---|---|---|---|
| sub-half-step residue off the source grid | snap to source grid | all | zero | exact (23.4a) |
| low-bit channel | re-randomize low `b` bits | all, for content in those bits | relative `2^{b−p}` per weight | exact for that channel |
| position-coded, any amplitude | unit permutation | V-blind, V-informed | zero | not V-aligning (23.1) |
| dense additive, amplitude `ε` | Gaussian noise / dithered requantization | all | `n/ln N` × embedder's | 23.2-23.3; infeasible blind for large `n` |
| the same, localized to `s` coordinates | noise on those | all | `s/ln N` × embedder's | 23.3 |
| any weight-space mark | sampled-token distillation into a fresh model | all | distillation gap | 23.6 |
| training-noise fingerprint | bounded perturbation | none | – | impossible (23.5) |

Universal bounded-cost blind removal is impossible (23.5, 23.7). Removal *without detection* is
possible exactly for marks confined to channels that the model's function does not depend on and
that can be re-randomized or projected wholesale.
