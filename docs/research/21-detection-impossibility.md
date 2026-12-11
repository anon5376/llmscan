# 21. When blind detection is impossible

Notation from file 20. All logarithms natural unless "bits" is written.

## Theorem 21.1 (two-point bound). Established

For any test `φ`, `α + β ≥ 1 − TV(P0, P1)`. If `P1` is a mixture over keys, `P1 = E_K P_{1,K}`,
the bound uses the mixture, not the individual `P_{1,k}`.

*Proof.* Neyman-Pearson lemma; see Lehmann & Romano Thm 15.1.1. ∎

The mixture is what makes keyed marks hard: a verifier tests `P0` against one `P_{1,k}`; a blind
detector must test against the average over all keys.

## Theorem 21.2 (closure of the null). Preliminary (proof)

If `P1 ∈ 𝒫0`, or more generally `P1` is a mixture of members of `𝒫0`, every test of size `α`
over `𝒫0` has power at most `α` against `P1`.

*Proof.* `E_{P1} φ = ∫ E_P φ dμ(P) ≤ sup_{P ∈ 𝒫0} E_P φ = α`. ∎

This is elementary, and it is the main obstruction. A blind detector's power is limited not by
the size of the mark but by the researcher's ignorance of `P0`. Three corollaries.

**Corollary 21.2a (scale family).** If `𝒫0 ⊇ {N(θ, σ²I) : σ ∈ [σ_lo, σ_hi]}` and the mark adds
independent `N(0, ε²)` noise from a keyed generator, with `σ² + ε² ≤ σ_hi²`, the marked law is in
`𝒫0`. Power ≤ α at any `n`. The keyed verifier correlates `w' − w` with the generator output and
succeeds with both errors `Q(ε√n / (2σ_v))` for any verifier-side noise `σ_v`.
Hidden assumption (file 90 §4): the verifier holds the clean `w` (V-informed), and `σ_v` is the
noise added to the suspect after marking; the formula says nothing about a suspect that is an
independently trained model, for which `w' − w` is of the size of the weights.

**Corollary 21.2b (a perfectly undetectable fingerprint always exists). Preliminary (proof).**
Let training be stochastic: `W = Train(S)` for a seed `S` that also drives data order and noise,
and let `P0` be the law of `Train(S)`, `S` uniform. Define the scheme
`Embed(·, k, m) = Train(PRF_k(m))`, and let the verifier return the `m` whose stored (or
regenerated) copy is nearest to the suspect. Then:

1. If `PRF_k` is replaced by a truly random function, `P1 = P0` exactly, so every detector has
   power exactly equal to its size. With a pseudorandom function, any polynomial-time detector's
   advantage is at most the PRF distinguishing advantage.
2. The verifier is correct whenever copies are distinct, which holds with probability one for
   continuous training noise, and with probability `≥ 1 − N² 2^{-b}` when the copies differ in
   at least `b` near-uniform stored bits (birthday bound).
3. The same holds if only the last `T` steps, or a fine-tuning pass, are re-run per recipient,
   with `P0` the law of that pipeline.

*Proof.* (1) `Train(PRF_k(m))` with a random function and fixed `m` is `Train` of a uniform
seed. (2) Nearest-copy decoding fails only on ties or collisions. (3) Same argument with the
shorter pipeline. ∎

Consequence: **no universal blind detector exists.** For every detector with false-positive rate
`α` on clean checkpoints there is a fingerprinting scheme, with a working informed verifier and
zero capability cost, against which its power is `α`. This does not depend on computational
assumptions when the seed is truly random, and it needs no "embedding" in the usual sense: the
identifying information is the realization of the training noise itself.
Limits of this statement (file 90 §4): (i) the distributor must run the stochastic pipeline once
per recipient, so the capability cost is zero but the compute cost is one training or fine-tuning
run per copy; (ii) the verifier must keep every copy (it is V-informed, a database lookup), and
its correctness is shown only for an unmodified copy, not after fine-tuning, quantization or
merging; (iii) in case 3 the null `P0` is the law of the fine-tuning pipeline, so the result is
about detectors that do not hold the public base model. None of this was run on a model.
Related **Established** results: undetectable backdoors under cryptographic assumptions
(Goldwasser, Kim, Vaikuntanathan & Zamir 2022, "Planting undetectable backdoors in machine
learning models"); undetectable output watermarks (Christ, Gunn & Zamir 2024, "Undetectable
watermarks for language models"). 21.2b is the weight-space analogue and is simpler because the
distributor controls the randomness of training.

**Corollary 21.2c (uniform low bits).** Write `w = (h, l)` with `l` the lowest `b` mantissa
bits of every value. If under `P0` the bits `l` are uniform and independent of `h`, then
replacing `l` by a one-time-pad encryption of any payload gives `P1 = P0`. With a stream cipher
the advantage of a polynomial-time detector is at most the cipher's distinguishing advantage.
Capacity `nb` bits, relative perturbation at most `2^{b−p}` for a `p`-bit mantissa.

*Proof.* A uniform pad makes the ciphertext uniform and independent of `h`. ∎

Whether real checkpoints satisfy the hypothesis is an empirical question (prediction P1).
**Established** background: LSB steganography and its perfect security under a uniform cover
(Cachin 1998).

## Theorem 21.3 (keyed spread-spectrum marks: the blind/keyed gap). Preliminary (proof)

Give the detector far more than it has: `P0 = N(θ, σ²I_n)` with `θ` and `σ` **known**. The mark
is `w' = w + ε s`, `s` uniform on `{−1, +1}^n`, derived from the key. Then

    χ²(P1 ‖ P0) = cosh(ε²/σ²)^n − 1 ≤ exp(n ε⁴ / (2σ⁴)) − 1,
    TV(P0, P1) ≤ ½ √(exp(n ε⁴ / 2σ⁴) − 1).

So if `ε/σ ≤ c · n^{-1/4}` then `α + β ≥ 1 − ½√(e^{c⁴/2} − 1)`; for `c = 0.5`, `α + β ≥ 0.91`.
The key-only (V-blind) verifier `T = ⟨w' − θ, s⟩ / (σ√n)` has both errors `Q(ε√n / 2σ)`, negligible
once `ε/σ ≫ n^{-1/2}`. A V-informed verifier computes `⟨w' − w, s⟩ = εn` without noise and has no
lower threshold; the lower edge of the window below is for key-only verification
(corrected after review, file 26 §9). Hence for

    n^{-1/2} ≪ ε/σ ≪ n^{-1/4}

the mark is verifiable with the key and close to undetectable without it. The upper edge is not
sharp: at `ε/σ = n^{-1/4}` the optimal test already reaches `α + β ≈ 0.73` (reviewer's
Monte-Carlo, `n = 10^4`). A payload of `k` bits spread
over `k` disjoint blocks needs `ε/σ ≥ z √(k/n)` for per-bit error `Q(z)`.
The energy test `Σ (w_i − θ_i)²/σ² > n + z_α √(2n)` has power `Φ(√(n/2)·ε²/σ² − z_α)`
(normal approximation), so the `n^{-1/4}` rate is tight.

*Proof.* Second-moment method (Ingster & Suslina 2003, *Nonparametric Goodness-of-Fit Testing
Under Gaussian Models*, §3.3): with `L = dP1/dP0`,
`E_0 L² = E_{s,s'} exp(ε²⟨s, s'⟩/σ²) = Π_i E exp(ε² s_i s'_i / σ²) = cosh(ε²/σ²)^n`, and
`cosh x ≤ e^{x²/2}`. `TV ≤ ½√χ²` by Cauchy-Schwarz. The verifier statistic is `N(0,1)` under
`P0` and `N(ε√n/σ, 1)` under `P_{1,s}`; threshold at the midpoint. The energy statistic has mean
shift `nε²/σ²` and standard deviation `√(2n)(1 + o(1))`. ∎

This is the weight-space form of the square-root law of steganography (**Established**: Ker,
Pevný, Kodovský & Fridrich 2008, "The square root law of steganographic capacity"), here with a
*fourth-root* amplitude threshold because the embedder perturbs every coordinate. For
`n = 1.3e8` and a 64-bit identity at per-bit `z = 6`: keyed threshold `ε/σ = 0.0042`, blind
threshold `n^{-1/4} = 0.0094`. The window exists at realistic sizes and widens with `n`.

What is `σ`? It is the spread of the clean law around its typical point in the directions the
mark uses. A real detector does not know `θ`, so its effective `σ` is the full spread of its
prior over trained weights, which is of the order of the weights themselves. Then the blind
threshold is `ε ≈ rms(w) · n^{-1/4}`, about 1% of the weight scale for `n = 1e8`, and is further
destroyed by Theorem 21.2 unless the marginal law of clean weights is known to that precision.

## Theorem 21.4 (invariance). Established tool, Preliminary application

Let `H ≤ G` be a compact group of function-preserving maps under which every `P ∈ 𝒫0` is
invariant (file 20: the permutation symmetries). If the distributor applies a uniformly random
`h ∈ H` after embedding (and inverts it before verifying, by alignment with the clean copy),
then for every test `φ` the `H`-averaged test `φ̄(w) = E_h φ(h·w)` has the same size and the same
power. So a blind detector gains nothing from the order of neurons or heads, and any detection
statistic may be taken to be a function of the multiset of units.

*Proof.* `E_{P1∘h} φ = E_{P1} φ̄` and `E_P φ̄ = E_P φ` for invariant `P` (Hunt-Stein averaging for
compact groups, Lehmann & Romano §8.5). ∎

## Proposition 21.5 (sub-threshold low-rank marks). Established

Let a matrix be `X = θ u vᵀ + σ Z`, `Z` an `m×n` matrix of i.i.d. unit-variance entries, `u, v`
unit vectors independent of `Z`. The top singular value of `X` separates from the noise bulk
edge `σ(√m + √n)` iff `θ > σ (mn)^{1/4}`; above it, `s_1 → √((θ² + σ²m)(θ² + σ²n))/θ`. Below
the threshold the top singular value and vector do not separate from the bulk, and no
test based on the spectrum has power tending to one. Corrected in the scientific review (file 90
§4): an earlier wording said they "carry no information about the spike". That is stronger than
the cited result: Onatski, Moreira & Hallin show that below the threshold the likelihood-ratio
test on the eigenvalues has asymptotic power strictly between its size and one. The statement
also needs `m, n → ∞` with `m/n` fixed and entries with a finite fourth moment.
(Benaych-Georges & Nadakuditi 2012, "The singular values and vectors of low rank perturbations
of large rectangular random matrices"; Onatski, Moreira & Hallin 2013, "Asymptotic power of
sphericity tests for high-dimensional data".)

For trained weights the noise model is false: spectra are heavy-tailed with many outliers
(**Established**: Martin & Mahoney 2021, "Implicit self-regularization in deep neural
networks"). There is then no bulk edge to compare against, and by Theorem 21.2 a planted
direction no larger than the directions training itself produces is not identifiable. The
operative threshold is the matrix's own leading singular values, not `σ(mn)^{1/4}`
(prediction P5).

## Summary: detection is impossible when any one of these holds

1. The marked law lies in the set of clean laws the researcher cannot exclude (21.2). This
   includes every scheme that is "a different training outcome" (21.2b).
2. The mark occupies a channel that is already uniform noise in clean checkpoints (21.2c).
3. The mark is a keyed pseudo-random perturbation with per-coordinate amplitude below
   `σ n^{-1/4}`, where `σ` is the clean spread known to the detector (21.3).
4. The mark is a low-rank direction with delocalized `u, v`, no stronger than the matrix's own
   spectrum, and the test is spectral (21.5). A sparse direction is detectable below the
   spectral threshold by entrywise tests: one entry of size `0.5 σ(mn)^{1/4}` in a 1500×600
   Gaussian matrix is a 15.6σ value with no spectral outlier. For trained weights item 4 is a
   heuristic appeal to 21.2, not a consequence of 21.5.

In each case the correct output of a blind detector is `insufficient-evidence`, not
`no-evidence`. In cases 1 and 2 power equals size, so `P[mark | no detection]` equals the prior.
In case 3 total variation is small but not zero, and for a prior that puts mass on detectable
schemes a silent detector does lower `P[mark]`. The accurate statement: silence does not lower
the posterior of the undetectable classes (corrected after review, file 26 §5).
