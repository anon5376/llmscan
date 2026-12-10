# REVIEW-proofs: adversarial review of files 20-23 (and the claims of 24-25 that rest on them)

> Written by an independent child session asked to refute files 20-23; reproduced here unedited
> below this note. Applied afterwards in files 20-23 and 25 (each edit cites the section here):
> §1-§11, §13 (text only), §15. `channels.py` now recognises F16 upcasts (§8) and `checks.py`
> measures the 0.4-ulp case on real weights (§7). Not applied: §12 (constants in 22.2 and 22.4,
> lag-`p` test for periodic payloads), §14 and §16 (missing assumptions in 23.1 and 21.2b). File
> 24 is left as registered; where a prediction was mis-specified, file 25 says so.

Reviewed at `toolkit/theory` @ `1040466`. Numerical checks: Python 3.11.18, NumPy 2.4.6, 8 CPUs, seeds fixed in each script (Appendix; outputs are verbatim).
Nothing was run on real checkpoints: every check is a synthetic construction, so file 25's measured numbers are challenged only where a synthetic experiment or an argument reaches them.

**Limits of this review.** Citations were checked from memory only (no library access, no web lookups). "Exists" below means I recognise authors, title, venue and the result attributed; section and theorem numbers are unverified unless I say otherwise. The proofs were re-derived by hand; the scripts test the constants.

## Verdict table (ordered by severity)

| # | Statement | Verdict | One line |
|---|---|---|---|
| 1 | 22.5 as used in file 20 and the file-22 summary ("exchangeability detects and localizes localized marks, distribution-free") | **wrong** | (a)-(c) are true, but by 21.2 the test has power = size against any mark whose unit is chosen by the key |
| 2 | 23.6 notes and removal table ("the one universal remover", "any weight-space mark / all verifiers") | **wrong as a conclusion**; theorem correct | the bound only bites for `T ≲ ln N/κ ≈ 4e5` tokens, where the student is useless |
| 3 | "Universal bounded-cost blind removal is impossible (23.5, 23.7)" | **not proved** | 23.5 bounds a norm, not a capability cost, and needs an aligning verifier with a rejection radius |
| 4 | 23.3 headline "blind noise removal pays `n/ln N`" (and P16) | **correct with a missing assumption** | true for isotropic noise only; curvature-shaped noise against a random-sign mark is cheaper by `(Σ√h_i)²/(n Σh_i)` |
| 5 | File 21 summary: "`P[mark | no detection]` equals the prior", and item 4 | **wrong** | holds only when power = size exactly; item 4 has a one-line counterexample |
| 6 | 23.2 achievability inequality, and the "erasing" level used in P3 | **wrong constant / wrong inequality** | at `σ_a = ε√(n/4 ln N)` the mark survives; the true threshold is `ε√(n/2 ln N)` |
| 7 | 23.4(a) for floats, P4c, P17 | **correct with a missing assumption** | marks in (¼, ½) ulp survive the cast on every power-of-two value (0.8% of BF16 weights) |
| 8 | 22.1 "BF16/F16 … 16 zero low bits" | **wrong for F16** | an F16 upcast leaves 13 zero bits; `channels.py` tests 16 and misses it |
| 9 | 21.3 verifier and window; 21.2a error formula | **mislabelled / factor 2** | the statistic is the key-only verifier; an informed one has no lower threshold |
| 10 | File 25, P4a explanation | **wrong mechanism** | the host is on the BF16 lattice with ulp ≈ 5ε; not a density effect |
| 11 | 22.6 | **correct**; "tight" and the summary row are not | bound never tight within `(√m−√n)/(√(m−n)−√n)`; it excludes, it does not identify |
| 12 | 22.2, 22.4 | **correct with wrong constants** | Stein exponent applies to one error only; factor 2 in the pair statistic |
| 13 | File 20 symmetry table, `P0` invariance | **incomplete** | two exact symmetries in the unchanged format are missing; invariance fails for block-quantized formats |
| 14 | 23.1 | **correct with missing assumptions** | head matching needs basis-invariant features; (b) needs a conditioning assumption |
| 15 | 22.7 "symmetry re-randomization is not forensically silent" | **overstated** | a 0.5% rescaling is below the sampling noise of the gauge statistic |
| 16 | 21.2b | **correct**, with a definitional mismatch | `Embed` ignores its input, so fidelity "≤ D_w" holds only in distribution |
| 17 | 21.1, 21.2, 21.2c, 21.3 (bound), 21.4, 21.5 (statement), 22.3, 22.5(a)-(c), 23.2 converse, 23.3 minimax, 23.4(b),(c), 23.5 inequality, 23.6 inequality, 23.7 first sentence | **correct** | details and what was checked in section 17 |

---

## 1. Proposition 22.5 does not deliver what files 20 and 22 claim from it — wrong as used

**Claims.** File 20: "The exchangeability class is the only one giving a distribution-free valid p-value from one checkpoint … and the only one that localizes." File 22 summary: "concentrated in few units of an exchangeable kind | exchangeability | 22.5, localizes". File 22: "Exchangeability detects *localized* marks only."

**Refutation.** Let the clean units be exchangeable and let the mark alter the unit `J`, with `J` uniform (chosen by the key, or simply unknown to the analyst). For any permutation `π`, the permuted marked law is "clean exchangeable law with unit `π(J)` altered", and `π(J)` is again uniform. So the marked law is exchangeable. It therefore belongs to the null class {exchangeable laws}, and by the authors' own Theorem 21.2 **every** test whose size is `α` over that class has power ≤ `α`, whatever the size of the mark. The same holds after the random permutation of Theorem 21.4, for any mark at all.

22.5(a) itself is correct, and it is exactly this: the p-value for a unit *fixed in advance* is valid and has power `α` on average over where the mark is. 22.5(b) already says the maximum gives nothing. So no part of 22.5 detects or localizes anything.

Strengthening the null to i.i.d. units does not rescue it. Take `F = (1 − 1/L)·G + (1/L)·δ_far`. Under `F^L`, with probability `(1−1/L)^{L−1} ≥ 1/e` exactly one unit sits at the far point, and conditionally the sample has the law of "`L−1` clean units from `G` and one outlier at a uniform position". Hence `F^L ≥ e^{-1}·P1` as measures, and any test of size `α` over all i.i.d. nulls has power ≤ `e·α`.

What detects a localized mark is an *outlier* test, which needs a distributional assumption on clean units (tail shape), or 22.5(c), which needs the independence assumption the file already calls unproved. Neither is distribution-free.

**Numerical check** (script `c2_225.py`): a 50σ outlier on a uniformly placed unit of 100; rank test of 22.5(a) at `α = 0.05`: size 0.0503, power 0.0497. Contaminated i.i.d. null produces exactly one such outlier with probability 0.369, giving power ≤ 2.705 α.

## 2. Theorem 23.6 is correct, but it does not make distillation a "universal remover"

**The inequality is correct.** I checked the one non-obvious step: the per-token term is `I(M; y_t | past) = E KL(f_M ‖ posterior mixture)`, not the divergence to the prior mixture `f̄` written in the statement. It is still bounded by `E KL(f_M ‖ f̄(·|x_t))`, because `E_M KL(P_M ‖ q) = I + KL(mixture ‖ q) ≥ I` for any reference `q` measurable in the past, and `f̄(·|x_t)` is. The proof should say this. Fano steps are right: `Tκ < ½ ln N − ln 2 ⇒ error ≥ ½`.

**What it gives.** The guarantee holds only for `T ≤ (ln N − ln 2)/κ`. With file 25's own numbers (`κ ≈ 1.06e-4` and `3.3e-5` nats/token) that is `T ≤ 4.1e5` and `1.3e6` tokens for `N = 2^64`. No student is distilled from 4e5 tokens. At a useful `T = 1e9` the bound allows `1e5` nats, against `ln N = 44`. So:

- Note (iv), "This is the one universal remover: its guarantee does not depend on the scheme" — unsupported at any `T` for which the student has capability.
- Removal table row "any weight-space mark | sampled-token distillation | all | 23.6" — unsupported for the same reason.
- The row also contradicts 21.2b/23.5: a training-noise fingerprint is a different *function* per recipient, `κ` is of the order of the KL between independently trained models, and a verifier holding the copies can score the student's outputs under each `f_{w_m}`.

**File 25, P10, uses two different formulas.** The registered "more than 4e5 tokens" is `(ln N − ln 2)/κ = 4.37e5` at `κ = 1e-4`. The reported "about 2.0e5" (SmolLM2) and "6.4e5" (Qwen) are `(½ ln N − ln 2)/κ`. On the registered formula SmolLM2 gives `4.1e5`, which meets "more than 4e5"; only the `KL < 1e-4` clause fails. Also `κ` in the theorem is a maximum over contexts and a divergence to the mixture; P10 measures an average of `KL(clean ‖ marked)` on one passage. The averaged form `Σ_t E KL` is what should be quoted.

## 3. "Universal bounded-cost blind removal is impossible (23.5, 23.7)" is not proved

**23.5, the inequality: correct.** `‖w_m + x − w_{m'}‖ < ‖x‖ ⇔ ⟨x, w_{m'} − w_m⟩ > ½‖w_{m'} − w_m‖²`. The threshold `‖x‖ ≈ Δ√n/(2√(2 ln N))` is confirmed by simulation (`c6_misc.py`: `n = 2000`, `N = 5000`; misidentified in 0/40 at 0.8×, 2/40 at 1.0×, 40/40 at 1.3×).

**The conclusions drawn from it are not.**

- *Norm is not capability cost.* A neuron permutation moves the checkpoint by about `√2‖w‖` at zero cost. 23.5 as stated (plain nearest copy) is defeated by it; the proposition needs "V-aligning" in its hypothesis and then inherits 23.1's separation condition.
- *A pure nearest-copy verifier never answers ⊥*, so it attributes every unrelated model to some recipient. Any usable verifier has a rejection radius `ρ`, and removal means `‖x‖ > ρ` after alignment. Nothing in files 20-23 shows that a displacement of norm `ρ` costs capability: the quadratic model of 23.3 gives cost `½ xᵀHx`, which is zero along null directions of `H`. "Impossible" in the removal table is therefore a statement about norm-bounded removers against a threshold-free verifier.
- For variant 3 of 21.2b (only the last steps re-run), `Δ` is small and so is any sensible `ρ`.

**23.7.** The first sentence is correct (identical input laws, exactly so only for a truly random seed function; computationally otherwise). The second clause inherits the gaps above. The title overstates: `C` = "the aligned distance from `w'` to `R(w')` exceeds `D`" is a blind certificate that is sound against every nearest-copy verifier with rejection radius ≤ `D`. The closing sentence of 23.7 ("always relative to a named class of schemes and verifiers") is the accurate form.

## 4. Corollary 23.3: the factor `n/ln N` assumes the remover's noise is isotropic

The minimax identity `min_Σ max_δ ½δᵀΣ^{-1}δ = n D_w/(2D_a)` is correct (checked; it is also a saddle point, `max_C min_Σ` gives the same value with `C' ∝ I`). It needs `H ≻ 0`, which is not stated; with a singular `H` both sides degenerate.

But it covers a mark shaped by `H^{-1/2}`. The marks in 21.3, 23.2, P3 and P16 are random-sign, i.e. isotropic. Against those, in the eigenbasis of `H` with noise variances `τ_i`, the information bound is `Σ ε²/(2τ_i)` and the cost `½Σ h_i τ_i`. Minimising cost at fixed information gives `τ_i ∝ h_i^{-1/2}` and

    D_a(shaped) / D_a(isotropic) = (Σ_i √h_i)² / (n Σ_i h_i)  ≤ 1,

with equality only for a flat spectrum. `H` (or the Fisher matrix) is computable from the suspect model and public text, so this remover is blind. `c6_misc.py`: the ratio is 0.36 for a lognormal spectrum with log-sd 2, 0.031 with log-sd 4, 0.018 for `h_i = i^{-1.5}`.

So "blind noise removal pays a factor `n/ln N`", "Localization is worth exactly `n/s`" and P16 hold for isotropic noise, or for an embedder who shapes by curvature. This is inside the same quadratic model the corollary assumes; it says nothing about whether that model holds at these amplitudes.

P3 does not test the ratio either: `+23.9` nats is above `ln(49152) = 10.8`, the NLL of a uniform guess, so the model is destroyed and far outside any quadratic range; and the mark's cost (`−0.0003`) is below measurement noise.

## 5. File 21 summary: two false sentences

**"`P[mark | no detection]` equals the prior. A confidence below the prior is never justified."** With prior `π`, `P[mark | φ = 0] = π(1−power) / (π(1−power) + (1−π)(1−α))`, which equals `π` iff power = `α`. That is true for 21.2, 21.2b, 21.2c. It is false for case 3: Theorem 21.3 leaves `TV > 0` (at `c = 0.5`, measured `TV = 0.064`), and false for any prior that puts mass on detectable schemes, where a silent detector legitimately lowers `P[mark]`. Correct form: the posterior of the *undetectable classes* is not reduced.

**Item 4, "detection is impossible when … the mark is a low-rank direction no stronger than the matrix's own spectrum (21.5)".** 21.5 is about tests based on the spectrum, in i.i.d. noise. Counterexample: `u = e_i`, `v = e_j`. The mark is one entry of size `θ`. At `θ = 0.5 σ(mn)^{1/4}` in a 1500×600 Gaussian matrix there is no spectral outlier (`s1/s2 = 1.007`) and the entry is a 15.6σ value where the null maximum is about 5.2σ (`c6_misc.py`). Sparse or structured `u, v` are detectable below the spectral threshold by non-spectral tests. For trained weights the file's own argument is an appeal to 21.2 with no stated `𝒫0`; it is a heuristic, not a consequence of 21.5.

**21.5, the statement: correct**, with two unstated assumptions: the limit `m, n → ∞` with `n/m` fixed, and a finite fourth moment for the edge `σ(√m+√n)` (for non-Gaussian entries, also delocalised or random `u, v` for the cited theorem to apply verbatim). I re-derived the threshold and the limit from the normalised form (`θ' > (n/m)^{1/4}`, `s → √((1+θ'²)(c+θ'²))/θ'`) and checked them numerically: `s1` within 2% of the formula at 1.2-2× threshold. Both citations exist and say this; Onatski-Moreira-Hallin is for the spiked covariance model, equivalent here when `u` is Gaussian.

**P5 (file 25): the diagnosis is right.** For `m = n` the formula gives `s1/edge = (t + 1/t)/2` at `θ = t ×` threshold, which reaches 1.1 at `t = 1.56`. The registered ±20% criterion contradicted 21.5's own formula.

## 6. Theorem 23.2: converse correct; achievability inequality false as written; P3 uses the wrong level

**Converse: correct.** `I ≤ ½Σ ln(1+Var_i/σ_a²)` (Gaussian maximum entropy plus Hadamard), then `ln(1+x) ≤ x`, data processing, Fano. The statement defines `ε̄` by the unconditional variance while the bound conditions on `(W, K)`; this is fine because the conditional mean minimises the mean square, but it should be said, since `δ_M` may depend on `W, K`. Arithmetic checked: `√(n/ln N) = 1712` for `n = 1.3e8`, `N = 2^64`.

**Achievability: `P[M̂ ≠ M] ≤ N exp(−nε²/4σ_a²)` is false for a random codebook.**
- Literal counterexample: as `σ_a → 0` the bound tends to 0, but two random codewords coincide with probability `2^{-n}`. `c4_232.py`, `n = 8`, `N = 16`, `σ_a = 10^{-3} ε`: observed error 0.0286, stated bound 0.
- The reason: the proof replaces the random number of differing coordinates by its mean `n/2`. Averaging correctly, the pairwise factor per coordinate is `(1 + e^{-x})/2 = e^{-x/2} cosh(x/2)` with `x = ε²/2σ_a²`, larger than the claimed `e^{-x/2}`. The correct bound is `N (e^{-x/2} cosh(x/2))^n ≈ N exp(−nε²/4σ_a² + nε⁴/32σ_a⁴)`.
- The correction is negligible when `σ_a ≫ ε n^{1/4}`, which covers the regime of interest, so the conclusion `σ_a* ≍ ε√(n/ln N)` stands.

**The constants.** Survival is proved below `nε²/(4 ln N)` and failure above `nε²/(ln N − 2 ln 2)`: a factor 4 in variance between them. The actual threshold for a random binary codebook at low SNR is the capacity point `σ_a² = nε²/(2 ln N)`.

`c4_232.py`, `N = 2^16`, `n = 3000`, nearest-codeword decoding, 300 trials per row:

| `σ_a²/ε²` | `σ_a/ε` | identification error |
|---|---|---|
| `n/(4 ln N)` | 8.22 | 0.013 |
| `n/(2 ln N)` | 11.63 | 0.373 |
| `n/(ln N − 2 ln 2)` | 17.58 | 0.890 |
| twice that | 24.87 | 0.990 |

**Consequence for P3.** P3 calls `σ_a = ε√(n/(4 ln N))` ("about 0.8 rms") "the level 23.2 requires to erase a 64-bit identity". By 23.2 that is the level below which the mark *survives*; at it, both of the theorem's bounds are vacuous, and a coded identity is still decoded (random-coding exponent at rate `C/2` gives error about `N^{-(√2−1)²} = 5e-4` for `N = 2^64`). The level at which 23.2 proves error ≥ ½ is `1.74` rms, twice as large; the capacity point is `1.21` rms. The qualitative claim (cost ratio of order `n/ln N`, subject to section 4) is unaffected.

## 7. Proposition 23.4(a) fails at binade boundaries of a float grid

For a uniform grid (a) is correct. The parenthesis "per binade for floats" hides a failure: just below a power of two the spacing is half the spacing above it. A value `w = 2^e` marked downward by `ε` rounds to `w` only if `ε ≤ ¼ ulp(w)`; at exactly ¼ ulp it is a tie that goes to `w` because its mantissa is even.

`c5_234.py`, clean BF16 host, 4e6 values, mark `±frac·ulp`, cast back with round-to-nearest-even:

| mark | elements not restored | all on powers of two | sign of mark readable from them |
|---|---|---|---|
| 0.10 ulp | 0 | - | - |
| 0.25 ulp | 0 | - | - |
| 0.30 ulp | 16,855 (0.42%) | yes | 100% |
| 0.40 ulp | 16,951 | yes | 100% |
| 0.49 ulp | 16,766 | yes | 100% |

0.85% of BF16 values of a Gaussian tensor have a zero mantissa, and half of those are marked downward. On a 1e8-parameter model that leaves about 4e5 coordinates carrying the mark's sign exactly, more than enough for a 64-bit identity.

- 23.4(a) needs `ε < ¼ ulp` (half the *smaller* adjacent step), or "uniform grid".
- **P4c passed because `checks.py` uses exactly 0.25 ulp**, the tie case. It is not evidence for "sub-half-ulp".
- P17 ("every mark confined below half a step … is removed") is false for float formats as worded.
- Removal table row 1 ("sub-half-step … exact") needs the same correction.

**23.4(b): correct** under its hypothesis, for a verifier that knows the grid. A remover who rounds on a secretly shifted grid (subtractive dither) turns this into additive uniform noise of variance `Δ²/12`, so the "linear in `n_b`" requirement is a property of the *publicly known* grid.

**23.4(c): correct for the linear verifier with `c = 1`**; the optimal verifier does better. `c5_234.py`: at `n_b = 400`, `ε/Δ = 0.05`, linear statistic 0.0077 (formula 0.0072), exact likelihood-ratio verifier 0.0005. The Fisher information of stochastic rounding, `E[1/(p(1−p))]`, diverges logarithmically, so `c` shrinks like `1/√ln(Δ/ε)` rather than being a constant. `Δ ≳ ε√n_b` survives up to that logarithm.

## 8. Proposition 22.1: an F16 upcast has 13 zero low bits, not 16

F16 has 10 mantissa bits, F32 has 23. `c6_misc.py`: after `float16 → float32` the number of always-zero low bits is 13, and only 12.5% of words have their low 16 bits zero; for BF16 it is 16 and 100%. `channels.py` classifies an upcast by `(word & 0xFFFF) == 0`, so an F16-origin F32 tensor is not recognised as `deterministic`; it falls to the `> 0.5·count` branch or to the bit tests. The proposition itself (size 0, power `P1[c ≠ 0]`) is trivially correct.

## 9. Theorem 21.3: the bound is right; the verifier is mislabelled; 21.2a is off by a factor 2

**Checked and correct:** `E_0 L² = cosh(ε²/σ²)^n`; `cosh x ≤ e^{x²/2}`; `TV ≤ ½√χ²`; `1 − ½√(e^{1/32} − 1) = 0.9109`; `6√(64/1.3e8) = 0.00421`; `(1.3e8)^{-1/4} = 0.00937`; block payload `ε/σ = z√(k/n)`.

`c1_213.py`, `n = 10^4`, 20,000 draws, exact likelihood-ratio test:

| `c` | `χ²` exact | bound | TV bound | TV measured | `min(α+β)` measured | claimed floor |
|---|---|---|---|---|---|---|
| 0.5 | 0.0317 | 0.0317 | 0.089 | 0.064 | 0.936 | 0.911 |
| 1 | 0.649 | 0.649 | 0.403 | 0.271 | 0.730 | 0.597 |
| 2 | 2973.6 | 2980.0 | 1 | 0.831 | 0.170 | 0 |

The energy-test power formula matches its exact-variance version to 0.01 (0.0710/0.0715, 0.1742/0.1766, 0.8817/0.8726).

**Problems.**
- `T = ⟨w' − θ, s⟩/(σ√n)` is called "the keyed informed verifier". It uses `θ`, not `w`: it is V-blind (key only). An informed verifier computes `⟨w' − w, s⟩ = εn` with no noise and works at every `ε > 0`. So the lower edge `n^{-1/2} ≪ ε/σ` of the window, and "keyed threshold 0.0042", apply to key-only verification. P2's "a keyed informed verifier decodes 64 bits with zero errors" is true by construction and tests nothing.
- "Undetectable" at the upper edge is generous: at `c = 1` the energy test already has power 0.174 at `α = 0.05`, and the optimal test reaches `α + β = 0.73`. The window between the keyed threshold (`c = 0.45`) and `c = 1` is a factor 2.2 in amplitude for `n = 1.3e8`.
- **21.2a**: "succeeds with error `Q(ε√n/σ_v)`". With both errors equal (midpoint threshold, as in 21.3) it is `Q(ε√n/(2σ_v))`. `Q(d)` is the miss rate at a threshold with false-positive rate ½. The inclusion `P1 ∈ 𝒫0` itself is correct.
- The citation "Ingster & Suslina §3.3" could not be checked. The computation is standard and self-contained in the proof.

## 10. File 25, P4a: the stated cause is not the cause

File 25 attributes the miss to hosts not being uniform inside each cell and proposes reading 23.4 "with the crossing rate as a measured quantity". For a smooth density at `Δ = rms/16` the crossing rate is `ε/Δ` to within 1% (`c5_234.py`: 0.00992 on a float64 Gaussian host). The deviation appears as soon as the host is stored on the BF16 lattice: the mark `ε = Δ/100 = rms/1600` is about 5 times *smaller* than the host's own ulp, so whether a value can cross depends on how the two lattices align.

`c5_234.py`, same Gaussian host rounded to BF16: crossing rate / assumed = 1.116 at `Δ = rms/16`, 0.951 at `rms/17`, 0.877 at `rms/19`, 0.999 at `rms/23`, 0.949 at `rms/32`. That spans file 25's 0.87, 1.10 and 1.23.

So 23.4(b)'s formula is correct under its hypothesis, and the hypothesis fails for any float-stored host when `ε` is below the host's ulp. The missing assumption is "`ε` is large against the host's own grid spacing", not a density correction.

## 11. Proposition 22.6: correct; two overstatements around it

**Statement and proof: correct.** The projection argument is valid for arbitrary `A` independent of `S`; `ΠS` restricted to an `(m−n)`-dimensional subspace of the complement is Gaussian. Davidson-Szarek gives the one-sided tail `e^{-t²/2}`; the stated `2e^{-t²/2}` is conservative.

**Sign marks.** I tried to break the "sub-Gaussian universality" remark with hosts whose column space makes `ΠS` degenerate (pair-sum subspace, sign-matrix host, rank-deficient host). It held: sign and Gaussian marks agree to 3% in every case, and the smallest `s_min`/bound seen was 1.02 (`c3_226.py`). The reason is that `ΠS` has independent isotropic columns with concentrating quadratic forms. Confirmed numerically, not proved.

**Overstatements.**
- "It is tight when the matrix has a near-null direction." The best case is `A = 0`, where `s_min ≈ ε(√m − √n)`. The bound is `ε(√(m−n) − √n)`, so it is never tighter than the ratio of the two: 2.56 at `m = 2.5n`, 1.76 at `m = 3n`, 1.02 at `m = 30n` (measured). With one null column the ratio is 3.6 and 2.5. Tight for embedding-shaped matrices only.
- Summary row "dense i.i.d. additive, amplitude above `s_min/(√(m−n) − √n)` | none needed | 22.6" lists this under "a mark is identifiable when". 22.6 never identifies a mark: it says a mark of that family *above* the ceiling cannot be present. It is an exclusion, and belongs in a different table.

## 12. Propositions 22.2 and 22.4: right idea, wrong constants

**22.2.** "The optimal test has errors decaying as `e^{-nd}`", `d = D(q ‖ uniform)`. Chernoff-Stein gives the exponent of one error with the other held fixed: the miss exponent at fixed size is `D(uniform ‖ q)`, and `D(q ‖ uniform)` is the false-alarm exponent at fixed power. Both errors together decay at the Chernoff information. For `q = 0.6` (`c6_misc.py`): 0.02014, 0.02041, and 0.00508, a factor 4 smaller. Also, the listed instances (parity structure, a repeated identifier) are not i.i.d. bits, and the bit-bias statistic has no power against a balanced one: a balanced 64-bit word repeated gives bias `z = 0.00` and lag-64 `z = 1024 = √n`. The lag-`p` formula is confirmed for a contiguous payload; for a payload scattered at random positions it becomes `√n·f²`. `channels.py` computes lag 1 only.

**22.4.** The update formula `h'_{2j} = h_{2j} − (ρ/2)(h_{2j} − h_{2j+1})` is correct. The Westfeld-Pfitzmann statistic sums `(h_{2j} − mean)²/mean` over one bin per pair, which is `(a−b)²/(2(a+b))`: for (700, 300), 80 against the stated 160. The stated value is right only if both bins of each pair are summed. Both citations exist and say what is claimed. "Matching is not [visible]" is an appeal to 21.2 (no reference for the clean histogram's shape), not a property of the statistic.

## 13. File 20: the symmetry table is incomplete; `P0` invariance has an unstated condition

Checked on a float64 Llama-style block (`c7_sym.py`). **Confirmed** to `1e-12`: SwiGLU scaling with `c` of both signs; arbitrary invertible `B` on v/o; q/k change of basis only for per-frequency-pair scaled rotations (an arbitrary `A` and a rotation on the wrong index pairing both fail, so "pair" must mean the implementation's pairing, `(i, i + d_head/2)` in the Llama layout); residual signed permutation; residual rotation is not a symmetry with unequal gains.

**Missing from a table introduced as "the exact symmetries expressible in the unchanged file format":**
- *Norm gain against reader columns.* `g → g ⊙ c`, column `i` of every matrix reading that norm's output divided by `c_i` (q, k, v after the attention norm; gate, up after the MLP norm). Exact, any `c_i ≠ 0`, `d` reals per norm, `2L` norms. Error `6e-13`. This is a continuous gauge of the same standing as the SwiGLU one; 22.7 and 23.1(b) do not account for it.
- *Global positive scale of the residual stream* (embedding and every writer scaled by `c > 0`): exact up to the RMSNorm epsilon when input and output embeddings are untied. Error `1e-12`.

**`P0` invariance under permutations** is asserted "whenever initialization and the optimizer treat units identically". `P0` is defined to include post-processing, and block-wise quantization (per-block scales over consecutive weights) is not permutation-equivariant. For such formats the premise of 21.4 and 22.5 fails. The cited sources exist (Hecht-Nielsen 1990; Neyshabur et al. 2015; Yan et al. 2023; Elhage et al. 2023). Du, Hu & Lee prove that `‖in‖² − ‖out‖²` is conserved under gradient flow; that is balance of a *difference of squares* from a small initialisation, not concentration of the log-ratio `b_j` used in 22.7, and it does not cover Adam or weight decay. "Established for the cited settings" is accurate; its use for 22.7 is empirical (P7).

## 14. Proposition 23.1: correct with missing assumptions

- (a) is correct (triangle inequality). The condition must be stated in the space where matching is done: after scale normalisation the perturbation is up to `2‖δ_i + z_i‖/‖r_i‖`, and for SwiGLU the sign of `c` must be normalised too, separately for the up and down parts.
- For heads, "concatenated parameters" are not comparable across a change of basis `B`. Matching needs basis-invariant features (for example the product `o_h v_h`). The proposition gives none.
- (b) "relative error `O(‖δ+z‖/‖w‖)`" hides the condition number of the regression (of `v_h` for a head basis).
- (c) is correct as stated, including "`Z'` the pulled-back noise". Note that `Z'` is not isotropic after a scaling, so 23.2's isotropic analysis does not apply to "scale, then add noise"; section 4 covers shaped noise.

## 15. Proposition 22.7: the variance formula is right, the conclusion is too strong

`Var(b') = τ² + 4τ'²` is correct for independent factors, and P7's "at least doubles" follows (it is in fact ≥ 5× for `τ < 0.5`). But "a remover that uses continuous symmetries marks the checkpoint as processed" assumes a large `τ'`. A rescaling with `τ' = 0.005` changes every weight by 0.5%, five times a `1e-3` rms mark, and is enough to break a verifier that does not align. Against file 25's measured `τ = 0.046` it raises the variance by a factor 1.047, against a sampling sd of 0.036 for `d_ff = 1536` (`c7_sym.py`), and `τ` is itself only known "from comparable layers". Permutations are exactly silent. The omitted gain/column gauge of section 13 has no measured natural spread at all.

## 16. Corollary 21.2b: correct, with a definitional mismatch

(1)-(3) are correct for the law of a *single* checkpoint; the PRF reduction is standard and needs `Train` to be efficiently computable. Points to state:
- `Embed(·, k, m) = Train(PRF_k(m))` ignores its argument. File 20's fidelity condition `L(w') − L(w) ≤ D_w` is then a statement about two independent training runs, and holds in distribution, not per instance. "Zero capability cost" means "same law of capability".
- In (2), "differ in at least `b` near-uniform stored bits" presupposes distinctness; the birthday bound is `N²/2 · 2^{-b}`, so the stated bound is valid and loose by 2.
- The scheme is record-keeping (the distributor recognises what it shipped), which is why 23.7 is nearly tautological for it.
- Goldwasser et al. 2022 and Christ, Gunn & Zamir 2024 exist and are correctly described.

## 17. Confirmed, and exactly what was checked

| Statement | Checked | How |
|---|---|---|
| 21.1 | statement true, also for a composite null | by hand. Citation: the result is in Lehmann & Romano; my recollection is that it is Theorem 13.1.1 in the 3rd edition and 15.1.1 in the 4th, so the number may belong to the other edition. **Not verified against the book.** |
| 21.2 | statement and proof | by hand; one line |
| 21.2c | `P1 = P0` under the hypothesis; `2^{b−p}` with `p` = stored mantissa bits | by hand. Hypothesis tested for the ideal pipeline: float32 → BF16 cast of Gaussian, Laplace and t₃ samples, 1e8 values each, LSB fraction 0.49993, 0.50000, 0.50001 |
| 21.3 bound | every constant | section 9 |
| 21.4 | statement and proof | by hand. Averaging over a finite group needs no Hunt-Stein; the citation is harmless. Needs a V-aligning verifier and the invariance caveat of section 13 |
| 21.5 | threshold, limit, numbers | section 5 |
| 22.3 | mean and z-score; closure when `q` unknown | by hand |
| 22.5 (a)-(c) | each is true | by hand; (a) by simulation (size 0.0503 at 0.05) |
| 22.6 | statement, proof, sign marks | section 11 |
| 23.2 converse | inequality chain, Fano, numbers | section 6 |
| 23.3 minimax | the identity | by hand, section 4 |
| 23.4 (b), (c) | under their hypotheses | section 7, 10 |
| 23.5 inequality | rearrangement and threshold | section 3 |
| 23.6 inequality | chain rule step and Fano | section 2 |
| 23.7 first sentence | identical laws | by hand |
| Cohen & Lapidoth 2002; Moulin & O'Sullivan 2003; Ker et al. 2008; Cachin 1998; Martin & Mahoney 2021; Benaych-Georges & Nadakuditi 2012; Davidson & Szarek 2001 | exist, and the attributed result is theirs | from memory only |

**A side observation on P1 (not a proof issue; hypothesis only).** File 25 leaves Qwen's LSB fraction of 0.43 unexplained. A cast from wider floats cannot produce it (above). Additions performed *in BF16 itself* do, through ties-to-even: 20 additions of terms 0.1× the weight scale give 0.4195, 0.03× gives 0.4627, 0.001× gives 0.4963 (`c6_misc.py`). A bias of 0.43 would need terms a few percent to 10% of the weight scale added in the 16-bit format (a merge or a delta applied in BF16, for instance). I did not test this on the real checkpoint.

---

# Appendix: scripts and verbatim output

Run with the repository's interpreter: `.venv/bin/python <script>`. No repository code is imported except by copy (the BF16 rounding expression is the one in `checks.py`).

## `c1_213.py` — Theorem 21.3, Corollary 21.2a

```python
# Thm 21.3: exact chi2, TV bound, Monte-Carlo of the optimal (likelihood-ratio) test and the energy test.
import numpy as np, math
rng = np.random.default_rng(0)
n, trials = 10_000, 20_000
Phi = lambda x: 0.5*math.erfc(-x/math.sqrt(2))
for c in (0.5, 1.0, 2.0):
    r = c*n**-0.25
    chi2 = math.expm1(n*math.log(math.cosh(r*r))); bound = math.expm1(c**4/2)
    tvb = 0.5*math.sqrt(bound)
    # log LR = sum log cosh(r x_i) - n r^2/2  (sigma=1, theta=0)
    def loglr(x): return np.sum(np.logaddexp(r*x, -r*x) - math.log(2), axis=1) - n*r*r/2
    l0 = np.concatenate([loglr(rng.standard_normal((2000, n))) for _ in range(trials//2000)])
    l1 = np.concatenate([loglr(rng.standard_normal((2000, n)) + r*rng.choice([-1., 1.], (2000, n))) for _ in range(trials//2000)])
    # TV = P1[L>1]-P0[L>1]; min(alpha+beta) = 1-TV
    tv = np.mean(l1 > 0) - np.mean(l0 > 0)
    print(f"c={c}: chi2 exact={chi2:.4f} <= bound {bound:.4f}; TV bound={min(tvb,1):.4f}; MC TV={tv:.4f} (se~{1/math.sqrt(trials):.3f}); "
          f"1-TV={1-tv:.4f} vs claimed floor {max(0,1-tvb):.4f}; energy power pred={Phi(math.sqrt(n/2)*r*r-1.6449):.4f}, "
          f"exact-variance pred={Phi((n*r*r-1.6449*math.sqrt(2*n))/math.sqrt(n*(2+4*r*r))):.4f}")
N=1.3e8
print("keyed thr z=6,k=64:", 6*math.sqrt(64/N), " n^-1/4:", N**-0.25, " c at keyed thr:", 6*math.sqrt(64/N)/N**-0.25)
print("21.2a/21.3 verifier: midpoint error Q(d/2) vs Q(d), d=4:", 1-Phi(2), 1-Phi(4))
```

Output:

```
c=0.5: chi2 exact=0.0317 <= bound 0.0317; TV bound=0.0891; MC TV=0.0645 (se~0.007); 1-TV=0.9355 vs claimed floor 0.9109; energy power pred=0.0710, exact-variance pred=0.0715
c=1.0: chi2 exact=0.6487 <= bound 0.6487; TV bound=0.4027; MC TV=0.2705 (se~0.007); 1-TV=0.7295 vs claimed floor 0.5973; energy power pred=0.1742, exact-variance pred=0.1766
c=2.0: chi2 exact=2973.6081 <= bound 2979.9580; TV bound=1.0000; MC TV=0.8305 (se~0.007); 1-TV=0.1695 vs claimed floor 0.0000; energy power pred=0.8817, exact-variance pred=0.8726
keyed thr z=6,k=64: 0.004209878492673741  n^-1/4: 0.009365137582048804  c at keyed thr: 0.44952660393834265
21.2a/21.3 verifier: midpoint error Q(d/2) vs Q(d), d=4: 0.02275013194817921 3.167124183311998e-05
```

## `c2_225.py` — Proposition 22.5

```python
# Prop 22.5: a distribution-free exchangeability test is powerless against a mark whose location is keyed.
import numpy as np
rng = np.random.default_rng(0)
L, trials, alpha, shift = 100, 200_000, 0.05, 50.0   # a 50-sigma outlier
T0 = rng.standard_normal((trials, L))
T1 = rng.standard_normal((trials, L)); J = rng.integers(0, L, trials); T1[np.arange(trials), J] += shift
def rank_p(T, j): return np.mean(T >= T[:, [j]], axis=1)       # 22.5(a), unit j fixed in advance
for name, T in (("clean", T0), ("marked, location uniform", T1)):
    print(f"{name:26s} P[p_0 <= {alpha}] = {np.mean(rank_p(T, 0) <= alpha):.4f}")
# i.i.d. null does not rescue it: null F = (1-1/L) N(0,1) + (1/L) delta_shift
Tc = rng.standard_normal((trials, L)); mask = rng.random((trials, L)) < 1/L; Tc[mask] = shift
print("P_clean-iid-contaminated[exactly one unit at +50] =", np.mean(mask.sum(1) == 1), " (1-1/L)^(L-1) =", (1-1/L)**(L-1))
print("=> any test of size alpha over all i.i.d. nulls has power <= alpha/%.3f = %.3f alpha" % ((1-1/L)**(L-1), 1/(1-1/L)**(L-1)))
```

Output:

```
clean                      P[p_0 <= 0.05] = 0.0503
marked, location uniform   P[p_0 <= 0.05] = 0.0497
P_clean-iid-contaminated[exactly one unit at +50] = 0.368905  (1-1/L)^(L-1) = 0.36972963764972644
=> any test of size alpha over all i.i.d. nulls has power <= alpha/0.370 = 2.705 alpha
```

## `c3_226.py` — Proposition 22.6

```python
# Prop 22.6: s_min(A + eps S) >= eps (sqrt(m-n) - sqrt(n) - t). Gaussian and sign marks, benign and adversarial hosts; tightness.
import numpy as np, math
rng = np.random.default_rng(0)
def smin(X): return np.linalg.svd(X, compute_uv=False)[-1]
def hosts(m, n):
    yield "A=0", np.zeros((m, n))
    yield "A gaussian x100", 100*rng.standard_normal((m, n))
    A = rng.standard_normal((m, n)); A[:, -1] = 0
    yield "A with a null column", A
    yield "A rank n/2", rng.standard_normal((m, n//2)) @ rng.standard_normal((n//2, n))
    # adversarial for sign marks: col(A) = all vectors constant on pairs of rows -> Pi S has entries (s-s')/sqrt2 in {0,+-sqrt2}
    P = np.zeros((m, n)); 
    for j in range(n): P[2*j, j] = P[2*j+1, j] = 1
    yield "A = pair-sum space", 100*P @ rng.standard_normal((n, n))
    H = np.sign(rng.standard_normal((m, n))); yield "A = sign matrix x100", 100*H
for m, n in ((500, 200), (1200, 400), (3000, 100)):
    w = math.sqrt(m-n) - math.sqrt(n)
    print(f"m={m} n={n}: bound/eps (t=0) = {w:.3f}; sqrt(m)-sqrt(n) = {math.sqrt(m)-math.sqrt(n):.3f}; sqrt(m) = {math.sqrt(m):.3f}")
    for name, A in hosts(m, n):
        g = min(smin(A + rng.standard_normal((m, n))) for _ in range(5)) / w
        s = min(smin(A + rng.choice([-1., 1.], (m, n))) for _ in range(5)) / w
        print(f"   {name:22s} min s_min/bound over 5 draws: gaussian {g:.3f}  sign {s:.3f}")
```

Output:

```
m=500 n=200: bound/eps (t=0) = 3.178; sqrt(m)-sqrt(n) = 8.219; sqrt(m) = 22.361
   A=0                    min s_min/bound over 5 draws: gaussian 2.559  sign 2.567
   A gaussian x100        min s_min/bound over 5 draws: gaussian 268.385  sign 268.537
   A with a null column   min s_min/bound over 5 draws: gaussian 3.578  sign 3.570
   A rank n/2             min s_min/bound over 5 draws: gaussian 3.093  sign 3.174
   A = pair-sum space     min s_min/bound over 5 draws: gaussian 5.065  sign 5.395
   A = sign matrix x100   min s_min/bound over 5 draws: gaussian 260.802  sign 261.000
m=1200 n=400: bound/eps (t=0) = 8.284; sqrt(m)-sqrt(n) = 14.641; sqrt(m) = 34.641
   A=0                    min s_min/bound over 5 draws: gaussian 1.758  sign 1.795
   A gaussian x100        min s_min/bound over 5 draws: gaussian 179.670  sign 179.715
   A with a null column   min s_min/bound over 5 draws: gaussian 2.496  sign 2.474
   A rank n/2             min s_min/bound over 5 draws: gaussian 2.113  sign 2.114
   A = pair-sum space     min s_min/bound over 5 draws: gaussian 3.578  sign 3.618
   A = sign matrix x100   min s_min/bound over 5 draws: gaussian 178.590  sign 178.585
m=3000 n=100: bound/eps (t=0) = 43.852; sqrt(m)-sqrt(n) = 44.772; sqrt(m) = 54.772
   A=0                    min s_min/bound over 5 draws: gaussian 1.026  sign 1.020
   A gaussian x100        min s_min/bound over 5 draws: gaussian 102.125  sign 102.123
   A with a null column   min s_min/bound over 5 draws: gaussian 1.193  sign 1.206
   A rank n/2             min s_min/bound over 5 draws: gaussian 1.078  sign 1.074
   A = pair-sum space     min s_min/bound over 5 draws: gaussian 1.207  sign 1.220
   A = sign matrix x100   min s_min/bound over 5 draws: gaussian 104.370  sign 104.358
```

## `c4_232.py` — Theorem 23.2

```python
# Thm 23.2: (i) literal counterexample to the achievability inequality; (ii) where identification really breaks.
import numpy as np, math
rng = np.random.default_rng(0)
# (i) random +-eps codebook, sigma_a -> 0: identical codewords are confused, the stated bound goes to 0.
n, N, trials = 8, 16, 20000
err = 0
for _ in range(trials):
    C = rng.choice([-1., 1.], (N, n)); y = C[0] + 1e-3*rng.standard_normal(n)
    d = ((C - y)**2).sum(1); best = np.flatnonzero(d <= d.min() + 1e-12*0 )
    cand = np.flatnonzero(np.isclose(d, d.min(), atol=1e-2))   # ties between identical codewords
    err += rng.choice(cand) != 0
print(f"(i) n={n} N={N} sigma_a=1e-3 eps: observed error {err/trials:.4f}; stated bound N exp(-n eps^2/4 sigma^2) = {N*math.exp(-n/(4e-6)):.1e}")
x = lambda s: 1/(2*s*s)
for s in (0.5, 1.0):
    print(f"    exact average pairwise Chernoff factor per coord ((1+e^-x)/2) = {(1+math.exp(-x(s)))/2:.5f} > claimed e^(-x/2) = {math.exp(-x(s)/2):.5f} at sigma_a/eps={s}")
# (ii) threshold: N=2^16 users, n coords, ML (nearest codeword) decoding
N, n, trials = 2**16, 3000, 300
lnN = math.log(N)
levels = {"survive bound  n/(4 ln N) [P3 'erasing' level]": n/(4*lnN), "capacity       n/(2 ln N)": n/(2*lnN),
          "Fano 1/2       n/(ln N - 2 ln 2)": n/(lnN-2*math.log(2)), "2x Fano": 2*n/(lnN-2*math.log(2))}
C = rng.choice(np.array([-1, 1], np.int8), (N, n)).astype(np.float32)
for name, v in levels.items():
    s = math.sqrt(v); e = 0
    for _ in range(trials):
        m = rng.integers(N); y = C[m] + s*rng.standard_normal(n).astype(np.float32)
        e += int(np.argmax(C @ y)) != m
    I = n/(2*v)
    print(f"(ii) {name:48s} sigma_a/eps={s:7.2f}: error {e/trials:.3f}; Fano floor {max(0,1-(I+math.log(2))/lnN):.3f}; union bound {min(1,N*math.exp(-n/(4*v))):.3f}")
n, N = 1.3e8, 2.0**64
print("n=1.3e8, N=2^64, eps=1e-3 rms: sigma at 4lnN, 2lnN, lnN-2ln2 (in rms):", *[round(1e-3*math.sqrt(n/d), 3) for d in (4*math.log(N), 2*math.log(N), math.log(N)-2*math.log(2))])
print("random-coding exponent at the P3 level (R=C/2): error ~ N^-(sqrt2-1)^2 =", N**-((math.sqrt(2)-1)**2))
```

Output:

```
(i) n=8 N=16 sigma_a=1e-3 eps: observed error 0.0286; stated bound N exp(-n eps^2/4 sigma^2) = 0.0e+00
    exact average pairwise Chernoff factor per coord ((1+e^-x)/2) = 0.56767 > claimed e^(-x/2) = 0.36788 at sigma_a/eps=0.5
    exact average pairwise Chernoff factor per coord ((1+e^-x)/2) = 0.80327 > claimed e^(-x/2) = 0.77880 at sigma_a/eps=1.0
(ii) survive bound  n/(4 ln N) [P3 'erasing' level]   sigma_a/eps=   8.22: error 0.013; Fano floor 0.000; union bound 1.000
(ii) capacity       n/(2 ln N)                        sigma_a/eps=  11.63: error 0.373; Fano floor 0.000; union bound 1.000
(ii) Fano 1/2       n/(ln N - 2 ln 2)                 sigma_a/eps=  17.58: error 0.890; Fano floor 0.500; union bound 1.000
(ii) 2x Fano                                          sigma_a/eps=  24.87: error 0.990; Fano floor 0.719; union bound 1.000
n=1.3e8, N=2^64, eps=1e-3 rms: sigma at 4lnN, 2lnN, lnN-2ln2 (in rms): 0.856 1.21 1.739
random-coding exponent at the P3 level (R=C/2): error ~ N^-(sqrt2-1)^2 = 0.0004948695806547942
```

## `c5_234.py` — Proposition 23.4, file 25 P4a/P4c

```python
# Prop 23.4 (a) float binade edge, (b) crossing rate vs host lattice, (c) dithered rounding.
import numpy as np, math
rng = np.random.default_rng(0)
def to_bf16(x32):                      # round-to-nearest-even float32 -> bfloat16 bits (same code as checks.py)
    u = x32.view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
def from_bf16(b): return (b.astype(np.uint32) << 16).view(np.float32)
# (a) clean BF16 host, mark of a fixed fraction of the local BF16 ulp, cast back
w = from_bf16(to_bf16((0.02*rng.standard_normal(4_000_000)).astype(np.float32)))
ulp = np.spacing(np.abs(w)) * np.float32(65536.0)
pow2 = (w.view(np.uint32) & 0x007F0000) == 0
print(f"(a) fraction of BF16 values with zero mantissa (a power of two): {pow2.mean():.5f} (1/128 = {1/128:.5f})")
for frac in (0.10, 0.25, 0.30, 0.40, 0.49):
    s = rng.choice(np.array([-1, 1], np.float32), w.size)
    marked = (w.astype(np.float64) + s*frac*ulp.astype(np.float64)).astype(np.float32)
    diff = to_bf16(marked) != to_bf16(w)
    print(f"    eps = {frac:.2f} ulp: {diff.sum()} of {w.size} elements not restored ({diff.mean():.5f}); of these on powers of two: {(diff & pow2).sum()}; "
          f"mark sign recovered from surviving elements: {np.mean(np.sign(from_bf16(to_bf16(marked))[diff].astype(np.float64)-w[diff]) == s[diff]) if diff.any() else float('nan'):.3f}")
# (b) crossing rate eps/Delta: continuous host vs host stored on the BF16 lattice (eps below the host's own ulp)
def cross(x, step, eps):
    s = rng.choice([-1., 1.], x.size)
    return np.mean(np.round((x + eps*s)/step) != np.round(x/step))
for label, scale in (("gaussian", 1.0),):
    x64 = 0.02*rng.standard_normal(4_000_000); x16 = from_bf16(to_bf16(x64.astype(np.float32))).astype(np.float64)
    for host, x in (("float64 host", x64), ("BF16-lattice host", x16)):
        rms = math.sqrt(np.mean(x*x)); step = rms/16; eps = 0.01*step
        c = cross(x, step, eps)
        print(f"(b) {host:18s} step=rms/16 eps=step/100: crossing rate {c:.5f} (assumed {eps/step:.5f}); "
              f"bit error n_b=100: formula {0.5*(1-eps/step)**100:.4f}, with measured rate {0.5*(1-c)**100:.4f}; median host ulp/eps = {np.median(np.spacing(np.abs(x16).astype(np.float32))*65536)/eps:.1f}")
    for k in (16, 17, 19, 23, 32):
        step = math.sqrt(np.mean(x16*x16))/k; print(f"    BF16 host, step=rms/{k}: crossing rate/assumed = {cross(x16, step, 0.01*step)/0.01:.3f}")
# (c) dithered rounding against the informed linear verifier and against the exact likelihood-ratio verifier
Q = lambda z: 0.5*math.erfc(z/math.sqrt(2))
x = 0.02*rng.standard_normal(6_000_000); step = math.sqrt(np.mean(x*x))/16
for nb, r in ((100, 0.01), (100, 0.1), (400, 0.05), (100, 0.3)):
    eps = r*step; nbits = x.size//nb; xx = x[:nbits*nb]
    bits = rng.choice([-1., 1.], nbits); s = rng.choice([-1., 1.], xx.size)
    out = np.round((xx + eps*np.repeat(bits, nb)*s + rng.uniform(-.5, .5, xx.size)*step)/step)*step
    lin = np.sign(((out - xx)*s).reshape(nbits, nb).sum(1))
    # exact LR: P(out | w, b): out = floor or ceil of (w + b eps s) with stochastic-rounding probabilities
    def ll(b):
        v = (xx + eps*b*s)/step; lo = np.floor(v); p_up = v - lo; k = np.round(out/step)
        p = np.where(k == lo + 1, p_up, np.where(k == lo, 1 - p_up, 0.0))
        return np.log(np.maximum(p, 1e-300)).reshape(nbits, nb).sum(1)
    lr = np.sign(ll(1.0) - ll(-1.0))
    print(f"(c) n_b={nb} eps/step={r}: linear verifier error {np.mean(lin != bits):.4f}, LR verifier error {np.mean(lr != bits):.4f}; "
          f"Q(eps sqrt(6 n_b)/step) = {Q(r*math.sqrt(6*nb)):.4f}; deterministic formula {0.5*(1-r)**nb:.2e}; 0.5(1-(eps/step)^2)^n_b = {0.5*(1-r*r)**nb:.4f}")
```

Output:

```
(a) fraction of BF16 values with zero mantissa (a power of two): 0.00848 (1/128 = 0.00781)
    eps = 0.10 ulp: 0 of 4000000 elements not restored (0.00000); of these on powers of two: 0; mark sign recovered from surviving elements: nan
    eps = 0.25 ulp: 0 of 4000000 elements not restored (0.00000); of these on powers of two: 0; mark sign recovered from surviving elements: nan
    eps = 0.30 ulp: 16855 of 4000000 elements not restored (0.00421); of these on powers of two: 16855; mark sign recovered from surviving elements: 1.000
    eps = 0.40 ulp: 16951 of 4000000 elements not restored (0.00424); of these on powers of two: 16951; mark sign recovered from surviving elements: 1.000
    eps = 0.49 ulp: 16766 of 4000000 elements not restored (0.00419); of these on powers of two: 16766; mark sign recovered from surviving elements: 1.000
(b) float64 host       step=rms/16 eps=step/100: crossing rate 0.00992 (assumed 0.01000); bit error n_b=100: formula 0.1830, with measured rate 0.1844; median host ulp/eps = 4.9
(b) BF16-lattice host  step=rms/16 eps=step/100: crossing rate 0.01121 (assumed 0.01000); bit error n_b=100: formula 0.1830, with measured rate 0.1619; median host ulp/eps = 4.9
    BF16 host, step=rms/16: crossing rate/assumed = 1.116
    BF16 host, step=rms/17: crossing rate/assumed = 0.951
    BF16 host, step=rms/19: crossing rate/assumed = 0.877
    BF16 host, step=rms/23: crossing rate/assumed = 0.999
    BF16 host, step=rms/32: crossing rate/assumed = 0.949
(c) n_b=100 eps/step=0.01: linear verifier error 0.4026, LR verifier error 0.3755; Q(eps sqrt(6 n_b)/step) = 0.4032; deterministic formula 1.83e-01; 0.5(1-(eps/step)^2)^n_b = 0.4950
(c) n_b=100 eps/step=0.1: linear verifier error 0.0073, LR verifier error 0.0017; Q(eps sqrt(6 n_b)/step) = 0.0072; deterministic formula 1.33e-05; 0.5(1-(eps/step)^2)^n_b = 0.1830
(c) n_b=400 eps/step=0.05: linear verifier error 0.0077, LR verifier error 0.0005; Q(eps sqrt(6 n_b)/step) = 0.0072; deterministic formula 6.14e-10; 0.5(1-(eps/step)^2)^n_b = 0.1837
(c) n_b=100 eps/step=0.3: linear verifier error 0.0000, LR verifier error 0.0000; Q(eps sqrt(6 n_b)/step) = 0.0000; deterministic formula 1.62e-16; 0.5(1-(eps/step)^2)^n_b = 0.0000
```

## `c6_misc.py` — 22.1, 21.2c, 22.2, 22.4, 21.5, 23.5, 23.3

```python
import numpy as np, math
rng = np.random.default_rng(0)
# --- Prop 22.1: zero low bits after an upcast to F32
x = rng.standard_normal(1_000_000).astype(np.float32)
f16 = x.astype(np.float16).astype(np.float32).view(np.uint32)
bf = (x.view(np.uint32) >> 16 << 16)
for name, u in (("F16->F32", f16), ("BF16->F32", bf)):
    k = 0
    while k < 32 and not np.any(u & np.uint32(1 << k)): k += 1
    print(f"22.1 {name}: number of always-zero low bits = {k}; fraction with (word & 0xFFFF)==0: {np.mean((u & 0xFFFF) == 0):.4f}")
# --- Cor 21.2c hypothesis: is the BF16 LSB of a value cast from a wider float uniform?
def to_bf16(x32):
    u = x32.view(np.uint32).astype(np.uint64); return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
for name, gen in (("gaussian", lambda n: rng.standard_normal(n)), ("laplace", lambda n: rng.laplace(size=n)), ("student-t3", lambda n: rng.standard_t(3, n))):
    ones = tot = 0
    for _ in range(25):
        b = to_bf16((0.02*gen(4_000_000)).astype(np.float32)); ones += int(np.count_nonzero(b & 1)); tot += b.size
    print(f"21.2c {name:10s} cast float32->BF16, n={tot:.0e}: LSB fraction {ones/tot:.5f}, z = {(2*ones-tot)/math.sqrt(tot):+.1f}; z for a 1e6-element tensor would be {(2*ones/tot-1)*1e3:+.2f}")
# --- one benign mechanism that biases the LSB towards 0: additions carried out in BF16 itself (ties to even).
# BF16 add = exact float32 add of two BF16 values (exponents within 2^16), then round-to-nearest-even to BF16.
def from_bf16(b): return (b.astype(np.uint32) << 16).view(np.float32)
for rel in (1e-3, 1e-2, 3e-2, 1e-1, 3e-1):
    w = from_bf16(to_bf16((0.02*rng.standard_normal(2_000_000)).astype(np.float32)))
    for step in range(20):
        g = from_bf16(to_bf16((rel*0.02*rng.standard_normal(w.size)).astype(np.float32)))
        w = from_bf16(to_bf16(w + g))
    print(f"21.2c BF16-arithmetic, 20 additions of terms {rel:g} x weight scale: LSB fraction {np.mean(to_bf16(w) & 1):.4f}")
# --- Prop 22.2: which divergence is the Stein exponent
q = 0.6
dqu = q*math.log(2*q) + (1-q)*math.log(2*(1-q)); duq = -0.5*math.log(4*q*(1-q))
lam = np.linspace(0, 1, 100001); chern = -np.min(np.log(q**lam*0.5**(1-lam) + (1-q)**lam*0.5**(1-lam)))
print(f"22.2 q=0.6: D(q||u)={dqu:.5f} (false-alarm exponent at fixed power), D(u||q)={duq:.5f} (miss exponent at fixed size), Chernoff (both errors)={chern:.5f}")
# a balanced, non-i.i.d. payload (random balanced 64-bit word repeated): the bit-bias statistic has no power
n = 1 << 20; word = np.array([0, 1]*32); rng.shuffle(word); bits = np.tile(word, n//64); pm = 2.0*bits-1
print(f"22.2 balanced period-64 payload: bias z={(2*bits.sum()-n)/math.sqrt(n):+.2f}; lag-64 autocorrelation z={np.sum(pm[64:]*pm[:-64])/math.sqrt(n-64):.0f} (sqrt n = {math.sqrt(n):.0f})")
# --- Prop 22.4 constant
a, b = 700., 300.
print(f"22.4 pair (700,300): Westfeld-Pfitzmann term (a-mean)^2/mean = {(a-(a+b)/2)**2/((a+b)/2):.1f}; stated (a-b)^2/(a+b) = {(a-b)**2/(a+b):.1f}")
# --- Prop 21.5: formula, the s1/s2 criterion, and a sub-threshold spike that is trivially detectable off the spectrum
m, n = 1500, 600; thr = (m*n)**0.25; edge = math.sqrt(m)+math.sqrt(n)
for t in (0.5, 0.8, 1.0, 1.2, 1.5, 2.0):
    th = t*thr; u = rng.standard_normal(m); u /= np.linalg.norm(u); v = rng.standard_normal(n); v /= np.linalg.norm(v)
    Z = rng.standard_normal((m, n)); U, s, Vt = np.linalg.svd(th*np.outer(u, v) + Z, full_matrices=False)
    pred = math.sqrt((th*th+m)*(th*th+n))/th if t > 1 else edge
    E = np.zeros((m, n)); E[3, 7] = th; X = E + Z; s_loc = np.linalg.svd(X, compute_uv=False)
    zmax = np.abs(X).max()
    print(f"21.5 theta={t:.1f}x thr: s1={s[0]:.2f} pred={pred:.2f} edge={edge:.2f} s1/s2={s[0]/s[1]:.3f} |<u,u1>|={abs(U[:,0]@u):.2f} || localized spike e3 e7^T: s1/s2={s_loc[0]/s_loc[1]:.3f}, max|entry|={zmax:.1f} sigma (null max ~ {math.sqrt(2*math.log(m*n)):.1f})")
# --- Prop 23.5
n, N, D, trials = 2000, 5000, 1.0, 400
pred = D*math.sqrt(n)/(2*math.sqrt(2*math.log(N)))
for f in (0.5, 0.8, 1.0, 1.3, 2.0):
    e = 0
    for _ in range(trials):
        U = rng.standard_normal((N, n)).astype(np.float32); U /= np.linalg.norm(U, axis=1, keepdims=True)
        x = np.zeros(n, np.float32); x[0] = f*pred
        e += bool(np.any(U @ x > D/2))
        if _ == 39: break
    print(f"23.5 n={n} N={N}: |x| = {f:.1f} x predicted {pred:.2f} Delta -> misidentified in {e}/40")
# --- Cor 23.3: curvature-shaped noise against a random-sign (unshaped) mark, quadratic model
for name, h in (("flat", np.ones(100000)), ("lognormal s=2", rng.lognormal(0, 2, 100000)), ("lognormal s=4", rng.lognormal(0, 4, 100000)), ("power law h_i=i^-1.5", np.arange(1, 100001.)**-1.5)):
    print(f"23.3 Hessian spectrum {name:22s}: cost(shaped noise, same information bound)/cost(isotropic) = (sum sqrt h)^2/(n sum h) = {np.sqrt(h).sum()**2/(h.size*h.sum()):.2e}")
```

Output:

```
22.1 F16->F32: number of always-zero low bits = 13; fraction with (word & 0xFFFF)==0: 0.1249
22.1 BF16->F32: number of always-zero low bits = 16; fraction with (word & 0xFFFF)==0: 1.0000
21.2c gaussian   cast float32->BF16, n=1e+08: LSB fraction 0.49993, z = -1.3; z for a 1e6-element tensor would be -0.13
21.2c laplace    cast float32->BF16, n=1e+08: LSB fraction 0.50000, z = +0.1; z for a 1e6-element tensor would be +0.01
21.2c student-t3 cast float32->BF16, n=1e+08: LSB fraction 0.50001, z = +0.1; z for a 1e6-element tensor would be +0.01
21.2c BF16-arithmetic, 20 additions of terms 0.001 x weight scale: LSB fraction 0.4963
21.2c BF16-arithmetic, 20 additions of terms 0.01 x weight scale: LSB fraction 0.4840
21.2c BF16-arithmetic, 20 additions of terms 0.03 x weight scale: LSB fraction 0.4627
21.2c BF16-arithmetic, 20 additions of terms 0.1 x weight scale: LSB fraction 0.4195
21.2c BF16-arithmetic, 20 additions of terms 0.3 x weight scale: LSB fraction 0.3817
22.2 q=0.6: D(q||u)=0.02014 (false-alarm exponent at fixed power), D(u||q)=0.02041 (miss exponent at fixed size), Chernoff (both errors)=0.00508
22.2 balanced period-64 payload: bias z=+0.00; lag-64 autocorrelation z=1024 (sqrt n = 1024)
22.4 pair (700,300): Westfeld-Pfitzmann term (a-mean)^2/mean = 80.0; stated (a-b)^2/(a+b) = 160.0
21.5 theta=0.5x thr: s1=63.11 pred=63.22 edge=63.22 s1/s2=1.007 |<u,u1>|=0.04 || localized spike e3 e7^T: s1/s2=1.007, max|entry|=15.6 sigma (null max ~ 5.2)
21.5 theta=0.8x thr: s1=63.25 pred=63.22 edge=63.22 s1/s2=1.009 |<u,u1>|=0.04 || localized spike e3 e7^T: s1/s2=1.008, max|entry|=24.3 sigma (null max ~ 5.2)
21.5 theta=1.0x thr: s1=63.26 pred=63.22 edge=63.22 s1/s2=1.011 |<u,u1>|=0.20 || localized spike e3 e7^T: s1/s2=1.024, max|entry|=32.0 sigma (null max ~ 5.2)
21.5 theta=1.2x thr: s1=64.61 pred=64.23 edge=63.22 s1/s2=1.026 |<u,u1>|=0.53 || localized spike e3 e7^T: s1/s2=1.032, max|entry|=38.8 sigma (null max ~ 5.2)
21.5 theta=1.5x thr: s1=68.54 pred=68.24 edge=63.22 s1/s2=1.091 |<u,u1>|=0.69 || localized spike e3 e7^T: s1/s2=1.082, max|entry|=45.6 sigma (null max ~ 5.2)
21.5 theta=2.0x thr: s1=78.05 pred=78.31 edge=63.22 s1/s2=1.235 |<u,u1>|=0.82 || localized spike e3 e7^T: s1/s2=1.262, max|entry|=63.4 sigma (null max ~ 5.2)
23.5 n=2000 N=5000: |x| = 0.5 x predicted 5.42 Delta -> misidentified in 0/40
23.5 n=2000 N=5000: |x| = 0.8 x predicted 5.42 Delta -> misidentified in 0/40
23.5 n=2000 N=5000: |x| = 1.0 x predicted 5.42 Delta -> misidentified in 2/40
23.5 n=2000 N=5000: |x| = 1.3 x predicted 5.42 Delta -> misidentified in 40/40
23.5 n=2000 N=5000: |x| = 2.0 x predicted 5.42 Delta -> misidentified in 40/40
23.3 Hessian spectrum flat                  : cost(shaped noise, same information bound)/cost(isotropic) = (sum sqrt h)^2/(n sum h) = 1.00e+00
23.3 Hessian spectrum lognormal s=2         : cost(shaped noise, same information bound)/cost(isotropic) = (sum sqrt h)^2/(n sum h) = 3.63e-01
23.3 Hessian spectrum lognormal s=4         : cost(shaped noise, same information bound)/cost(isotropic) = (sum sqrt h)^2/(n sum h) = 3.13e-02
23.3 Hessian spectrum power law h_i=i^-1.5  : cost(shaped noise, same information bound)/cost(isotropic) = (sum sqrt h)^2/(n sum h) = 1.76e-02
```

## `c7_sym.py` — File 20 symmetry table, 22.7

```python
# File 20 symmetry table on a small float64 Llama-style block (RMSNorm gain, RoPE attention, SwiGLU MLP).
import numpy as np
rng = np.random.default_rng(0)
d, H, dh, ff, T = 32, 4, 8, 64, 6
def rms(x, g): return g*x/np.sqrt((x*x).mean(-1, keepdims=True))
def rope(x, pos):                       # x: (T, dh); pairs (i, i+dh/2) as in HF Llama
    half = dh//2; th = pos[:, None]*(10000.0**(-np.arange(half)/half))[None]
    c, s = np.cos(th), np.sin(th); a, b = x[:, :half], x[:, half:]
    return np.concatenate([a*c - b*s, a*s + b*c], 1)
def block(x, P):
    h = rms(x, P["g1"]); out = np.zeros_like(x); pos = np.arange(T, dtype=float)
    for i in range(H):
        sl = slice(i*dh, (i+1)*dh)
        q, k, v = rope(h@P["q"][sl].T, pos), rope(h@P["k"][sl].T, pos), h@P["v"][sl].T
        a = q@k.T/np.sqrt(dh) + np.triu(np.full((T, T), -1e9), 1); a = np.exp(a - a.max(1, keepdims=True)); a /= a.sum(1, keepdims=True)
        out += (a@v)@P["o"][:, sl].T
    x = x + out; h = rms(x, P["g2"]); gate = h@P["gate"].T
    return x + ((gate/(1+np.exp(-gate)))*(h@P["up"].T))@P["down"].T
P = {"g1": rng.uniform(.5, 2, d), "g2": rng.uniform(.5, 2, d), "q": .15*rng.standard_normal((d, d)), "k": .15*rng.standard_normal((d, d)),
     "v": rng.standard_normal((d, d)), "o": rng.standard_normal((d, d)), "gate": rng.standard_normal((ff, d)), "up": rng.standard_normal((ff, d)), "down": rng.standard_normal((d, ff))}
x = rng.standard_normal((T, d)); y = block(x, P)
def show(name, P2, x2=None, back=lambda y: y): print(f"{name:62s} max|dy| = {np.abs(back(block(x if x2 is None else x2, P2)) - y).max():.2e}")
c = rng.standard_normal(ff)*3                                   # includes negative factors
show("SwiGLU scaling up*c, down/c (c of both signs)", {**P, "up": P["up"]*c[:, None], "down": P["down"]/c[None]})
show("SwiGLU scaling gate*c, down/c (not a symmetry)", {**P, "gate": P["gate"]*c[:, None], "down": P["down"]/c[None]})
B = rng.standard_normal((dh, dh)); V, O = P["v"].copy(), P["o"].copy(); V[:dh] = B@V[:dh]; O[:, :dh] = O[:, :dh]@np.linalg.inv(B)
show("v/o change of basis, arbitrary invertible B", {**P, "v": V, "o": O})
def qk(A):
    Q, K = P["q"].copy(), P["k"].copy(); Q[:dh] = A@Q[:dh]; K[:dh] = np.linalg.inv(A).T@K[:dh]; return {**P, "q": Q, "k": K}
show("q/k basis, arbitrary A (RoPE)", qk(rng.standard_normal((dh, dh))))
half = dh//2; a, b = rng.standard_normal(half), rng.standard_normal(half)
A = np.block([[np.diag(a), -np.diag(b)], [np.diag(b), np.diag(a)]])   # scaled rotation in each (i, i+dh/2) plane
show("q/k basis, A = per-frequency-pair scaled rotation (RoPE)", qk(A))
A2 = np.kron(np.eye(half), np.array([[.3, -1.2], [1.2, .3]]))       # scaled rotation on ADJACENT pairs (2i, 2i+1)
show("q/k basis, scaled rotation on adjacent index pairs (RoPE)", qk(A2))
# NOT in the table: norm gain <-> reader columns
s1, s2 = rng.uniform(.2, 5, d)*rng.choice([-1, 1], d), rng.uniform(.2, 5, d)*rng.choice([-1, 1], d)
show("gain g1*s, columns of q,k,v /s; gain g2*s', columns of gate,up /s'", {**P, "g1": P["g1"]*s1, "q": P["q"]/s1, "k": P["k"]/s1, "v": P["v"]/s1, "g2": P["g2"]*s2, "gate": P["gate"]/s2, "up": P["up"]/s2})
# NOT in the table: global positive scale of the residual stream (untied embeddings; exact for RMSNorm eps = 0)
show("residual stream * 7 (embedding and writers o, down scaled)", {**P, "o": P["o"]*7, "down": P["down"]*7}, x*7, lambda y: y/7)
S = rng.choice([-1., 1.], d); perm = rng.permutation(d); M = np.zeros((d, d)); M[np.arange(d), perm] = S     # x -> x M^T
show("residual signed permutation", {**P, "g1": P["g1"][perm], "g2": P["g2"][perm], "q": P["q"]@M.T, "k": P["k"]@M.T, "v": P["v"]@M.T, "gate": P["gate"]@M.T, "up": P["up"]@M.T, "o": M@P["o"], "down": M@P["down"]}, x@M.T, lambda y: y@M)
Rm = np.linalg.qr(rng.standard_normal((d, d)))[0]
show("residual rotation with unequal gains (not a symmetry)", {**P, "q": P["q"]@Rm.T, "k": P["k"]@Rm.T, "v": P["v"]@Rm.T, "gate": P["gate"]@Rm.T, "up": P["up"]@Rm.T, "o": Rm@P["o"], "down": Rm@P["down"]}, x@Rm.T, lambda y: y@Rm)
# 22.7: a scaling that randomizes weights by 0.5% is far below the natural gauge spread 0.046
tau, tp, dff = 0.046, 0.005, 1536
print(f"22.7: variance ratio 1+4tau'^2/tau^2 = {1+4*tp*tp/tau/tau:.4f}; sampling sd of a variance ratio over d_ff={dff}: {np.sqrt(2/dff):.4f}")
```

Output:

```
SwiGLU scaling up*c, down/c (c of both signs)                  max|dy| = 3.41e-13
SwiGLU scaling gate*c, down/c (not a symmetry)                 max|dy| = 6.74e+02
v/o change of basis, arbitrary invertible B                    max|dy| = 2.56e-12
q/k basis, arbitrary A (RoPE)                                  max|dy| = 2.97e+02
q/k basis, A = per-frequency-pair scaled rotation (RoPE)       max|dy| = 3.41e-13
q/k basis, scaled rotation on adjacent index pairs (RoPE)      max|dy| = 8.96e+01
gain g1*s, columns of q,k,v /s; gain g2*s', columns of gate,up /s' max|dy| = 5.97e-13
residual stream * 7 (embedding and writers o, down scaled)     max|dy| = 1.14e-12
residual signed permutation                                    max|dy| = 1.08e-12
residual rotation with unequal gains (not a symmetry)          max|dy| = 1.07e+03
22.7: variance ratio 1+4tau'^2/tau^2 = 1.0473; sampling sd of a variance ratio over d_ff=1536: 0.0361
```
