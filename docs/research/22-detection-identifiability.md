# 22. When blind detection is identifiable

Detection without a reference is possible exactly when the researcher can name a property that
every clean law in `𝒫0` has and the mark breaks. Each result below states that property as an
assumption. When the assumption fails, Theorem 21.2 applies and the answer is
`insufficient-evidence`. A detection in this file never says "watermark"; it says "this
checkpoint is not the output of the assumed pipeline", and the alternatives must be listed.

## Proposition 22.1 (deterministic channels). Preliminary (proof)

Let `c` be a function with `c(w) = 0` almost surely under every `P ∈ 𝒫0`. Then the test
`φ = 1[c(w) ≠ 0]` has size 0 and power `P1[c ≠ 0]`. Instances:

- **Upcast residue.** A tensor stored as F32 whose values are all representable in BF16/F16 has
  16 zero low bits (BF16 origin) or 13 (F16 origin: 10 mantissa bits against 23). Any embedding that touches them is detected, and localized to the element.
- **Quantization grid.** Values dequantized from a `b`-bit codebook take at most `2^b` distinct
  values per block. Any off-grid value is detected.
- **Structural identities.** Tied tensors that must be equal, buffers with closed forms (rotary
  frequencies, causal masks), norm gains exactly 1 after folding.

*Proof.* Immediate. ∎

Converse, also immediate and important for removal: if the mark changes only `c`-visible
residue, projecting back (`w ↦ ` nearest point with `c = 0`) removes it with zero capability
cost and without knowing the scheme (Proposition 23.4).

## Proposition 22.2 (structured payload in a uniform channel). Established

Let the channel be `n` bits that are i.i.d. uniform under `P0` (the hypothesis of 21.2c), and
let the payload bits written into it be i.i.d. from a source with per-bit divergence
`d = D(q ‖ uniform) > 0` (plaintext, error-correcting-code redundancy visible as parity
structure, a repeated identifier). Then, at a fixed power, the optimal test's false-alarm probability decays as `e^{-nd}`
(Chernoff-Stein; the miss exponent at fixed size is `D(uniform ‖ q)`, and both errors together
decay only at the smaller Chernoff exponent: corrected in file 90 §4, after file 26 §12, which had
not been applied), and the byte-histogram or bit-bias statistic achieves this rate up to
constants. A payload repeated with period `p` is detected by the autocorrelation at lag `p`
with z-score `√(n)` · (fraction of channel used).

So a mark in a uniform channel is identifiable iff it is not itself (pseudo)random. A competent
embedder encrypts, which returns the problem to 21.2c.

## Proposition 22.3 (replacement in a biased channel). Preliminary (proof)

If clean low bits are i.i.d. Bernoulli(`q`) with `q ≠ ½` *known*, and a fraction `ρ` are
replaced by uniform bits, the marked bits are Bernoulli(`q + ρ(½ − q)`) and the bias test has
z-score `√n · ρ |q − ½| / √(q(1−q))`. If `q` is not known, the family `{Bernoulli(q)}` is closed
under this change and the power equals the size (21.2).

The practical form uses structure that pins `q` without a reference: for a rounded value the
low bit is uniform, but for a value produced by round-to-nearest-even casting of data on a
coarser grid, or by arithmetic with a fixed scale (dequantization `scale × int`), the low bits
are a deterministic function of the high bits, and 22.1 applies instead.

## Proposition 22.4 (on-grid replacement: pairs of values). Established

For integer codes (quantized formats), LSB replacement at rate `ρ` moves the histogram counts of
each pair `(2j, 2j+1)` toward their mean: `h'_{2j} = h_{2j} − (ρ/2)(h_{2j} − h_{2j+1})`. If the
clean histogram is smooth but not flat, the chi-square statistic over pairs detects full
replacement with noncentrality `Σ_j (h_{2j} − h_{2j+1})² / (h_{2j} + h_{2j+1})`
(Westfeld & Pfitzmann 1999, "Attacks on steganographic systems"). `±1` embedding (LSB matching)
avoids this and is only weakly detectable through histogram smoothing (Ker 2005, "Steganalysis
of LSB matching in grayscale images"). For 4-bit weight codebooks the histogram has 16 bins and
a bell shape, so replacement is strongly visible and matching is not.

## Proposition 22.5 (what exchangeability gives, and what it does not). Preliminary (proof)

Let `T_1, …, T_L` be a statistic computed on `L` units of one kind (neurons of one layer,
heads of one layer, layers of one kind).

(a) If the units are exchangeable under `P0` and the unit `j` is fixed in advance, the rank
p-value `p_j = #{i : T_i ≥ T_j} / L` is valid: `P0[p_j ≤ u] ≤ u`. No knowledge of `P0` is needed.

(b) For a unit chosen after looking (the maximum), exchangeability alone gives nothing: some
unit is always the maximum. A single statistic cannot yield a distribution-free outlier test.

(c) If `K` statistics have, under `P0`, mutually independent uniformly distributed argmax
positions, then `P0[all K maxima fall on the same unit] = L^{1−K}`.

*Proof.* (a) Under exchangeability the rank of `T_j` is uniform on `{1..L}` (ties only make it
conservative). (b) `max` exists surely. (c) Product of `K − 1` independent coincidences. ∎

Status of the assumptions. Neurons and heads *within* a layer are exactly exchangeable under
`P0` (file 20). Layers are not: statistics drift with depth (prediction P11), so cross-layer
tests need a trend model and lose the distribution-free guarantee. The independence in (c) is an
assumption with no general proof: statistics computed from the same unit are usually dependent
(a neuron with a large input norm tends to have an unusual output norm). **Speculation**: using
statistics from disjoint tensors of the same unit under a permutation null calibrated by
shuffling one of them restores validity; untested.

Limits. A mark spread evenly over all units of a kind shifts every `T_i` alike and is invisible
to every exchangeability test. **Negative** (corrected after review, file 26 §1): a mark on one unit chosen by
the key is invisible too. With the unit uniform, the marked law is exchangeable, so by Theorem
21.2 every test of size `α` over exchangeable laws has power ≤ `α` (a 50σ outlier on one of 100
units: size 0.0503, power 0.0497). Over i.i.d. nulls the power is at most `e·α`. Detecting a
localized mark takes an outlier test, which assumes a clean tail shape, or (c), which assumes
independence. Neither is distribution-free.

## Proposition 22.6 (amplitude ceiling for dense host-independent marks). Preliminary (proof sketch)

Let `w' = A + ε S` be an `m × n` matrix, `m > 2n`, where `S` has i.i.d. standard Gaussian
entries independent of `A` (`A` arbitrary). Then with probability at least `1 − 2e^{-t²/2}`

    s_min(w') ≥ ε (√(m − n) − √n − t).

So a single checkpoint certifies, with no reference and no assumption about clean weights,

    ε ≤ s_min(w') / (√(m − n) − √n − t)

for every additive mark of this family in that matrix. The same bound holds approximately for
i.i.d. sign marks (sub-Gaussian universality).

*Proof sketch.* Let `Π` project onto the orthogonal complement of the column space of `A`,
of dimension `≥ m − n`. For a unit `v`, `‖w'v‖ ≥ ‖Π w' v‖ = ε ‖Π S v‖`. `ΠS` is, in an
orthonormal basis of the complement, an `(m−n) × n` Gaussian matrix because `S` is independent
of `A`; its least singular value exceeds `√(m−n) − √n − t` with the stated probability
(Davidson & Szarek 2001, Thm II.13). ∎

What it is worth: it bounds one family (dense, i.i.d., independent of the host), and an embedder
who knows `w` can violate independence by keeping the mark inside the column space. It is still
the only *quantitative* statement about hidden content that a single checkpoint supports
unconditionally. It is an exclusion (a mark of this family above the ceiling cannot be present),
not an identification, and it is within a factor `(√m − √n)/(√(m−n) − √n)` of tight only when
the matrix has a near-null direction and `m ≫ n` (embedding matrices, prediction P6).

## Proposition 22.7 (gauge anomalies). Preliminary

If training leaves a gauge statistic concentrated (the log-ratio `b_j = log‖up_j‖ − log‖down_j‖`
of a SwiGLU scaling pair, with within-layer spread `τ`), then a scaling obfuscation with
log-factors of spread `τ'` raises the within-layer variance to `τ² + 4τ'²` (the factor moves the
two norms in opposite directions), detectable across `d_ff` neurons when
`4τ'²/τ² ≫ √(2/d_ff)`, *given* `τ` from comparable layers. Likewise a residual rotation erases
the privileged basis: per-dimension energies become more equal (measured: the spread of embedding
column norms falls by 1.35 to 1.98 times on seven of eight models, not the registered 2 times;
prediction P8 is Negative, files 25 and 28, so this is a weak test). These detect the *obfuscation* layer
that a scheme or a remover adds, not the payload. A large continuous re-randomization therefore marks the checkpoint as processed. A small one
does not: log-factors of spread 0.005 change every weight by 0.5% and raise the variance by a
factor 1.047 at the measured `τ = 0.046`, below sampling noise. Permutations are exactly silent
(corrected after review, file 26 §15).

## Summary: a mark is identifiable from one checkpoint when

Not confirmed on unseen marks. In sealed blind round 1 ([40-blind-round-1](40-blind-round-1.md)) the detectors built on these rows
found 1 of 18 marked checkpoints and none of the 8 whose design was held out of the development
set, and `watermark.theory_channels`, which implements the uniform-low-bit test of 22.2, raised
2 false alarms on 10 unmarked controls. Whether the missed marks fall inside a row of this table
is sealed, so the table is neither confirmed nor refuted; it stays Preliminary.

| Mark property | Null that exposes it | Result |
|---|---|---|
| touches a deterministic channel (zero low bits, grid, tied values) | pipeline determinism | 22.1, size 0 |
| low-entropy or periodic payload in a uniform channel | uniformity of clean low bits | 22.2 |
| LSB replacement on an integer codebook | histogram smoothness | 22.4 |
| concentrated in few units of an exchangeable kind | exchangeability plus a clean tail shape or independent statistics | 22.5c; not distribution-free |
| dense i.i.d. additive, amplitude above `s_min/(√(m−n) − √n)` | none needed | 22.6: excluded, not identified |
| per-coordinate amplitude above `σ n^{-1/4}` with `σ` pinned independently | known clean scale, to a relative precision of about `n^{-1/2}` in `σ²` (1e-4 at `n = 1e8`); no source of such a value from one checkpoint is known | 21.3 converse |
| leaves a non-training gauge | training gauge concentration | 22.7 |

Nothing else is shown to be identifiable here. This is not a proof that the table is complete
(corrected in file 90 §4: "everything else is not identifiable" was a universal negative with no
proof). Shown not identifiable under their stated nulls (files 21 and 22): encrypted payloads in uniform channels,
LSB-matching on grids, sub-threshold spread-spectrum, marks made by training, and anything a
distributor passes through a final re-training or re-quantization step of its own.
