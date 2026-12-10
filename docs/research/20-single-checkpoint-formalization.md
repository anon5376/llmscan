# 20. Blind single-checkpoint watermark analysis as a hypothesis test

Files 20-25 are one argument: 20 sets up the problem, 21 proves when detection is impossible,
22 when it is identifiable, 23 bounds removal, 24 lists falsifiable predictions (written and
committed before the experiments), 25 reports the numerical checks. Code: `llmscan.watermark.theory`.

Labels follow `README.md`. A statement proved in these files is tagged **Preliminary (proof)**:
the proof is given in full or as a marked sketch, and it has not yet been checked by a session
other than its author, so it is not yet **Original**. Results quoted from the literature are
**Established** and carry a citation. Nothing here renames a known technique; where a result is a
direct application of a known tool the tool is named.

## Question

A researcher holds one checkpoint `w` and nothing else: no clean original, no sibling copy, no
algorithm, no key, no verifier, no location hint, no prior on whether a mark exists. What can be
decided about (a) whether `w` carries embedded identifying information, (b) where, and (c)
whether that information can be destroyed with bounded capability loss?

## Objects

- **Checkpoint.** `w ∈ 𝔽^n`, `𝔽` a finite float grid (BF16, F16, F32, or a quantizer codebook).
  `n` is 1e8-1e11. `f_w` is the function the model computes.
- **Clean law `P0`.** The distribution of the released checkpoint over everything the researcher
  does not know about its production: seed, data order, hardware nondeterminism, number of
  steps, optimizer, post-processing (casting, quantization). The researcher does not know `P0`;
  they hold a *class* `𝒫0` of laws they consider possible. The size of `𝒫0` is the crux.
- **Scheme.** `(Embed, Verify)` with key `k` and message `m ∈ [N]` (the recipient's identity).
  `w' = Embed(w, k, m)`. `Verify(w'', k, aux)` returns `m̂` or ⊥; `aux` may include the clean `w`
  (an *informed* verifier; the distributor always has it). Fidelity: `L(w') − L(w) ≤ D_w` for a
  capability loss `L`.
- **Marked law `P1`.** Law of `Embed(W, K, M)` with `W ~ P0`, `K`, `M` random.
- **Blind detector.** A test `φ: 𝔽^n → [0,1]`. Size `α = sup_{P ∈ 𝒫0} E_P φ`, power against a
  scheme `1 − β = E_{P1} φ`.
- **Blind remover.** A randomized map `R: 𝔽^n → 𝔽^n` using no key, with `L(R(w')) − L(w') ≤ D_a`.
  Removal succeeds against a verifier if `P[Verify(R(w'), k, aux) = m]` falls to the level of a
  guess. It is judged by the verifier, never by `φ`.

Three verifier strengths are kept apart throughout, because the answers differ:
**V-blind** (key only), **V-informed** (key and clean `w`), **V-aligning** (informed, and it
first undoes function-preserving transformations by matching against `w`).

## Symmetries of the released format

`G` is the group of maps `g` on parameters with `f_{g·w} = f_w`. For the decoder-only
transformers used in the experiments (Llama/Qwen layout: RMSNorm with a per-channel gain,
SwiGLU MLP, separate q/k/v/o projections) the exact symmetries expressible *in the unchanged
file format* are:

| Symmetry | Acts on | Dimension / size | Exact? |
|---|---|---|---|
| MLP neuron permutation | rows of `gate`,`up`; columns of `down` | `d_ff!` per layer | yes |
| MLP neuron scaling `c ≠ 0` | row of `up` × c, column of `down` ÷ c | `d_ff` reals per layer | yes for SwiGLU (the `up` branch is linear); only `c > 0` and only on the pair (in, out) for ReLU; none for a GELU MLP except permutation |
| Head-internal change of basis | `q → A q`, `k → A^{-T} k` per head; `v → B v`, `o → o B^{-1}` | `2 d_head²` per head | q/k: only `A` commuting with the rotary rotation (2×2 block scalings/rotations per frequency pair) when RoPE is used; v/o: any invertible `B` |
| Head permutation | blocks of q,k,v rows and o columns | `n_heads!` per layer | yes (with grouped-query attention, within a kv group) |
| Residual signed permutation | every tensor that reads or writes the residual stream, and the norm gains | `2^d · d!` | yes for RMSNorm; LayerNorm with mean subtraction keeps only permutations and a global sign |
| Residual orthogonal rotation | as above | `d(d−1)/2` | **not** in the unchanged format: it requires the per-channel gains to be folded into neighbouring matrices (gains become 1), which is itself visible |

**Established**: permutation and scaling symmetries (Hecht-Nielsen 1990; Neyshabur et al. 2015,
"Path-SGD"); their use against white-box watermarks (Yan et al. 2023, "Rethinking white-box
watermarks on deep learning models under neural structural obfuscation", USENIX Security).
**Preliminary (proof)**: the table's statements for SwiGLU scaling and RoPE-commuting `A` are
verified numerically in file 25 (function equality to float tolerance on real models).

Two facts about `P0` and `G` drive later results:

- **`P0` is invariant under the discrete symmetries** (neuron and head permutations) whenever
  initialization and the optimizer treat units identically. **Established** in the sense that it
  follows from the equivariance of gradient methods under permutations.
- **`P0` is not invariant under the continuous ones.** Training leaves a preferred gauge:
  balanced norms across a scaling pair (Du, Hu & Lee 2018, "Algorithmic regularization in
  learning deep homogeneous models: layers are automatically balanced" for gradient flow), and a
  privileged residual basis under Adam-family optimizers (Elhage et al. 2023, "Privileged bases
  in the transformer residual stream"). **Established** for the cited settings; whether it holds
  strongly enough in released LLMs to be measurable is prediction P7 and P8.

## What a single checkpoint exposes

Everything a blind method can use falls in one of five classes. Each has a null that can be
stated without a reference model, and each null has a known failure mode.

| Class | What is measured | Reference-free null | Where the null fails |
|---|---|---|---|
| Storage | dtype, value grid, low mantissa bits, exponent use, metadata | "values were produced by casting from a wider type" ⇒ low bits uniform; "values were dequantized" ⇒ values on a grid | mixed-precision pipelines, re-saved or merged checkpoints |
| Gauge | scaling balance, basis alignment, unit ordering statistics | continuous gauge is the one training leaves | optimizers or post-processing that change the gauge benignly (weight folding, merging) |
| Spectrum | singular values per matrix | none that is distribution-free; i.i.d.-noise bulk is false for trained weights | always, for trained weights (heavy tails) |
| Marginals | moments, tails, histogram smoothness | histogram of a smooth density is locally smooth | quantized or pruned models |
| Exchangeability | the same statistic across comparable units (layers, heads, neurons, rows) | units of one kind are exchangeable, possibly after removing a depth trend | depth trends, special first/last layers; marks spread evenly over all units |

The exchangeability class gives a distribution-free valid p-value from one checkpoint only for a
unit named in advance (file 22, Proposition 22.5a). It does not detect or localize a mark whose
unit is chosen by the key: that marked law is itself exchangeable. Localization needs an added
assumption on the clean tail shape or on independence between statistics (corrected after review, file 26 §1).

Two exact symmetries of the unchanged format are missing from the table above and are not
covered by 22.7 or 23.1(b): scaling a norm gain `g → g ⊙ c` against column `i` of every matrix
that reads that norm's output, and a global positive scale of the residual stream when input and
output embeddings are untied (exact up to the RMSNorm epsilon). The q/k "pair" is the
implementation's RoPE pairing. Permutation invariance of `P0` also fails for block-quantized
formats, whose per-block scales are not permutation-equivariant (corrected after review, file 26 §13).

## Sources

Lehmann & Romano, *Testing Statistical Hypotheses*, 3rd ed. (Neyman-Pearson, invariance, Hunt-Stein).
Cachin 1998, "An information-theoretic model for steganography".
Uchida et al. 2017, "Embedding watermarks into deep neural networks".
Wang & Kerschbaum 2019, "Attacks on digital watermarks for deep neural networks".
Other sources are cited where used.
