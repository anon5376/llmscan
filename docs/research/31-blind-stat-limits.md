# 31. Limits of blind single-checkpoint watermark analysis

Question: with one checkpoint and nothing else (no reference, key, verifier, algorithm, or
knowledge that a mark exists), what can be decided about a weight watermark, and what cannot?

Labels follow `README.md`. Experiments referred to are in files 32-36.

## Setting

A checkpoint is a list of tensors \(W\) stored as float codes. A clean model is a draw from an
unknown distribution \(P\) (architecture, data, optimiser, seed, export pipeline). An embedder
\(E_k\) with secret key \(k\) maps \(W\) to \(W'\); the owner's verifier \(V_k\) is a test that
uses the key. The analyst sees one checkpoint and answers evidence / no evidence / insufficient.

The analyst does not know \(P\). All they have is a class \(\mathcal{P}\) of distributions they
are willing to call clean. A detector with false-positive rate \(\alpha\) must hold that rate for
every \(P \in \mathcal{P}\).

## L1. Power is bounded by the distance to the nearest clean model

**Established** (Neyman-Pearson; Cachin 1998, "An information-theoretic model for
steganography"). Let \(Q\) be the distribution of marked checkpoints. For any test,
\(\alpha + \beta \ge 1 - \mathrm{TV}(P, Q) \ge 1 - \sqrt{\mathrm{KL}(Q\|P)/2}\). Because \(P\) is
unknown, the bound holds with \(\inf_{P \in \mathcal{P}} \mathrm{TV}(P, Q)\).

Consequence: if the marked distribution is itself in the clean class, no blind detector beats
guessing. "Is detection possible?" is the question "does the mark push the checkpoint outside
everything a clean pipeline produces?". That depends on \(\mathcal{P}\), an empirical object.
File 33 measures it: clean public checkpoints differ from each other, in every statistic we
compute, by more than most fixtures move them.

## L2. Symmetry marks are exactly undetectable, and trivially removable

Permutation symmetry of hidden units is **Established** (Hecht-Nielsen 1990). Its use as a
watermark limit is **Preliminary** here (fixture `order`, file 34; no file 36 exists).

An MLP block with \(n\) hidden units computes the same function under any of \(n!\) orderings.
Training from a symmetric initialisation is exchangeable in the unit index, so \(P\) is invariant
under the permutation group \(G\). An embedder that picks \(g_k \in G\) by key and stores
\(g_k W\) gives \(Q = P\) and \(\mathrm{TV} = 0\): no statistic, with any amount of compute,
separates it from clean. Capacity is \(\log_2 n!\) bits per block (about 19,000 for \(n=2048\)).

The same holds for every function-preserving group the export pipeline does not canonicalise:
positive rescaling across homogeneous layers, paired sign flips, and orthogonal changes of basis
of a residual stream without per-coordinate nonlinearity or gain. A rotation is detectable in
principle only where a privileged basis exists; we did not build that test (**Speculation**).

The same symmetry removes these marks without detecting them: apply a fresh random \(g \in G\).
The result is again a draw from \(P\). Undetectable does not imply unremovable.

## L3. Keyed pseudo-random marks are visible only through what they destroy

Let the embedder replace a statistic \(s(W)\) (low bits, residues modulo a step) by keyed
pseudo-random values. Without the key these are computationally indistinguishable from uniform
(**Established**: definition of a pseudo-random function). The analyst can only test
"\(s(W)\) is uniform" against "\(s(W)\) has the structure clean models have".

- Clean \(s(W)\) already uniform: \(Q\) and \(P\) are computationally indistinguishable;
  detection would break the PRF. This is the case for the low mantissa bits of weights trained
  and stored in float32, and for residues modulo a step much finer than the features of the
  weight density.
- Clean \(s(W)\) structured: overwriting it is detectable, with power set by the strength of
  the structure. For 16-bit floats the structure is the slope of the weight density across the
  two values of a code pair (file 32). For \(N\) values the pooled pair statistic under full
  replacement has expected z-score \(z \approx c\,2^{-m}\sqrt{N}\), \(m\) the mantissa width.
  **Preliminary** (file 32): bfloat16 (\(m=7\)) gives \(c \approx 0.4\), i.e. power 6.4 at
  \(N = 4\times10^6\). Half precision (\(m=10\)) needs 64 times the values for the same power;
  float32 (\(m=23\)) about \(4\times10^{9}\) times: out of reach.

An embedder that preserves the structure moves from the second case to the first: LSB matching
instead of replacement, dithered instead of plain QIM, or any model-based embedding
(**Established** in image steganography: Sallee 2003; Westfeld 2001 for the pair attack that
replacement falls to). File 34 shows both sides.

## L4. Sub-noise additive marks: the owner gains \(\sqrt{N}\), the analyst nothing

Additive spread spectrum (**Established**: Cox et al. 1997; in networks Uchida et al. 2017):
\(W' = W + \epsilon\sigma c\) with keyed unit-variance \(c\) over \(N\) values.

- Owner: correlation with \(c\) gives \(z = \epsilon\sqrt{N}\); \(\epsilon = 0.02\),
  \(N = 10^6\) gives 20.
- Analyst: without \(c\), each value's marginal is the clean density convolved with a kernel of
  width \(\epsilon\sigma\). For Gaussian \(c\), if the clean class is closed under small Gaussian
  perturbation and rescaling, \(Q \in \mathcal{P}\) and L1 gives no power. It is so closed in
  practice: weight decay, learning rate and training length move \(\sigma\) by far more than
  the factor \(1 + \epsilon^2/2 = 1.0002\). For a \(\pm1\) carrier the marginal changes only in
  cumulants of order four and above, by a relative \(\epsilon^4 \approx 10^{-7}\), against a
  layer-to-layer kurtosis spread of order one in clean models.

To the analyst the checkpoint holds no usable information about such a mark while it holds
twenty standard deviations for the key holder. This asymmetry is why a universal blind detector
cannot exist. The same argument covers projection marks (Uchida) and low-rank marks whose
singular value stays inside the spectrum: the mark is a direction the analyst cannot name, and a
blind search over \(N\) directions pays a \(\sqrt{2\ln N}\) price the owner does not. A low-rank
mark is visible only above the edge of the clean spectrum (**Established** for noise matrices:
Baik, Ben Arous, Péché 2005), and trained matrices already carry many learned outliers (file 35).

What a blind test can catch is not the mark but the act of writing it: values re-rounded after
the addition (file 34).

## L5. Removal

Removal is judged by \(V_k\), which the analyst cannot run. What can be said (measurements in
file 34; an earlier text cited a file 36 that does not exist):

1. Fragile position-addressed marks (low bits, fine QIM) are destroyed by any perturbation as
   large as the embedding change, at a capability cost set by that amplitude.
2. Redundant additive marks: noise of relative size \(\eta\) lowers the owner's score only to
   \(z' = \epsilon\sqrt{N}/\sqrt{1+\eta^2}\). Halving \(z\) needs \(\eta = \sqrt3\), which
   destroys the model. Blind noise cannot remove them.
3. Anything addressed by position is misaligned by a function-preserving reordering. An owner
   who kept the original weights re-aligns neurons by matching them (they are the same vectors
   up to the mark) and verifies again. Symmetry removal therefore defeats only a verifier that
   does not re-align.
4. Marks in the function (backdoors, output-distribution marks) survive all of the above,
   because the function is unchanged. They are outside a weight-statistics method.

A blind party can never certify removal. The strongest available statement is "every mark that
cannot survive perturbation X is destroyed", for a stated X.

## L6. What one checkpoint does reveal: processing history

- which float grid each tensor was last rounded to, and whether it changed afterwards;
- whether rounding was to nearest-even (an excess of even codes) and whether the low bit plane
  was overwritten since (pair statistic) or repeats (lag test);
- which tensors differ from their same-role neighbours in these respects.

A mark is blindly visible exactly when embedding leaves such a trace and ordinary pipelines do
not. File 33 shows fine-tuning, merging, dequantisation and format conversion leave the same
traces as post-hoc edits. Hence two tiers: evidence only for traces no clean checkpoint in our
set shows; "insufficient-evidence" for traces that are real but have innocent explanations.

## Identifiability summary

| Mark | Blind detection | Blind removal | Reason |
|---|---|---|---|
| LSB replacement, 16-bit floats, enough values | yes | yes (randomise low bits) | destroys pair structure (L3) |
| Repeating low-bit pattern | yes | yes | serial correlation absent in clean matrices |
| LSB replacement, float32-trained weights | no | yes | clean low bits already uniform (L3) |
| LSB matching, dithered QIM | no | yes, at the mark's amplitude | cover-preserving (L3) |
| Additive spread spectrum, projection | no (only a re-rounding trace) | no | L4, L5.2 |
| Low-rank inside the spectrum | no | no | L4 |
| Neuron order and other symmetry codes | no, provably | yes, trivially | L2 |
| Any position-keyed mark, owner keeps original | n/a | not against re-alignment | L5.3 |

"Yes" is relative to the clean class we measured; an unseen clean pipeline could produce the
same trace.

## Open problems

- A privileged-basis test for residual rotations.
- Whether training leaves a cross-layer signature that an additive mark at
  \(\epsilon \ge 0.05\) measurably breaks; peer tests saw nothing at 0.02.
- A principled clean class: \(\mathcal{P}\) here is "what about 55 public checkpoints look like".
