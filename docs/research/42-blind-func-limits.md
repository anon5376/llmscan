# 42. Limits of blind single-checkpoint watermark analysis (Team D2)

Status: theory with experimental support from file 41. Labels follow `README.md`.

## Question

With one checkpoint and nothing else (no clean copy, no sibling, no scheme, no key, no verifier,
no prior that a mark exists), when can a watermark in the weights be detected, located or removed,
and when is that impossible in principle?

## Setting

A checkpoint is a parameter vector `theta`. The owner draws a clean `theta0` from a training
distribution `P` and publishes `theta = E_k(theta0)` for a secret key `k`. The analyst sees one
`theta` and must decide between `theta ~ P` and `theta ~ Q = E_K(P)` without knowing `P`, `E` or `K`.

## Results

**L1. Detection is bounded by the total variation between `P` and `Q`. (Established)**
For any test, `TPR - FPR <= TV(P, Q)` (Le Cam's two-point bound; it is the same statement that
makes perfectly secure steganography undetectable, Cachin 1998, "An information-theoretic model for
steganography"). The analyst does not know `P`; a detector must replace it with a model of what
trained checkpoints look like, and can only be as good as that model. No test has power against a
scheme whose marked distribution equals the clean one.

**L2. Schemes with `TV = 0` exist and are cheap: marks in the symmetry group. (Established for the
symmetries; Preliminary for the watermark use, reproduced on our fixtures)**
A transformer's function is unchanged by permuting MLP neurons, permuting attention heads,
rotating Q/K within a head pair, and, for homogeneous activations, reciprocal scaling (Hecht-Nielsen
1990; Entezari et al. 2022; Ainsworth et al. 2023, "Git Re-Basin"). Training has no preferred
neuron order, so `P` is invariant under permutation. A mark that encodes bits in the *order* of
neurons maps `P` onto itself: `Q = P` exactly, provided the order written is uniformly
distributed and independent of the weights given no key (file 90 §4: an order that is a function
of the weights, such as a sorted order, is visible; so is the canonical form of L3). Our `perm` fixture stores 64 bits this way; every
statistic of ours is identical before and after (file 41, E3), as L1 requires.
Capacity is large: `log2(n!)` bits per layer of `n` neurons (about 14,000 bits for n = 1536).

**L3. A `TV = 0` mark that lives only in the gauge is removable without detecting it. (Preliminary;
the author's own fixtures only, file 41 E4. Was labelled Original; that label needs reproduction by
another session, `README.md`, and the review in file 90 did not rerun E4)**
Mapping the checkpoint to a canonical representative of its symmetry orbit destroys every bit
stored in the orbit position and leaves the function unchanged. Detection and removal are therefore
separate problems: removal can succeed where detection is impossible. The catch is L4.

**L4. Removal from the gauge defeats only verifiers that read positions. (Preliminary; the author's own
fixtures only. Was labelled Original, see L3)**
An owner who keeps `theta0` can re-align a canonicalized copy by weight matching and read the
mark again if any of it lives in the *values* rather than their order. After
`watermark.canonicalize`, our positional Uchida and spread-spectrum verifiers fall to chance (BER
0.56; z from 1880 to -0.4), and the same verifiers given alignment recover fully (BER 0.00; z 1870).
A blind analyst cannot tell which kind of verifier the owner has, so "the mark was removed" is
never something the analyst can assert from the checkpoint alone.

**L5. Value-space marks below the natural spread are statistically invisible, and can still carry
many bits. (Established in principle: spread-spectrum watermarking, Cox et al. 1997; Reproduced
here)**
A keyed pattern of relative amplitude `alpha` spread over `n` weights is read by the key holder at
`z ~ alpha * sqrt(n)`; without the key the analyst faces `2^n`-many candidate directions and the
marginal distribution of each weight moves by `O(alpha^2)`. At `alpha = 0.02` on four SmolLM2-135M
matrices the owner reads z = 1880 while our detectors and a gradient-stationarity test see nothing
(file 41, E5-E6). A blind detector for this class would need a model of `P` accurate to better than
`alpha`, and public checkpoints of the same family differ from one another by far more.

**L6. Blind removal by perturbation is a losing trade against spread marks. (Reproduced; Negative)**
To drown a spread mark the analyst must add noise of the same order as the *signal that the owner
integrates over n weights*, in an unknown direction. Noise large enough to matter destroys the model
first: at relative noise 0.3 perplexity rises from 25 to 10,000 and the mark still reads at z = 129
(file 41, E7). Shaping the noise by a Fisher estimate does not change the ordering.

**L7. Internal-reference detectors cannot see a uniform change. (Established logic; Preliminary
evidence)**
Any detector that uses the checkpoint's own units as its null (other neurons in the layer, other
layers, other unreachable rows) is blind to a mark applied equally to all of them, and is fooled
by a benign process that treats units unequally. We observed both: a scale mark on every neuron of
a layer by the same factor only shifts the layer median, which is family-specific (Gemma 3 sits at
+0.9); and a public merge of two differently trained models (Aculi/Tinyllama-2B) is flagged.

**L8. Behavioural fingerprints: discovery without the key is a search over `V^L` inputs.
(Established; Preliminary evidence for the detectable special case)**
A trigger of `L` tokens over a vocabulary `V` has `V^L` candidates and a well-trained fingerprint
responds to one of them. Blind discovery is possible only when the fingerprint over-generalizes,
which is an implementation defect, not a property of the class: our fingerprint trained with
negative examples is invisible to the same probe that finds the naive one (file 41, E8).

## What remains identifiable from one checkpoint

| Situation | Detect | Locate | Remove |
|---|---|---|---|
| Mark in neuron/head order, keyed and independent of the weights | impossible (L2) | impossible | yes vs positional verifiers, no vs aligning owners (L3, L4) |
| Mark in MLP scale gauge, larger than ~3x the layer's natural spread on >= 2% of neurons | yes | to the layer and neurons | yes, same caveat |
| Mark in MLP scale gauge, smaller or on few neurons | no | no | yes, same caveat |
| Values written to unreachable embedding rows, unlike the other unreachable rows | yes when >= 8 such rows exist | to the row | not implemented; resetting rows is the obvious edit |
| Keyed additive pattern in ordinary weights (Uchida, spread spectrum) | no (L5) | no | no (L6) |
| Over-generalizing trigger fingerprint | yes | the response string, not the weights | not attempted |
| Trigger fingerprint trained with negatives | no (L8) | no | not attempted |

"Yes" rows are development-fixture results (file 41), not blind-evaluation results.

## Consequences for the tool

- `no-evidence` means "the channels this detector covers look ordinary". Each Evidence lists what
  it cannot see. Nothing here supports calling a checkpoint clean.
- `insufficient-evidence` is returned when a channel does not exist in the checkpoint (no gated
  MLP, fewer than 8 unreachable rows, unreadable dtype, unsupported layout).
- `watermark.canonicalize` is a gauge normalizer. Its documentation must not call it a watermark
  remover: per L4 its effect on an unknown verifier is unknowable from the checkpoint.

## Open problems

- A sharper null for the scale gauge: predict the balance spread from optimizer and weight decay,
  so the threshold is derived instead of measured.
- Whether weight-space structure induced by training (e.g. heavy-tailed spectra) bounds the
  capacity of invisible value-space marks at a fixed capability cost.
- Gauge canonicalization for architectures with LayerNorm-MLP (GPT-2, GPT-NeoX scale gauge is
  absent because GELU is not homogeneous; only permutations are handled).
