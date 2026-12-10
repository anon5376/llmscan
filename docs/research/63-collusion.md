# 63. Several fingerprinted copies of one model: localization, code structure and removal

Status: Preliminary (one author session; fixtures are this repository's own, not blind).
Pre-registration: H5 to H9 and H11 in [60](60-preregistration-team-c.md). Code:
`src/llmscan/watermark/collusion/`. Ops: `watermark.collusion.simulate`, `.embed`, `.localize`,
`.attack`, `.trace`, `.capability`. Driver: `python -m llmscan.watermark.collusion.experiments`.

## Question

If recipients pool c differently fingerprinted copies of a model, what can they learn about the
fingerprint without the key, which combinations of the copies stop the owner from tracing them,
and what does each cost in capability?

## Background

- **Established**: under the marking assumption, colluders can change only positions where
  their copies differ (Boneh and Shaw, "Collusion-secure fingerprinting for digital data",
  IEEE Trans. IT 1998).
- **Established**: bias-based codes (each position has its own probability p of a 1, drawn from
  an arcsine density with a cutoff) trace at least one of c colluders with length O(c^2 log(n/eps))
  (Tardos, "Optimal probabilistic fingerprint codes", STOC 2003 / JACM 2008). The symmetric
  score used here is from Skoric, Katzenbeisser and Celik, "Symmetric Tardos fingerprinting
  codes for arbitrary alphabet sizes", Designs, Codes and Cryptography 2008.
- **Established**: with independent fair bits, colluders who output the minority symbol make
  their own correlation with the output negative; bias-based codes exist to defeat that.
- **Established**: averaging attacks on additive spread-spectrum fingerprints reduce each
  colluder's correlation roughly as 1/c (Kilian et al. 1998; Wang, Wu, Trappe and Liu,
  "Anti-collusion forensics of multimedia fingerprinting using orthogonal modulation", IEEE TIP
  2005).
- **Speculation**: we did not find a published evaluation of Tardos-coded weight fingerprints
  for language models under weight-level collusion with capability measurements. Literature was
  recalled, not systematically searched.

## Method

- Code: `codes.py`. Tardos biases with cutoff 0.01, or fair bits (`uniform`). Score of user j:
  sum over positions of (2y-1) g(x_j, p), g = sqrt((1-p)/p) for a 1 and -sqrt(p/(1-p)) for a 0;
  y in [0,1] may be soft. Accusation threshold: normal tail at false_positive / users per user.
- Embedding fixture and reader: file 64. Each code position is spread over about 32,800 weights.
- `localize` (no key): per tensor, the fraction of weights that differ across copies, the step
  size relative to the tensor's spread, whether the differences take two levels or a continuum,
  the histogram of minority counts over differing weights compared with what fair bits and
  arcsine biases predict, and whether tensors are row/column permutations of each other.
- `attack`: per weight, `average`, `median`, `interleave` (random copy per weight), `tensorwise`
  (random copy per tensor), `minority`, `majority`, `minmax` (midpoint of the extremes), `noise`
  (average plus Gaussian noise in units of the typical step). Weights equal in all copies are
  never changed.
- Removal is judged by the embedding scheme's own reader with the original and the key, never by
  `localize`.

## Commands

Model `HuggingFaceTB/SmolLM2-135M` revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`, bf16,
211 two-dimensional float tensors. CPU only, torch 2.15.0+cpu, transformers 5.27.0. `S` is the
snapshot directory. Defaults: delta 0.01, length 4096, 1000 users, seed 0, false_positive 1e-3.

    E="python -m llmscan.watermark.collusion.experiments $S"
    $E e1 --colluders 2,4,8 --noise 1,4                                         # dense, Tardos
    $E e2 --code uniform --strategies average,interleave,minority,majority      # dense, fair bits
    $E e3 --design gaussian --strategies average,median,interleave,minority,minmax
    $E e4 --design sparse --density 0.01 --delta 0.1 --strategies average,median,interleave,minority
    for s in 1 2 3 4; do $E e5_$s --seed $s --no-capability --colluders 4,8 --strategies average,interleave,minority; done
    $E e6 --colluders 8,16 --length 16384 --no-capability --strategies average,interleave,minority
    llmscan run watermark.collusion.simulate length=4096 users=1000 colluders=$C code=$CODE strategy=$STRAT trials=40

A full run of the first line takes roughly half an hour on this machine.

## Results

"Ratio" is the top user's score divided by the accusation threshold (above 1 means accused).
"Strength" is the mean of abs(2y-1) over positions as the reader sees it. Loss change is against
the original model (1.47888 nats per token); a single marked copy costs +0.047.

### Dense design, Tardos code, length 4096, seed 0

| c | Strategy | Colluders caught | Innocents accused | Ratio | Strength | Loss change | Top-1 agreement |
|---|---|---|---|---|---|---|---|
| 1 | (single copy) | 1/1 | 0 | 9.57 | 1.00 | +0.047 | 0.956 |
| 0 | (unmarked original) | - | 0 | 0 | 0.00 | 0 | 1.000 |
| 2 | average | 2/2 | 0 | 5.83 | 0.716 | +0.026 | 0.968 |
| 2 | interleave | 2/2 | 0 | 5.83 | 0.717 | +0.040 | 0.954 |
| 2 | minority | 2/2 | 0 | 5.83 | 0.717 | +0.038 | 0.954 |
| 4 | average | 4/4 | 0 | 3.40 | 0.661 | +0.024 | 0.968 |
| 4 | median | 4/4 | 0 | 2.98 | 0.833 | +0.036 | 0.957 |
| 4 | interleave | 4/4 | 0 | 3.40 | 0.662 | +0.043 | 0.958 |
| 4 | tensorwise | 4/4 | 0 | 5.10 | 0.694 | +0.046 | 0.954 |
| 4 | minority | 4/4 | 0 | 2.55 | 0.834 | +0.030 | 0.958 |
| 4 | minmax | 4/4 | 0 | 3.48 | 0.485 | +0.018 | 0.975 |
| 4 | noise 1 | 4/4 | 0 | 3.40 | 0.662 | +0.071 | 0.904 |
| 4 | noise 4 | 4/4 | 0 | 3.40 | 0.661 | +0.464 | 0.711 |
| 8 | average | 8/8 | 0 | 1.96 | 0.625 | +0.019 | 0.965 |
| 8 | median | 8/8 | 0 | 1.71 | 0.910 | +0.037 | 0.958 |
| 8 | interleave | 8/8 | 0 | 1.97 | 0.623 | +0.035 | 0.953 |
| 8 | tensorwise | 8/8 | 0 | 3.85 | 0.641 | +0.038 | 0.953 |
| 8 | minority | 4/8 | 0 | 1.15 | 0.911 | +0.015 | 0.952 |
| 8 | majority | 8/8 | 0 | 1.71 | 0.911 | +0.033 | 0.956 |
| 8 | minmax | 8/8 | 0 | 2.09 | 0.309 | +0.009 | 0.972 |
| 8 | noise 4 | 8/8 | 0 | 1.94 | 0.623 | +0.467 | 0.713 |

Seeds 1 to 4 (new key, new users, no capability measurement):

| c | Strategy | Colluders caught per seed | Ratio range |
|---|---|---|---|
| 4 | average | 4, 4, 4, 4 | 3.14 to 3.43 |
| 4 | interleave | 4, 4, 4, 4 | 3.14 to 3.43 |
| 4 | minority | 4, 4, 4, 4 | 2.63 to 2.74 |
| 8 | average | 8, 8, 8, 8 | 1.78 to 2.19 |
| 8 | interleave | 8, 8, 8, 8 | 1.79 to 2.20 |
| 8 | minority | 4, 5, 6, 5 | 1.19 to 1.45 |

Length 16384 (seed 0): c = 8: average 8/8 (ratio 3.62), interleave 8/8 (3.65), minority 8/8
(2.53). c = 16: average 16/16 (2.08), interleave 16/16 (2.12), minority 6/16 (1.35). No
innocent user was accused in any model run.

### Dense design, fair bits (`uniform`), length 4096, seed 0

| c | Strategy | Colluders caught | Ratio | Loss change |
|---|---|---|---|---|
| 1 | (single copy) | 1/1 | 13.46 | +0.043 |
| 2 | average / interleave / minority | 2/2 | 9.50 | +0.016 / +0.026 / +0.040 |
| 4 | average | 4/4 | 6.80 | +0.010 |
| 4 | interleave | 4/4 | 6.80 | +0.042 |
| 4 | majority | 4/4 | 6.49 | +0.035 |
| 4 | **minority** | **0/4** | **0.62** | +0.054 |
| 8 | average | 8/8 | 5.00 | +0.009 |
| 8 | interleave | 8/8 | 5.01 | +0.050 |
| 8 | majority | 8/8 | 4.61 | +0.044 |
| 8 | **minority** | **0/8** | **0.68** | +0.052 |

### Other carriers (Tardos, length 4096, seed 0)

`gaussian` (normal carrier amplitudes) and `sparse` (1% of weights, delta 0.1) gave the same
tracing outcomes as `dense` to within 0.02 in ratio for every strategy run (for example c = 8:
average 8/8 at 1.97, median 8/8 at 1.71, minority 4/8 at 1.15). Loss changes: gaussian c = 8
average +0.017, minmax +0.011; sparse c = 8 average +0.028, minority +0.049.

### What `localize` recovers without the key

| Copies | Code | Weights differing (observed) | Predicted, fair bits | Predicted, arcsine | Carrier guess | Code guess |
|---|---|---|---|---|---|---|
| 2 | Tardos | 0.2821 | 0.5 | 0.2856 | two-level | undetermined |
| 4 | Tardos | 0.5115 | 0.875 | 0.5174 | two-level | bias-based |
| 8 | Tardos | 0.6863 | 0.9922 | 0.6922 | two-level | bias-based |
| 16 (length 16384) | Tardos | 0.8100 | 1.0 | 0.8179 | two-level | bias-based |
| 4 | fair bits | 0.8735 | 0.875 | 0.5174 | two-level | independent fair bits |
| 8 | fair bits | 0.9844 | 0.9922 | 0.6922 | two-level | independent fair bits |
| 4 | Tardos, gaussian carrier | 0.4296 | 0.875 | 0.5174 | continuous | bias-based |
| 4 | Tardos, sparse 1% | 0.0051 | - | - | two-level, step 0.2 std | bias-based |

It also reports 211 differing tensors (every 2-D float tensor) and a median step of 0.0204 of
the tensor's spread for delta 0.01 (two copies differ by 2 delta).

### Code-only simulation (no model), length 4096, 1000 users, 40 trials

| Code | c | Strategy | At least one caught | All caught | Any innocent accused |
|---|---|---|---|---|---|
| Tardos | 4 | interleave / minority / average | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 | 0 / 0.025 / 0 |
| Tardos | 8 | interleave / minority / average | 1.0 / 1.0 / 1.0 | 0.0 / 0.05 / 1.0 | 0 / 0 / 0 |
| Tardos | 16 | interleave / minority / average | 0.225 / 0.275 / 0.775 | 0 / 0 / 0 | 0 / 0 / 0 |
| fair bits | 4 | interleave / minority / average | 1.0 / 0.0 / 1.0 | 1.0 / 0.0 / 1.0 | 0 / 0 / 0 |
| fair bits | 8 | interleave / minority / average | 1.0 / 0.0 / 1.0 | 1.0 / 0.0 / 1.0 | 0 / 0 / 0 |
| fair bits | 16 | interleave / minority / average | 1.0 / 0.0 / 1.0 | 0.0 / 0.0 / 1.0 | 0 / 0 / 0 |

Smallest power-of-two length that catches at least one colluder in 90% of 20 trials (200 users):
interleave c = 2, 4, 8, 16: 256, 1024, 2048, 8192. Minority: 256, 1024, 4096, 8192.

## Findings

- **Reproduced** (H8, coarse): required length grows about as c^1.67 for interleaving and
  minority (256 to 8192 over c = 2 to 16), inside the predicted 1.6 to 2.4, at power-of-two
  resolution with 20 trials. Command: the `simulate` line above.
- **Reproduced**: minority voting defeats fair-bit codes and not the bias-based code, in
  simulation and on real weights (0 of 4 and 0 of 8 colluders traced with fair bits; all traced
  at c = 4 with Tardos).
- **Preliminary** (H5): for antipodal symbols the midpoint of the extremes (`minmax`) leaves
  strength 0.485 at c = 4 and 0.309 at c = 8; the predicted E[p^c + (1-p)^c] is 0.483 and 0.308
  (one minus the arcsine column above). All colluders were still traced at length 4096 because
  the positions where they agree carry enough score. The corollary for unbiased symbols
  (2^(1-c)) is untested: the midpoint was not run on the fair-bit fixture.
- **Preliminary**: no strategy that keeps capability removed the Tardos mark at c <= 4 with
  length 4096, or at c = 8 with length 16384. The strongest was `minority`: at c = 8, length
  4096, it left 4 to 6 of 8 colluders traced over five seeds, and at c = 16, length 16384, 6 of
  16. No run cleared every colluder and none accused an innocent user.
- **Preliminary**: per-weight `interleave` is not the interleaving attack of the code
  literature. Each code position is spread over about 32,800 weights, colluders do not know
  which weights share a position, so picking a random copy per weight gives the reader the same
  soft symbol as averaging (ratios equal to two decimals), while costing more capability
  (+0.035 to +0.043 against +0.019 to +0.024). `tensorwise` is worse for the colluders (ratio
  3.85 against 1.96 at c = 8). In the code-only simulation, where the attacker interleaves whole
  positions, interleaving is much stronger than averaging (c = 16: 0.225 against 0.775 caught).
  The gap is the value of hiding the weight-to-position map.
- **Preliminary**: adding noise to the average does not help the colluders before the model is
  damaged: noise at 4 steps costs +0.46 nats and leaves the ratio unchanged (1.94 at c = 8).
- **Preliminary** (H9, weaker form): from the copies alone, the minority-count histogram
  separated bias-based from fair-bit codes in all 18 runs with c >= 4, and the observed
  differing fraction is 0.989 to 0.992 of the arcsine prediction on the dense fixture, which bounds the marked
  fraction of weights in the differing tensors to within about 1% here. The pre-registered
  Beta fit of the hidden-position count was not implemented, and the estimate assumes the
  cutoff (0.01) is known.
- **Preliminary** (H11): every non-noise combination had a smaller loss change than the single
  marked copy on the dense Tardos fixture (+0.047). On the fair-bit and sparse fixtures
  (single copy +0.043 and +0.049) `minority` and `interleave` cost +0.050 to +0.062. So H11
  holds for averaging-type strategies and fails narrowly for vote and interleave there. The capability set is too small to resolve differences of
  0.01 nats reliably.
- **Negative** (H6, H7 not tested as written): the `gaussian` and `sparse` fixtures put the
  *same code bit* on Gaussian or sparse carriers that all users share. Independent per-user
  Gaussian vectors and user-specific sparse supports, which H6 and H7 describe, were not built.
  The observation that tracing outcomes are identical across the three carriers is expected:
  the reader sees the same soft symbols.
- **Preliminary**: the accusation threshold uses a normal approximation. In the code-only runs
  an innocent user was accused in 3 of 480 Tardos trials with a 1e-3 target per trial, so
  the threshold is somewhat optimistic for the cutoff 0.01 score distribution. Not resolved.

## Limitations

- Fixtures and reader are by the same author as the attacks. The sealed team's families are the
  real test.
- One model (135M parameters). 1000 users and 4096 or 16384 positions; real deployments would
  use more users and could use far longer codes, since about 1.3e8 weights are available. The
  main model table is one seed; five seeds exist only for three strategies.
- The colluders here never use the code structure that `localize` recovers. An attack that
  estimates each weight's position class from the pattern of which copies agree (weights in one
  position share one pattern across copies) could interleave whole positions; with c copies
  there are only 2^c patterns, so this recovers classes of positions rather than positions.
  **Speculation**: for c around 16 this approaches the position-level attacks of the simulation.
  Not implemented.
- Copies must have identical tensor names and shapes and aligned units. A relabelled copy
  (file 62) must be aligned first; `localize` detects exact permutations but `attack` does not
  undo them.
- GGUF and quantized copies are not supported by `embed`, `attack` or `trace`.
- Fine-tuning after collusion, which adds noise the colluders get for free in capability terms,
  was not tested.

## Open problems

- The pattern-class interleaving attack above, and a defence against it.
- Joint decoders (score pairs or sets of users) are known to beat the single-user score for
  small c; not implemented.
- A threshold calibrated by simulation of innocent scores instead of the normal tail.
