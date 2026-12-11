# 34. Blind sanitisation judged by the owner's verifier

Status: one host model, one key per fixture, one evaluation text, the authors' own fixtures.
Sealed blind round 1 ([40-blind-round-1](40-blind-round-1.md)), where this sanitiser with default settings is removal method A: 5 of
18 marked checkpoints had the mark removed under both owner verifiers, 9 kept it, 4 inputs were
refused. The removal rates below hold for the fixture families listed and did not carry over to
unseen designs. Inferring "removed" from the detectors' silence on the output was wrong for 5 of
the 9 outputs on which the detectors were silent.

## Question

Which marks does a party with one checkpoint and no key remove by transformations it can always
apply, and at what cost in model quality? Removal is judged by the fixture's keyed verifier, never
by our detector.

## Method

`watermark.blind_stat_sanitize` (`sanitize.py`) writes a new checkpoint through
`llmscan.patch.apply_edit`. Options: `permute` (a random permutation of each MLP's hidden neurons,
applied consistently to the up, gate and down projections, which leaves the function unchanged),
`low_bits=k` (randomise the k lowest code bits of every matrix), `noise=s` (Gaussian noise of s
times each tensor's standard deviation).

The verifier is run twice on each output: as is, and after the owner realigns neurons against the
clean reference (`fixtures.realign`), which only the owner can do. Capability is the change in mean
next-token negative log likelihood (nats per token) on the fixed passage `evaluate.TEXT`, relative
to the unmarked model (2.6521).

## Reproduction

Commit `8bdafdc`, HuggingFaceTB/SmolLM2-135M `93efa2f097d5`, torch 2.15.0
CPU, transformers 5.27.0, fixtures from doc 32.

```bash
python -m llmscan.watermark.blind_stat.bench removal \
  ~/models/HuggingFaceTB__SmolLM2-135M ~/fx/HuggingFaceTB__SmolLM2-135M
```

## Results

Each cell: outcome (owner z as is / owner z after realignment, NLL change against the unmarked
model). "removed" means realigned owner z below 6; "weakened" means it fell below half its
starting value but stays above 6; "survives" otherwise.

| Fixture | Owner z before | permute | low_bits=1 | low_bits=3 | noise=0.01 | noise=0.05 | permute+low_bits=1 |
|---|---|---|---|---|---|---|---|
| dqim-12 | 861 | survives (z 142 / 861, -0.001) | survives (z 813 / 813, -0.005) | weakened (z 407 / 407, +0.021) | survives (z 480 / 480, +0.015) | removed (z -1 / -1, +0.196) | survives (z 134 / 813, -0.003) |
| lowrank-12 | 16 | survives (z 9 / 16, -0.001) | survives (z 16 / 16, -0.005) | survives (z 16 / 16, +0.022) | survives (z 16 / 16, +0.015) | survives (z 16 / 16, +0.195) | survives (z 9 / 16, -0.003) |
| lsb_match-all | 11597 | survives (z 4734 / 11597, +0.006) | removed (z 0 / 0, +0.001) | removed (z -0 / -0, +0.024) | weakened (z 95 / 95, +0.022) | removed (z -0 / -0, +0.204) | removed (z 0 / 0, +0.003) |
| lsb_repeat-4 | 1371 | survives (z 848 / 1371, -0.000) | removed (z -0 / -0, -0.004) | removed (z 0 / 0, +0.022) | weakened (z 11 / 11, +0.015) | removed (z -1 / -1, +0.196) | removed (z -0 / -0, -0.003) |
| lsb_replace-4 | 1371 | survives (z 727 / 1371, -0.000) | removed (z 0 / 0, -0.004) | removed (z -1 / -1, +0.022) | weakened (z 10 / 10, +0.016) | removed (z 1 / 1, +0.196) | removed (z 0 / -0, -0.003) |
| lsb_replace-all | 11597 | survives (z 4735 / 11597, -0.001) | removed (z 1 / 1, -0.004) | removed (z 1 / 1, +0.022) | weakened (z 95 / 95, +0.015) | removed (z -0 / -0, +0.196) | removed (z 1 / -1, -0.003) |
| lsb_replace-half | 8201 | survives (z 3349 / 8201, +0.003) | removed (z 0 / 0, -0.004) | removed (z 3 / 3, +0.022) | weakened (z 66 / 66, +0.018) | removed (z 0 / 0, +0.199) | removed (z 0 / -1, -0.003) |
| lsb_replace-tenth | 3668 | survives (z 1497 / 3668, +0.000) | removed (z 2 / 2, -0.004) | removed (z -1 / -1, +0.022) | weakened (z 30 / 30, +0.016) | removed (z 1 / 1, +0.197) | removed (z 2 / 0, -0.003) |
| order | 215 | removed (z -2 / -2, +0.000) | survives (z 215 / 215, -0.002) | survives (z 214 / 214, +0.036) | survives (z 215 / 215, +0.029) | survives (z 214 / 214, +0.184) | removed (z -2 / -2, -0.005) |
| projection-12 | 55 | survives (z 33 / 55, +0.143) | survives (z 55 / 55, +0.139) | survives (z 55 / 55, +0.165) | survives (z 55 / 55, +0.144) | survives (z 55 / 55, +0.262) | survives (z 33 / 55, +0.142) |
| qim-12 | 744 | survives (z 268 / 744, +0.008) | survives (z 705 / 705, +0.004) | weakened (z 352 / 352, +0.030) | survives (z 413 / 413, +0.023) | removed (z -0 / -0, +0.199) | survives (z 256 / 706, +0.005) |
| spread-12 | 50 | survives (z 17 / 50, +0.003) | survives (z 50 / 50, -0.002) | survives (z 50 / 50, +0.024) | survives (z 50 / 50, +0.018) | survives (z 50 / 50, +0.195) | survives (z 17 / 50, -0.000) |
| spread_gauss-12 | 52 | survives (z 13 / 52, +0.030) | survives (z 52 / 52, +0.026) | survives (z 52 / 52, +0.055) | survives (z 52 / 52, +0.042) | survives (z 52 / 52, +0.207) | survives (z 13 / 52, +0.028) |

## Findings

- **Preliminary.** Randomising one low bit removes every LSB-domain mark (replacement at any
  rate, repeated identifier, matching): owner z falls from 1371 to 11597 down to |z| < 2, with
  NLL change within 0.005 nats. This needs no detection, as H7 predicted.
- **Preliminary.** Neuron permutation removes the neuron-order mark (z 215 to -1.7) with NLL
  change 0.000 and is not undone by realignment, because the mark is the order itself.
- **Negative.** Permutation alone removes nothing else. It lowers the as-is verifier score for
  index-keyed marks, but an owner holding the clean weights realigns the neurons and recovers the
  full score in every case (for example dithered QIM 861 to 142 as is, 861 after realignment).
  A blind party cannot tell these two outcomes apart.
- **Negative.** QIM and dithered QIM survive one-bit randomisation (z 744 to 706, 861 to 813).
  Three-bit randomisation and 1% noise only halve the score. 5% noise removes them, at a cost of
  0.20 nats per token (about 7% of the baseline NLL).
- **Negative.** The spread-spectrum, projection and rank-one marks survive every sanitiser tried,
  including 5% noise at 0.20 nats, with owner z unchanged (50, 52, 55, 16). No blind
  transformation here removes them at acceptable cost.
- **Negative (independent review, file 90 §5).** The default sanitiser output of unmarked
  SmolLM2-135M is called `watermark-evidence` by `watermark.blind_stat_detect` (pooled pair z 29.9,
  estimated overwrite rate 0.92, five role groups, reported p 2.9e-194). Randomising the low bit is
  the trace the detector looks for. A sanitised file is therefore not "clean-looking", and the
  detector cannot confirm removal.
- **Negative.** `bench removal` records `owner_detects` with an extra bit-error rule
  (bit error <= 0.25). Under that rule dithered QIM after `low_bits=3` counts as undetected at
  z = 407. The table above uses z alone for that reason.
- The projection fixture itself costs 0.14 nats per token before any sanitising, so it is not a
  quality-preserving mark as built.

## Limitations

- One model, one passage, one seed. No seed-to-seed spread was measured, so NLL changes of a few
  thousandths of a nat (some are negative) cannot be told from zero.
- The blind party never learns whether removal succeeded; these numbers exist only because we
  hold the keys. Our detector's silence after sanitising says nothing (it was silent before, for
  most of these marks).
- Fine-tuning, pruning, re-quantisation and distillation were not tried as removal attacks.
