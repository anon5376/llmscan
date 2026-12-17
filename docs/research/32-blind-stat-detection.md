# 32. Blind statistical detector: development results on own fixtures

Status: development results on the authors' own fixtures. Sealed blind round 1 ([40-blind-round-1](40-blind-round-1.md)) has since
been scored: this detector found 1 of 18 marked checkpoints, abstained on 14 and missed 3, and no
method found any of the 8 checkpoints whose mark design was held out of the development set. The
fixture detection rates below therefore do not carry over to unseen designs. Every number here
comes from fixtures this team made itself, so none of it is blind evidence.

## Question

Which controlled weight watermarks does `watermark.blind_stat_detect` find from one checkpoint,
which does it localise, and which does it miss?

## Method (what the detector reads)

Per tensor, streamed one tensor at a time (`blind_stat/scan.py`, `bits.py`, `spectral.py`):

1. Grid state: whether every value sits on the bfloat16 grid (`native` for BF16 storage, `coarse`
   for F16/F32 storage holding bf16-exact values), on no grid (`none`), or partly (`mixed`).
2. Pair test: counts of adjacent float codes (2k, 2k+1) inside one binade. This is the
   pairs-of-values idea of Westfeld and Pfitzmann's chi-square attack applied to float codes
   (Established for images; applied to weights here).
3. Serial test: autocorrelation of the lowest code bit at lags 1 to 64 and at long lags.
4. Histogram comb: periodic structure in the value histogram (QIM lattices).
5. Peer scores: each statistic compared, with median/MAD, against at least six tensors of the same
   role and shape in other layers (`peers.py`). This is the only two-sample test implemented.
6. Spectral features (top singular values, stable rank, outliers) scored against peers only.

Decision rule (`detect.py`): `watermark-evidence` only when pair or serial statistics pass fixed
thresholds on pure-grid tensors that have peers. Grid, peer, comb and spectral anomalies alone give
`insufficient-evidence`, and so does a checkpoint whose tests have too little power (float32
tensors, tiny models). Otherwise `no-evidence`. Thresholds were set on the development zoo of
doc 33, so the false-positive figures there are in-sample. Correction from the independent review
(file 90 §5, doc 33 addendum): the second number of `pooled_z` (the pair statistic on the second
bit, described in the code as a control) also triggers `watermark-evidence` when it is 5 or more,
and the rule gives false `watermark-evidence` on dequantised, pruned and sanitised clean
checkpoints and on 3 of 28 public checkpoints outside the zoo. Every "detected" entry below is
therefore a statement about fixtures against their own clean host, not a positive predictive value.

## Reproduction

Commit `8bdafdc` on `toolkit/d1-blind-stat`. Ubuntu, 8 vCPU Intel Xeon, 31 GB RAM, no GPU,
Python 3.10.12, numpy 2.4.6. Models from Hugging Face at these revisions:
HuggingFaceTB/SmolLM2-135M `93efa2f097d5`,
Qwen/Qwen2.5-0.5B-Instruct `7ae557604adf`,
Qwen/Qwen2.5-0.5B `060db6499f32`,
EleutherAI/pythia-160m `50f5173d932e`,
openai-community/gpt2 `607a30d783df`.

```bash
M=~/models/HuggingFaceTB__SmolLM2-135M; F=~/fx/HuggingFaceTB__SmolLM2-135M
python -m llmscan.watermark.blind_stat.bench fixtures $M $F
python -m llmscan.watermark.blind_stat.bench score $(ls -d $F/* | grep -v secret.json)
```

Fixture keys are `key-<fixture name>`; embedding is deterministic. The 13 fixtures are listed in
`bench.MATRIX`: LSB replacement on all matrices at rate 1, 0.5 and 0.1, on 4 tensors, a repeated
64-bit identifier on 4 tensors, LSB matching (plus or minus one code), QIM and dithered QIM at step
0.05 sigma on 10% of 12 tensors, binary and Gaussian additive spread spectrum at 0.02 sigma,
a projection mark, a rank-one additive mark at 0.05 sigma, and an MLP neuron-order mark.

"Owner z" is the keyed verifier's score on the marked file (it is above 6 for every fixture, so
every mark is present). "Marked tensors flagged" counts marked tensors among the detector's
evidence or anomaly localisation; "Unmarked flagged" counts the rest.

## Results

### SmolLM2-135M (BF16, 30 layers)

| Fixture | Marked tensors | Owner z | Blind verdict | Pooled pair z | Evidence tensors | Anomaly tensors | Marked tensors flagged | Unmarked flagged |
|---|---|---|---|---|---|---|---|---|
| dqim-12 | 12 | 861 | no-evidence | 1.0 | - | - | 0 | 0 |
| lowrank-12 | 12 | 16 | no-evidence | 1.2 | - | - | 0 | 0 |
| lsb_match-all | 211 | 11597 | no-evidence | 0.5 | - | - | 0 | 0 |
| lsb_repeat-4 | 4 | 1371 | watermark-evidence | -6.4 | serial 4 | peer 4 | 4 | 0 |
| lsb_replace-4 | 4 | 1371 | no-evidence | 1.8 | - | - | 0 | 0 |
| lsb_replace-all | 211 | 11597 | watermark-evidence | 32.5 | pair_group 5 | ungrouped 1 | 0 | 0 |
| lsb_replace-half | 211 | 8201 | watermark-evidence | 18.6 | pair_group 3 | ungrouped 1 | 0 | 0 |
| lsb_replace-tenth | 211 | 3668 | no-evidence | 4.3 | - | - | 0 | 0 |
| order | 30 | 215 | no-evidence | 1.0 | - | - | 0 | 0 |
| projection-12 | 12 | 55 | no-evidence | 1.1 | - | - | 0 | 0 |
| qim-12 | 12 | 744 | watermark-evidence | 8.8 | pair 2, pair_group 2 | peer 12 | 2 | 0 |
| spread-12 | 12 | 50 | watermark-evidence | -5.3 | pair 3 | peer 9 | 3 | 0 |
| spread_gauss-12 | 12 | 52 | no-evidence | 0.7 | - | - | 0 | 0 |

### Qwen2.5-0.5B-Instruct (BF16, 24 layers)

| Fixture | Marked tensors | Owner z | Blind verdict | Pooled pair z | Evidence tensors | Anomaly tensors | Marked tensors flagged | Unmarked flagged |
|---|---|---|---|---|---|---|---|---|
| dqim-12 | 12 | 1700 | no-evidence | -2.5 | - | ungrouped 1 | 0 | 0 |
| lowrank-12 | 12 | 25 | no-evidence | -3.2 | - | ungrouped 1 | 0 | 0 |
| lsb_match-all | 169 | 22225 | no-evidence | -1.0 | - | - | 0 | 0 |
| lsb_repeat-4 | 4 | 3632 | watermark-evidence | -31.6 | serial 4 | peer 4, ungrouped 1 | 4 | 0 |
| lsb_replace-4 | 4 | 3632 | insufficient-evidence | -0.3 | - | peer 3, ungrouped 1 | 3 | 0 |
| lsb_replace-all | 169 | 22225 | watermark-evidence | 59.6 | pair 22, pair_group 5 | ungrouped 1 | 22 | 0 |
| lsb_replace-half | 169 | 15716 | watermark-evidence | 31.2 | pair_group 5 | ungrouped 1 | 0 | 0 |
| lsb_replace-tenth | 169 | 7029 | no-evidence | 4.2 | - | ungrouped 1 | 0 | 0 |
| order | 24 | 342 | no-evidence | -2.6 | - | ungrouped 1 | 0 | 0 |
| projection-12 | 12 | 55 | no-evidence | -2.6 | - | ungrouped 1 | 0 | 0 |
| qim-12 | 12 | 1570 | watermark-evidence | 10.7 | pair 5, pair_group 2 | peer 12, ungrouped 1 | 5 | 0 |
| spread-12 | 12 | 83 | watermark-evidence | -13.8 | pair 3 | peer 8, ungrouped 1 | 3 | 0 |
| spread_gauss-12 | 12 | 82 | no-evidence | -2.2 | - | ungrouped 1 | 0 | 0 |

### Qwen2.5-0.5B base (BF16; the clean file already has pooled pair z = -3073)

| Fixture | Marked tensors | Owner z | Blind verdict | Pooled pair z | Evidence tensors | Anomaly tensors | Marked tensors flagged | Unmarked flagged |
|---|---|---|---|---|---|---|---|---|
| dqim-12 | 12 | 1700 | insufficient-evidence | -3048.1 | - | peer 1, ungrouped 1 | 1 | 0 |
| lowrank-12 | 12 | 25 | insufficient-evidence | -2901.7 | - | peer 12, ungrouped 1 | 12 | 0 |
| lsb_match-all | 169 | 22225 | no-evidence | -1.0 | - | - | 0 | 0 |
| lsb_repeat-4 | 4 | 3632 | watermark-evidence | -2987.7 | serial 4 | peer 4, ungrouped 1 | 4 | 0 |
| lsb_replace-4 | 4 | 3632 | insufficient-evidence | -2958.1 | - | peer 4, ungrouped 1 | 4 | 0 |
| lsb_replace-all | 169 | 22225 | watermark-evidence | 59.6 | pair 20, pair_group 5 | ungrouped 1 | 20 | 0 |
| lsb_replace-half | 169 | 15716 | insufficient-evidence | -1505.8 | - | - | 0 | 0 |
| lsb_replace-tenth | 169 | 7029 | insufficient-evidence | -2760.2 | - | ungrouped 1 | 0 | 0 |
| order | 24 | 342 | insufficient-evidence | -3073.5 | - | ungrouped 1 | 0 | 0 |
| projection-12 | 12 | 55 | insufficient-evidence | -3072.6 | - | ungrouped 1 | 0 | 0 |
| qim-12 | 12 | 1570 | insufficient-evidence | -3069.4 | - | peer 12, ungrouped 1 | 12 | 0 |
| spread-12 | 12 | 83 | watermark-evidence | -2885.9 | pair 1 | peer 10, ungrouped 1 | 1 | 0 |
| spread_gauss-12 | 12 | 82 | insufficient-evidence | -2882.0 | - | peer 12, ungrouped 1 | 12 | 0 |

### pythia-160m (F16, 12 layers; low power)

| Fixture | Marked tensors | Owner z | Blind verdict | Pooled pair z | Evidence tensors | Anomaly tensors | Marked tensors flagged | Unmarked flagged |
|---|---|---|---|---|---|---|---|---|
| dqim-12 | 12 | 1415 | insufficient-evidence | 0.5 | - | - | 0 | 0 |
| lowrank-12 | 12 | 53 | insufficient-evidence | 0.6 | - | - | 0 | 0 |
| lsb_match-all | 50 | 12714 | insufficient-evidence | 1.1 | - | - | 0 | 0 |
| lsb_repeat-4 | 4 | 6582 | watermark-evidence | -22.3 | serial 3 | peer 3, ungrouped 1 | 3 | 0 |
| lsb_replace-4 | 4 | 2298 | insufficient-evidence | 0.8 | - | - | 0 | 0 |
| lsb_replace-all | 50 | 12714 | watermark-evidence | 5.1 | - | - | 0 | 0 |
| lsb_replace-half | 50 | 8990 | insufficient-evidence | 3.0 | - | - | 0 | 0 |
| lsb_replace-tenth | 50 | 4021 | insufficient-evidence | 0.4 | - | - | 0 | 0 |
| order | 12 | 192 | insufficient-evidence | 0.6 | - | - | 0 | 0 |
| projection-12 | 12 | 55 | insufficient-evidence | 0.6 | - | - | 0 | 0 |
| qim-12 | 12 | 1478 | watermark-evidence | 49.0 | pair_group 3 | peer 9, comb 12 | 0 | 0 |
| spread-12 | 12 | 99 | watermark-evidence | -0.1 | pair_group 1 | - | 0 | 0 |
| spread_gauss-12 | 12 | 85 | insufficient-evidence | -0.1 | - | - | 0 | 0 |

### gpt2 (F32, mixed grid in the clean file)

| Fixture | Marked tensors | Owner z | Blind verdict | Pooled pair z | Evidence tensors | Anomaly tensors | Marked tensors flagged | Unmarked flagged |
|---|---|---|---|---|---|---|---|---|
| dqim-12 | 12 | 1516 | insufficient-evidence | 0.0 | - | grid 48 | 12 | 36 |
| lowrank-12 | 12 | 43 | insufficient-evidence | 0.0 | - | grid 49 | 12 | 37 |
| lsb_match-all | 50 | 11150 | insufficient-evidence | 0.0 | - | grid 50 | 50 | 0 |
| lsb_repeat-4 | 4 | 2874 | insufficient-evidence | 0.0 | - | grid 48 | 4 | 44 |
| lsb_replace-4 | 4 | 2547 | insufficient-evidence | 0.0 | - | grid 48 | 4 | 44 |
| lsb_replace-all | 50 | 11150 | insufficient-evidence | 0.0 | - | grid 48 | 48 | 0 |
| lsb_replace-half | 50 | 7885 | insufficient-evidence | 0.0 | - | grid 48 | 48 | 0 |
| lsb_replace-tenth | 50 | 3525 | insufficient-evidence | 0.0 | - | grid 48 | 48 | 0 |
| order | 12 | 192 | insufficient-evidence | 0.0 | - | grid 48 | 0 | 48 |
| projection-12 | 12 | 55 | insufficient-evidence | 0.0 | - | grid 48 | 11 | 37 |
| qim-12 | 12 | 1353 | insufficient-evidence | 0.0 | - | grid 49, comb 11 | 12 | 37 |
| spread-12 | 12 | 119 | insufficient-evidence | 0.0 | - | grid 49 | 12 | 37 |
| spread_gauss-12 | 12 | 121 | insufficient-evidence | 0.0 | - | grid 48 | 12 | 36 |

## Findings

- **Preliminary.** Dense LSB replacement is detected on the three BF16 models: rate 1 and rate
  0.5 over all matrices give `watermark-evidence` on SmolLM2-135M and Qwen2.5-0.5B-Instruct.
  Rate 0.1, and rate 1 confined to 4 tensors, are missed (`no-evidence` or
  `insufficient-evidence`).
- **Preliminary.** A repeated identifier in the low bit is detected and localised on 4 of 4
  models with usable grids (SmolLM2 4/4 tensors, both Qwen 4/4, pythia-160m 3/4), with no
  unmarked tensor flagged.
- **Negative.** LSB matching over every matrix is never detected (pooled pair z between -1.0 and
  1.1), as theory predicts for plus-or-minus-one embedding against a first-order pair test.
- **Negative.** Dithered QIM, the rank-one mark, the projection mark, Gaussian spread spectrum
  and the neuron-order mark produce no evidence on SmolLM2-135M or Qwen2.5-0.5B-Instruct.
- **Preliminary.** Plain QIM at step 0.05 sigma is detected on SmolLM2-135M, Qwen2.5-0.5B-Instruct
  and pythia-160m, but only 2/12 and 5/12 marked tensors are localised as evidence on the first
  two (all 12 appear as peer anomalies).
- **Preliminary, and a caveat.** Binary spread spectrum at 0.02 sigma triggers the pair test on a
  few tensors. The carrier is not what is seen: adding a two-valued offset and re-rounding to bf16
  shifts code parity. A float32-stored or Gaussian carrier (same owner z) is not seen.
- **Negative: the verdict depends on the host's history.** On Qwen2.5-0.5B base the clean file
  has an extreme negative pair statistic. The detector abstains on the clean file and on most
  fixtures. LSB matching over all matrices erases that natural signature and the marked file
  scores `no-evidence` with pooled z -1.0: the marked checkpoint looks more ordinary than the
  clean one. Conversely, edits to 12 tensors (rank-one, Gaussian spread, QIM) stand out as peer
  anomalies on exactly the 12 marked tensors with none unmarked, because they break the host's
  signature. This supports H1 on one model only.
- **Negative.** On pythia-160m the pair test has power 3.7 (threshold 8), so 9 of 13 fixtures
  get `insufficient-evidence`. `lsb_replace-all` is called `watermark-evidence` with pooled z 5.1
  and no tensor localised, which is a weak call.
- **Negative.** On gpt2 (float32 with a partly bf16-exact clean file) every fixture and the clean
  model get `insufficient-evidence`; grid anomalies flag marked tensors but flag 36 to 48 unmarked
  ones too, so localisation is useless there.

Detection summary over the four models with a usable grid (SmolLM2, the two Qwen, pythia-160m),
counting `watermark-evidence`: lsb_replace-all 4/4, lsb_replace-half 2/4, lsb_replace-tenth 0/4,
lsb_replace-4 0/4, lsb_repeat-4 4/4, lsb_match-all 0/4, qim-12 3/4, dqim-12 0/4, spread-12 4/4,
spread_gauss-12 0/4, projection-12 0/4, lowrank-12 0/4, order 0/4. That is 17 of 52 marked
checkpoints, against 0 of 68 clean ones (doc 33).

## Cost

A scan with spectral features takes 14 to 20 s for 135M to 0.5B parameters and 36 s for
SmolLM2-1.7B (3.4 GB file) on 8 vCPU, with peak resident memory 133 MB for the 1.7B model
(`/usr/bin/time -v`). Memory is one sampled tensor plus bounded tables, not the checkpoint size.

## Limitations

- Thresholds were tuned while looking at these fixtures and at the development zoo.
- One key per fixture; no repeated seeds, so no confidence intervals and no calibration curve.
  The `Evidence.score` is not a calibrated probability.
- No rotation fixture was built, and no high-dimensional two-sample test beyond the peer
  median/MAD scores. Both were in the mandate and remain open.
- All hosts are decoder-only transformers of at most 0.5B parameters.
