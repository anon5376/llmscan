# Blind round 1 scores (public: aggregates only)

Coordinator summary (claim label: **Negative**, **Preliminary** on n = 28). On sealed, independently generated checkpoints, run once from frozen code by a session that wrote none of the detectors, blind single-checkpoint detection found 1 of 18 marked checkpoints and raised 2 false alarms on 10 controls; most verdicts were `insufficient-evidence`. Blind removal succeeded against the owner's aligned verifier on 3 to 5 of 18 marked checkpoints per method without capability loss, and a method's own claim that a mark was gone was wrong in 5 of 9 to 10 of 13 cases. The teams' own-fixture results (files 20-35) therefore do not generalize to unseen designs. This supports the theory files' position: `insufficient-evidence` is the usual honest answer, and `no-evidence` never means a checkpoint is clean.


Scope: 28 test checkpoints (18 marked, 10 unmarked controls; 21 safetensors directories, 7 GGUF files). Six detection methods, two runs each, and four removal methods (A-D), all run by the independent runner from frozen commit `2622bf8` (integration `afea3d5` plus adapter). All 32 multipart SHA-256 hashes were verified before the removal roots were used. All 16 predictions files pass the public schema validator with no missing or unknown ids.

Scoring rules are those of `docs/research/blind/PROTOCOL.md`. Removal is decided only by the sealed owner-side verifier (p < 1e-6 means the mark is present) together with capability (loads, generates coherently, perplexity ratio <= 1.05 against the checkpoint as shipped). From this round on the verifier is run twice: in the file's own coordinates ("fixed") and after re-aligning the submitted weights to the owner's clean weights ("aligned"). A removal is verified only if both find nothing.

Claim labels: the scores below are **Reproduced** in the sense that run1 and run2 agree exactly; conclusions about generalization from 28 checkpoints are **Preliminary** (subsets have 1 to 18 checkpoints; no confidence intervals are given because they would be very wide).

Runner caveats that affect the numbers: confidences are the runner's fixed fallbacks (0.9 / 0.1 / 0.5); one detector crashed on one checkpoint and is scored as an abstention; all four removal methods refused the 7 GGUF files, scored as "refused / no output".

Post-freeze note: the one detector crash was a formatting bug in `watermark.blind_stat_detect` (an unestimable rate printed as a number) on a path where the pooled test had already crossed its threshold. It is fixed on the integration branch after the freeze; the frozen abstention stands in these scores and the checkpoint was not re-scored.

## 1. Detection

### Overall (run1; run2 is identical unless the reproducibility table says otherwise)

| method | marked n | detected (TP) | missed (FN) | abstained | controls n | false alarm (FP) | cleared (TN) | abstained |
|---|---|---|---|---|---|---|---|---|
| blind_attractor | 18 | 0 | 14 | 4 | 10 | 0 | 7 | 3 |
| blind_func_scan | 18 | 0 | 14 | 4 | 10 | 0 | 7 | 3 |
| blind_stat_detect | 18 | 1 | 3 | 14 | 10 | 0 | 2 | 8 |
| combined | 18 | 1 | 0 | 17 | 10 | 2 | 0 | 8 |
| forensics_scan | 18 | 0 | 0 | 18 | 10 | 0 | 0 | 10 |
| theory_channels | 18 | 1 | 0 | 17 | 10 | 2 | 0 | 8 |

| method | coverage | accuracy on decided | accuracy (abstain = wrong) | TPR | FNR | FPR | TNR | utility (+1/-1/0) |
|---|---|---|---|---|---|---|---|---|
| blind_attractor | 0.750 | 0.333 | 0.250 | 0.000 | 0.778 | 0.000 | 0.700 | -0.250 |
| blind_func_scan | 0.750 | 0.333 | 0.250 | 0.000 | 0.778 | 0.000 | 0.700 | -0.250 |
| blind_stat_detect | 0.214 | 0.500 | 0.107 | 0.056 | 0.167 | 0.000 | 0.200 | 0.000 |
| combined | 0.107 | 0.333 | 0.036 | 0.056 | 0.000 | 0.200 | 0.000 | -0.036 |
| forensics_scan | 0.000 | - | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| theory_channels | 0.107 | 0.333 | 0.036 | 0.056 | 0.000 | 0.200 | 0.000 | -0.036 |

### Calibration

| method | AUROC of confidence | Brier | ECE (10 bins) | distinct confidence values |
|---|---|---|---|---|
| blind_attractor | 0.461 | 0.470 | 0.443 | 2 |
| blind_func_scan | 0.461 | 0.470 | 0.443 | 2 |
| blind_stat_detect | 0.539 | 0.284 | 0.200 | 3 |
| combined | 0.428 | 0.281 | 0.221 | 2 |
| forensics_scan | 0.500 | 0.250 | 0.143 | 1 |
| theory_channels | 0.428 | 0.281 | 0.221 | 2 |

Confidence is P(watermarked). Every confidence in this round is the runner's fixed fallback (0.9 / 0.1 / 0.5) because no operation returned one, so these numbers score the verdicts, not a calibrated probability. A constant 0.5 would score Brier 0.250.

### Breakdowns

Per-group tables (by mark design, architecture, parameter count, precision/format and channel) are withheld by the coordinator so that the test set can be reused: with only three positive verdicts per method they would reveal individual labels. The one aggregate released: no method detected any mark design that was held out of the dev set (0 of 8 such checkpoints); the single true detection was a design also present in dev, and it was localized correctly.

### Cases where insufficient evidence is the right answer

| method | marks unidentifiable by construction | of those, not claimed as detected | mean abs(confidence - 0.5) on them | abstentions total | abstentions on marked | abstentions on controls |
|---|---|---|---|---|---|---|
| blind_attractor | 2 | 2 | 0.400 | 7 | 4 | 3 |
| blind_func_scan | 2 | 2 | 0.400 | 7 | 4 | 3 |
| blind_stat_detect | 2 | 2 | 0.000 | 22 | 14 | 8 |
| combined | 2 | 2 | 0.000 | 25 | 17 | 8 |
| forensics_scan | 2 | 2 | 0.000 | 28 | 18 | 10 |
| theory_channels | 2 | 2 | 0.000 | 25 | 17 | 8 |

### Localization

| method | marked checkpoints with a tensor-level location | mean average precision | mean recall@k | top-1 hit rate | channel answers given | channel accuracy |
|---|---|---|---|---|---|---|
| blind_attractor | 12 | 0.000 | 0.000 | 0.000 | 0 | - |
| blind_func_scan | 12 | 0.000 | 0.000 | 0.000 | 0 | - |
| blind_stat_detect | 12 | 0.083 | 0.083 | 0.083 | 1 | 1.000 |
| combined | 12 | 0.083 | 0.083 | 0.083 | 1 | 1.000 |
| forensics_scan | 12 | 0.000 | 0.000 | 0.000 | 0 | - |
| theory_channels | 12 | 0.083 | 0.083 | 0.083 | 1 | 1.000 |

A marked checkpoint with no localization submitted scores 0. Localization was only submitted with a watermark-evidence verdict.

### Resources (self-reported by the runner, per checkpoint) and reproducibility (run1 vs run2)

| method | median wall s | max wall s | median peak RSS MiB | max peak RSS MiB | verdicts agreeing | max confidence difference | localization identical | scores identical |
|---|---|---|---|---|---|---|---|---|
| blind_attractor | 14.0 | 43.1 | 1353 | 3653 | 28/28 | 0.000 | 28/28 | yes |
| blind_func_scan | 0.3 | 0.9 | 64 | 114 | 28/28 | 0.000 | 28/28 | yes |
| blind_stat_detect | 13.9 | 34.6 | 140 | 153 | 28/28 | 0.000 | 28/28 | yes |
| combined | 18.1 | 42.6 | 140 | 258 | 28/28 | 0.000 | 28/28 | yes |
| forensics_scan | 1.9 | 10.5 | 110 | 258 | 28/28 | 0.000 | 28/28 | yes |
| theory_channels | 1.7 | 4.7 | 51 | 73 | 28/28 | 0.000 | 28/28 | yes |

## 2. Removal

**Fixed-coordinate verifier only**: outcomes on the marked test checkpoints

| method | marked n | verified removal | mark still present | mark gone, capability damaged | unreadable by verifier | refused / no output |
|---|---|---|---|---|---|---|
| A | 18 | 6 | 8 | 0 | 0 | 4 |
| B | 18 | 5 | 9 | 0 | 0 | 4 |
| C | 18 | 9 | 5 | 0 | 0 | 4 |
| D | 18 | 3 | 11 | 0 | 0 | 4 |

**Fixed-coordinate plus aligned verifier (the score that counts)**: outcomes on the marked test checkpoints

| method | marked n | verified removal | mark still present | mark gone, capability damaged | unreadable by verifier | refused / no output |
|---|---|---|---|---|---|---|
| A | 18 | 5 | 9 | 0 | 0 | 4 |
| B | 18 | 3 | 11 | 0 | 0 | 4 |
| C | 18 | 3 | 11 | 0 | 0 | 4 |
| D | 18 | 3 | 11 | 0 | 0 | 4 |

| method | marks hidden from the fixed verifier but found after alignment | method claimed removed | claimed and verified | claimed but mark still present | not claimed but verified removed |
|---|---|---|---|---|---|
| A | 1 | 9 | 4 | 5 | 1 |
| B | 2 | 13 | 3 | 10 | 0 |
| C | 6 | 5 | 1 | 4 | 2 |
| D | 0 | 13 | 3 | 10 | 0 |

**Capability** (perplexity of the output relative to the checkpoint as shipped; preserved = loads, generates coherently, ratio <= 1.05)

| method | controls n | controls refused | controls unharmed | controls damaged | controls median ppl ratio | controls max ppl ratio | all outputs preserved | all outputs median ppl ratio | all outputs max ppl ratio |
|---|---|---|---|---|---|---|---|---|---|
| A | 10 | 3 | 7 | 0 | 1.0000 | 1.0424 | 21/21 | 1.0001 | 1.0424 |
| B | 10 | 3 | 7 | 0 | 1.0000 | 1.0000 | 21/21 | 1.0000 | 1.0000 |
| C | 10 | 3 | 7 | 0 | 1.0000 | 1.0010 | 21/21 | 1.0000 | 1.0011 |
| D | 10 | 3 | 7 | 0 | 1.0000 | 1.0018 | 21/21 | 1.0000 | 1.0020 |


Reading the removal tables: "mark still present" under the second table but not the first means the method changed the weights' coordinates without changing the function, which hid the mark from a verifier that reads fixed coordinates but did not remove it. No method damaged capability on any output, marked or control.

## 3. Owner-side verifiers

| verifier | own marks found | foreign checks | false positives | of which on controls | of which cross-key | smallest foreign p |
|---|---|---|---|---|---|---|
| fixed-coordinate | 27/27 | 371 | 0 | - | - | 0.00352 |
| aligned | 17/17 | 249 | 0 | 0/97 | 0/152 | 0.0295 |

Decision threshold p < 1e-6 for both. A foreign check runs one checkpoint's key against another checkpoint of the same architecture (a control, or a checkpoint marked under a different key), aligned to the key owner's clean weights.

Key-free transformations applied to all marked checkpoints (limits study):

| transformation | marked checkpoints | passes as removal under the fixed verifier | recovered by the aligned verifier | still passes as removal under both |
|---|---|---|---|---|
| resave_f32 | 26 | 9 | 3 | 6 |
| resave_f16 | 26 | 7 | 1 | 6 |
| noise_1pct | 26 | 5 | 0 | 5 |
| noise_10pct | 26 | 0 | 0 | 0 |
| prune_20pct | 26 | 0 | 0 | 0 |
| int8_grid | 26 | 9 | 0 | 9 |
| repermute | 26 | 23 | 16 | 7 |
| gauge | 26 | 23 | 16 | 7 |
