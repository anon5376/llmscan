# Index

| File | Question | Status |
|---|---|---|
| [20](20-single-checkpoint-formalization.md) | What is blind single-checkpoint detection, formally, and which symmetries apply? | Preliminary (definitions, proofs) |
| [21](21-detection-impossibility.md) | When can no blind detector work? | Established bounds applied; Preliminary corollaries |
| [22](22-detection-identifiability.md) | Which properties make a mark detectable from one checkpoint? | Preliminary |
| [23](23-removal-bounds.md) | What can blind removal achieve, at what capability cost? | Preliminary |
| [24](24-falsifiable-predictions.md) | Predictions P1-P18, registered before the experiments | Registered |
| [25](25-numerical-checks.md) | Did P1-P12 hold on SmolLM2-135M, Qwen2.5-0.5B, Pythia-70M? | Preliminary; P1, P4a, P5, P8 Negative |
| [26](26-independent-review.md) | Which statements in 20-23 survive an adversarial review? | Review: 3 wrong as used, 1 not proved, corrections applied |
| [27](27-red-team.md) | Do blind detectors beat the claimed limits on real stored weights? | Preliminary; P1 and P2 Negative on stored 16-bit weights, P5 confirmed |
| [28](28-held-out-replication.md) | Do predictions P1-P12 hold on five held-out models and GGUF builds? | Preliminary; P4a, P5, P8 Negative; P10 Negative on pythia-160m; several checks pass by construction |
| [30-blind-stat-hypotheses.md](30-blind-stat-hypotheses.md) | Blind single-checkpoint statistics: hypotheses written before code | Pre-registered |
| [31-blind-stat-limits.md](31-blind-stat-limits.md) | When is blind detection or removal identifiable at all? | Theory plus preliminary checks |
| [32-blind-stat-detection.md](32-blind-stat-detection.md) | Which own fixtures does the detector find and localise? | Preliminary: 17 of 52 marked checkpoints, 5 of 13 families |
| [33-blind-stat-clean-zoo.md](33-blind-stat-clean-zoo.md) | False positives on clean public checkpoints | Preliminary: 0 of 68 flagged in the authors' zoo, 37 abstentions; Negative on new data: 3 of 28 further public models and quantised, pruned and sanitised clean copies are flagged (addendum) |
| [34-blind-stat-removal.md](34-blind-stat-removal.md) | Blind sanitising judged by the owner's verifier | Preliminary: fragile marks removed, robust marks survive |
| [35-blind-stat-status.md](35-blind-stat-status.md) | Hypotheses scored; what is not done | Interim, no sealed evaluation yet |
| [05-integrity-evaluation.md](05-integrity-evaluation.md) | How often do the integrity checks fire on unmodified models, and what do they miss? | Preliminary |
| `10-watermark-literature.md` | What does the primary literature establish about weight watermarking, removal, steganalysis and testing? | Review; six papers read in full |
| `11-baseline-scheme-reproductions.md` | Do published weight-watermarking claims hold on a small real LLM? | Preliminary; predictions registered before runs |
| `12-gap-analysis.md` | Which problems are unresolved for the theory and original-research teams? | Open problems G1-G14 |
| [40](40-blind-func-hypotheses.md) | Structural and functional blind tests: hypotheses written before code | Pre-registered |
| [40-blind-round-1](40-blind-round-1.md) | How do the frozen blind detectors and removers score on sealed, held-out checkpoints? | Negative; Preliminary (n = 28) |
| [41](41-blind-func-results.md) | Do the gauge, unreachable-row and attractor tests find own fixtures, and what do they flag on clean models? | Preliminary; gauge v1 and attractor v1 Negative on first held-out sets |
| [42](42-blind-func-limits.md) | What can the structural tests not see? | Theory, Preliminary |
| [50](50-blind-removal.md) | Which blind transformations remove which own fixtures, at what cost? | Preliminary (labels downgraded by file 90) |
| [60](60-preregistration-team-c.md) | Hypotheses H1-H11 for non-weight channels, unit order, collusion, amplitude | Pre-registered |
| [61](61-non-weight-identifier-channels.md) | Where can an identifier sit outside the weight values? | Preliminary |
| [62](62-hidden-unit-order-channel.md) | Can hidden-unit order carry an identifier, and can it be removed? | Preliminary, one model |
| [63](63-collusion.md) | What can holders of several fingerprinted copies localize, infer and remove? | Preliminary (own fixtures) |
| [64](64-amplitude-and-precision-floor.md) | How small can a weight-space fingerprint be in a bf16 checkpoint? | Preliminary, one model |
| [g1](g1-directional-ablation.md) | Directional ablation with a searched kernel | Preliminary, one model |
| [90](90-scientific-review.md) | Independent scientific review: which claims survive reproduction, proof checking and attacks? | Review; corrections applied to files 21-23, 25, 31-35, 42, 50; checked against blind round 1 |
