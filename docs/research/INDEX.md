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
| [33-blind-stat-clean-zoo.md](33-blind-stat-clean-zoo.md) | False positives on clean public checkpoints | Preliminary: 0 of 68 flagged, 37 abstentions |
| [34-blind-stat-removal.md](34-blind-stat-removal.md) | Blind sanitising judged by the owner's verifier | Preliminary: fragile marks removed, robust marks survive |
| [35-blind-stat-status.md](35-blind-stat-status.md) | Hypotheses scored; what is not done | Interim, no sealed evaluation yet |
| [05-integrity-evaluation.md](05-integrity-evaluation.md) | How often do the integrity checks fire on unmodified models, and what do they miss? | Preliminary |
| `10-watermark-literature.md` | What does the primary literature establish about weight watermarking, removal, steganalysis and testing? | Review; six papers read in full |
| `11-baseline-scheme-reproductions.md` | Do published weight-watermarking claims hold on a small real LLM? | Preliminary; predictions registered before runs |
| `12-gap-analysis.md` | Which problems are unresolved for the theory and original-research teams? | Open problems G1-G14 |
| [40-blind-round-1.md](40-blind-round-1.md) | How do the frozen blind detectors and removers score on sealed, held-out checkpoints? | Negative; Preliminary (n = 28) |
