# 35. Blind statistical approach: hypotheses scored, open problems

Status: interim. Sealed blind round 1 has been scored since this file was written ([40-blind-round-1](40-blind-round-1.md)): the
statistical detector found 1 of 18 marked checkpoints and none of the 8 with a held-out mark
design, abstained on 14 marked and 8 of 10 control checkpoints, and raised no false alarm on the
10 controls. The fixture-based outcomes below (H1 to H8) are results on the authors' own
development marks and are not confirmed on unseen designs.

## Hypotheses of doc 30 against the evidence of docs 32 to 34

| Hypothesis | Outcome | Evidence |
|---|---|---|
| H1 rounding-grid provenance localises post-hoc edits | Supported on one host, useless on another | Qwen2.5-0.5B base: 12/12 marked tensors flagged, 0 unmarked, for three families. gpt2: 36 to 48 unmarked tensors flagged. On hosts with an ordinary bf16 grid, marks written in bf16 leave no grid trace. |
| H2 pair structure is visible at low precision only | Supported | LSB replacement detected in BF16 at rate >= 0.5; float32 hosts give `insufficient-evidence`. |
| H3 histogram periodicity reveals QIM | Partly | Plain QIM detected on 3 of 4 hosts, mostly through the pair test rather than the comb; dithered QIM never. |
| H4 peers bound a layer's noise floor | Weak, as predicted | Peer scores localise repeated identifiers and QIM; they miss rank-one and spread marks on ordinary hosts. |
| H5 rotations visible, permutations invisible | Half tested | Neuron-order mark invisible on all hosts. No rotation fixture was built. |
| H6 sub-noise spread spectrum is neither detectable nor removable blind | Supported | Gaussian carrier: 0/4 detected, survives every sanitiser. The binary carrier was detected through a rounding side effect, not the carrier. |
| H7 removal without detection for fragile marks | Supported | One-bit randomisation removes all LSB marks; permutation removes the order mark. |
| H8 calibration and abstention | Not met | 0 false `watermark-evidence` on 68 clean models, but 37 abstentions, and no calibration curve. Independent review (file 90 §5, doc 33 addendum): 3 of 28 further public checkpoints are called `watermark-evidence`, and so is unmarked SmolLM2-135M after integer quantisation, 30% pruning or this module's sanitiser. |

All rows are **Preliminary**: one team, in-sample thresholds, one key per fixture.

## What was asked for and is not done

- Sealed blind evaluation with held-out families, architectures and precisions. Detector code is
  frozen at commit `8bdafdc` for that purpose; no blind checkpoint has been received.
- A rotation (orthogonal reparameterisation) fixture.
- A high-dimensional two-sample test within one checkpoint beyond per-statistic peer median/MAD
  scores (for example a classifier two-sample test between layer halves).
- Confidence calibration, and repeated keys or seeds for error bars.
- Capability measurement beyond NLL on one passage, and removal on more than one host.
- Integer-quantised formats (GGUF Q8/Q4, GPTQ).
- Independent reproduction by another session; nothing here is labelled Original.

## Strongest supported conclusions

1. A blind single-checkpoint statistical detector found 17 of 52 development marks and no mark in
   8 of 13 families, while abstaining on about half of clean public models (doc 32, doc 33).
   On checkpoints outside its development set it also gives false `watermark-evidence`
   (3 of 28 public models; quantised, pruned and sanitised copies of a clean model: doc 33
   addendum). A `watermark-evidence` verdict means the low bits are not what plain rounding of
   smoothly distributed weights leaves, not that a watermark is present.
2. What it finds are processing traces in the low bits of 16-bit floats. Any embedder that writes
   in float32, dithers, uses plus-or-minus-one changes, or re-rounds the way the host was rounded
   is missed (doc 31 gives the argument; doc 32 the measurements).
3. Cheap blind sanitising removes fragile marks without detecting them and leaves robust keyed
   marks intact (own fixtures; in sealed round 1 the default sanitiser removed 5 of 18 marks); the blind party cannot verify either outcome (doc 34). The sanitised file is itself
   called `watermark-evidence` by the detector (doc 33 addendum), so the detector cannot be used
   to check that sanitising worked.
