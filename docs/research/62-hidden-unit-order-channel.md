# 62. The order of MLP hidden units as an identifier channel, and removing it by sorting

Status: Preliminary (one author session; not yet reproduced by another session).
Pre-registration: H4 in [60](60-preregistration-team-c.md). Code:
`src/llmscan/watermark/forensics/symmetry.py`, ops `watermark.forensics.permute_units` and
`watermark.forensics.canonical_units`.

## Question

Can a distributor hide a per-download identifier in a checkpoint without changing a single
weight value's distribution, by relabelling hidden units? Can a recipient remove it without a
reference copy and without knowing it is there?

## Background

- **Established**: permuting the hidden units of a layer (rows of the input map with the
  matching columns of the output map) leaves a feed-forward network's function unchanged
  (Hecht-Nielsen, "On the algebraic structure of feedforward network weight spaces", 1990).
- **Established**: the same symmetry is used to align independently trained networks (Ainsworth,
  Hayase and Srinivasa, "Git Re-Basin", ICLR 2023; Entezari et al., ICLR 2022).
- **Established**: function-preserving transformations (permutation, scaling, rotation) are a
  known *attack* on white-box weight watermarks, because they move the marked weights
  (Lukas et al., "SoK: How Robust is Image Classification Deep Neural Network Watermarking?",
  IEEE S&P 2022; Yan, Pan, Zhang and Yang, "Rethinking White-Box Watermarks on Deep Learning
  Models under Neural Structural Obfuscation", USENIX Security 2023).
- **Speculation**: we did not find a paper that uses the unit order itself as the payload of a
  per-recipient fingerprint for language models, or that evaluates sorting as its removal. We
  searched from memory of the watermarking surveys only; treat novelty as unverified.

## Reasoning

A SwiGLU block computes `down(act(gate x) * up x)`. For a permutation P of the H hidden units,
replacing `gate, up` by `P gate, P up` and `down` by `down P^T` gives the same function; only the
order of the H-term sum inside `down` changes, so outputs differ by floating-point rounding. A
block holds log2(H!) bits. Every tensor keeps the same multiset of rows, so norms, spectra,
histograms and any other permutation-invariant statistic of a single copy are unchanged. A
single-copy detector must therefore rely on the order not being "what training produces", and
training with i.i.d. initialisation has no preferred order.

Removal does not need detection: any rule that orders units by their own values maps every
relabelled copy to the same representative. We sort by a 128-bit BLAKE2b digest of each unit's
row in the first input matrix (`up_proj` or `dense_h_to_4h`), as stored.

## Hypotheses (from file 60, H4)

(a) permutations change logits only by summation-order noise, max |dlogit| < 1e-3;
(b) capacity at least log2(H!) bits per block; (e) a canonical representative removes the
payload without a reference or key. Parts on sign flips, on single-copy undetectability (c) and
on power-of-two rescaling (d) were **not tested**; see Limitations.

## Commands

Model `HuggingFaceTB/SmolLM2-135M` revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` (bf16,
30 blocks, H = 1536). CPU, torch 2.15.0+cpu, transformers 5.27.0. `S` is the snapshot directory.

    llmscan run watermark.forensics.permute_units model=$S out=sy_a identifier=alice verify=yes
    llmscan run watermark.forensics.permute_units model=$S out=sy_b identifier=bob verify=no
    llmscan run watermark.forensics.canonical_units model=sy_a out=sy_ca verify=no
    llmscan run watermark.forensics.canonical_units model=sy_b out=sy_cb verify=no
    llmscan run watermark.forensics.canonical_units model=$S out=sy_c0 verify=yes
    sha256sum sy_ca/model.safetensors sy_cb/model.safetensors sy_c0/model.safetensors
    llmscan run watermark.collusion.localize 'models=["sy_a","sy_b"]'
    llmscan run watermark.forensics.scan model=sy_a

## Results

| Measurement | Value | Label |
|---|---|---|
| Tensors rewritten by `permute_units` | 90 (3 per block, 30 blocks) | Preliminary |
| Capacity reported | 421,474 bits (30 x log2(1536!)) | Preliminary |
| Marked vs original: max abs logit difference over the probe prompts | 2.25e-4 | Preliminary |
| Marked vs original: token ids, rendered chat prompt, 16-token greedy continuation | all equal | Preliminary |
| Canonical vs original: max abs logit difference | 1.75e-4 | Preliminary |
| SHA-256 of canonical(alice), canonical(bob), canonical(original) | identical (`80e923ad...`) | Preliminary |
| `collusion.localize` on alice and bob | 90 tensors differ; all 90 reported as row or column permutations | Preliminary |

- **Preliminary**: H4(a), H4(b) and H4(e) hold on this model. Predictions were written before
  the run.
- **Preliminary**: the single-copy scanner does not report this channel as anomalous. The one
  anomalous finding on `sy_a` is unrelated to unit order. This is the expected weakness, not a
  measured undetectability result: no detector for unit order was built.
- **Negative**: outputs are not bit-identical after relabelling (2e-4 logit differences), so the
  "bit-identical logits" proof used for serialization channels in file 61 is not available here.
  The proof offered is byte equality of the canonical forms plus the measured logit difference.

## Limitations

- One model, one architecture family exercised end to end. GPT-NeoX names are supported by the
  code but only in unit tests on synthetic weights.
- Attention symmetries (head permutation, per-head invertible maps between query and key, and
  between value and output), residual-stream rotations, and RMSNorm scale exchanges are not
  canonicalized. Each is a further channel a distributor could use; sorting MLP units does not
  remove them.
- Sign flips of (`up` row, `down` column) and power-of-two rescaling (H4 a, d) are not
  implemented.
- If two units have byte-identical input rows the sort order between them is by index, which
  leaves at most log2(k!) bits for k identical units. Not observed on the test model.
- A distributor can combine unit order with a value-level mark so that canonical order does not
  restore equality between copies; then the collusion methods in file 63 apply after sorting.
- The digest is of stored bytes. A value-level perturbation of `up_proj` changes the canonical
  order, so canonical forms of two *value*-marked copies are not aligned with each other.
  Aligning by matching (as `collusion.localize` does for exact permutations) is needed first.

## Open problems

- A single-copy test for "this order is not the trainer's order". Candidate: correlation between
  unit index and statistics that training leaves index-dependent (none known for i.i.d. init;
  structured initialisations or pruning would create one).
- Canonical forms for the attention and residual symmetries, with an exactness bound.
