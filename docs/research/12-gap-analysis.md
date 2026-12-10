# 12. What is unresolved about per-recipient identifiers in LLM weights?

Status: open list for the theory and original-research teams. Sources are in
[10](10-watermark-literature.md); measurements in [11](11-baseline-scheme-reproductions.md).

## Question

Which problems does the published literature leave open that decide whether an embedded
per-recipient identifier can be detected without the key, and removed at low capability cost?

Each gap states what is known, what is missing, and one concrete experiment. Labels follow
`README.md`. Nothing here is a result unless it cites file 11.

## A. Threat model gaps

**G1. Per-recipient marking is not the setting any reviewed scheme was evaluated in.**
- **Established**: Uchida, DeepSigns, RIGA, greedy residuals and EmMark evaluate one owner mark
  per model. Only Fernandez et al. frame the payload as a user ID, and Nasery et al. study many
  fingerprints in one model, not one of many per copy.
- Missing: false-accusation rate when a verifier tests one leaked copy against \(n = 10^4\) to
  \(10^6\) recipient keys; payload length needed after Bonferroni correction; cost of embedding
  per download (training-based schemes cost minutes to hours per copy, direct schemes seconds).
- **Reproduced** (file 11, R11): direct embedding of the three numpy schemes takes 2 to 40
  seconds on CPU for a 135M model, so per-download marking is cheap for direct schemes.
- Experiment: embed \(n\) different keys in copies of one base, run each verifier across all
  keys, and report the empirical maximum match rate of wrong keys against the binomial bound.

**G2. Collusion is unevaluated for weights.**
- **Established**: Boneh-Shaw and Tardos codes bound what \(c\) colluders can do when they can
  only see positions where their copies differ (the marking assumption).
- Missing: weights break the marking assumption in both directions. Colluders can average
  (not just pick per position), and the diff of two copies localizes every scheme in this
  repository exactly. No reviewed paper measures bit error under averaging of \(c\) marked copies.
- **Speculation**: averaging \(c\) copies of an additive scheme divides each mark's margin by
  \(c\), so for the projection scheme the verifier still succeeds for small \(c\) (file 11, R7
  shows survival at \(c = 2\) with the clean base) and all colluders are identified, while for
  \(\pm 1\) integer marks and permutations averaging destroys the mark or the model.
- Experiment: `scheme_attack kind=merge` over 2 to 8 copies marked with different keys; per-key
  match rate and PPL.

**G3. The distributor's capabilities are unspecified.**
- A distributor who marks at download time cannot retrain; one who controls the training run
  can entangle the mark with the task (Jia et al., arXiv:2002.12200, **[abstract]**).
- Missing: a taxonomy that the blind evaluation can hold fixed: {post-hoc direct edit,
  post-hoc short fine-tune, train-time} x {blind verifier, verifier holds original}.
  File 11 covers post-hoc direct edit for four schemes and short fine-tune for three.

## B. Detection without the key

**G4. No cover model for LLM weights.**
- **Established**: steganalysis power is bounded by how well the cover distribution is known
  (Cachin; Ker's square-root law). Trained weights are heavy-tailed and structured (Martin and
  Mahoney), so i.i.d. or Marchenko-Pastur nulls are wrong.
- Missing: an empirical null. Candidates: (a) the same statistic on sibling layers of the same
  checkpoint; (b) the same statistic on independent fine-tunes of the same base; (c) the base
  itself when public. Each gives a different detector and a different false-positive story.
- **Preliminary** (file 11, R10): the sibling-layer null (a) flags the direct Uchida and greedy
  marks through the energy of the column-mean vector, and does not flag them through the
  standard deviation. One model, one key, one layer.
- Experiment: ROC of each statistic under nulls (a)-(c) over at least 20 keys, 3 target layers
  and 2 architectures, with fine-tuned-but-unmarked models as negatives.

**G5. Reference-free detection of sparse integer marks.**
- **Established**: Higher Criticism reaches the detection boundary for sparse Gaussian mixtures
  when the null is known.
- Missing: EmMark changes about 300 weights per matrix by one quantization level. Without the
  original, the question is whether rounding residuals of a requantized model deviate from the
  quantizer's fixed points. For round-to-nearest they do (a marked weight is not the nearest
  level of any float source only if the source is known), for GPTQ/AWQ they do not.
- **Speculation**: without the float source or the quantizer's calibration data, a \(\pm 1\)
  mark at EmMark's density is information-theoretically hidden in a data-aware quantized model.
- Experiment: quantize with RTN, GPTQ and AWQ, mark with `emmark`, and test whether dequantized
  residual statistics separate marked from unmarked at 300, 3 000 and 30 000 edits per matrix.

**G6. Function-preserving marks have no statistical footprint; the only test is canonicalization.**
- **Established**: a permutation or rotation leaves the weight multiset and all spectra
  unchanged (Fernandez et al.).
- Missing: a canonical form of a transformer under its symmetry group (neuron and head
  permutations, norm scalings, QK rotations, residual-stream rotations where norms allow), so
  that two copies can be compared, and so that a recipient can re-canonicalize to erase the
  mark. Sorting neurons by a keyless statistic is a canonical form for permutations; none is
  published for the rotation subgroup.
- **Reproduced** (file 11, R8): one random FFN permutation erases the `invariants` payload at zero
  PPL cost, and the same holds for a verifier that does not re-align.
- Experiment: implement canonicalization per symmetry subgroup; measure whether a verifier that
  holds the original can still re-align (Git Re-Basin weight matching) after canonicalization
  plus fine-tuning. The open scientific question is whether alignment survives the composition.

**G7. Undetectability results set a ceiling that nobody has measured the distance to.**
- **Established**: Goldwasser et al. construct backdoors no efficient white-box test detects.
- Missing: whether any construction with that guarantee applies to a pretrained transformer
  edited post hoc, and what its robustness is. If cryptographically undetectable marks are
  necessarily fragile to a small random perturbation, then "perturb, then verify capability"
  is a universal removal method that needs no detector.
- **Speculation**: there is a three-way trade-off between undetectability, robustness and
  capacity for weight marks analogous to the one for images; no reviewed paper states or tests
  it for weights.
- Experiment: for each baseline, the noise level that erases the mark against the noise level
  that costs 1% PPL (file 11, R12 gives the first points).

## C. Removal

**G8. Robustness is reported against perturbations that already destroy the model.**
- **Reproduced** (file 11, R5): 50% magnitude pruning leaves all weight-space marks readable and
  multiplies the 135M model's perplexity by more than 50. Robustness at a damage level no
  recipient would accept says nothing about removal.
- Missing: a standard report of *mark survival at fixed capability cost* (e.g. the strongest
  attack of each family with PPL increase at most 1% and 5%).
- Experiment: sweep each attack's strength, plot match rate against PPL change, and report the
  area where the mark is gone and PPL is within budget. `scheme_bench` with a custom `suite`
  does this.

**G9. Targeted removal needs localization; untargeted removal needs a budget.**
- **Reproduced** (file 11, R7, R9): interpolation toward the clean base removes additive marks
  only close to the base (t = 0.9), which presumes the recipient has the base, in which case
  there is nothing to remove.
- Missing: removal when the recipient has only marked copies. Options to evaluate: projection of
  the layer onto its top singular subspace; re-estimation of each layer from activations
  (layer-wise distillation against its own outputs, which preserves function and not weights);
  symmetric noise plus short fine-tune; and for function-preserving marks, canonicalization.
- **Speculation**: layer-wise self-distillation is a generic remover for every scheme whose
  verifier reads weights and not behaviour, because it resamples the weights within the set of
  near-equivalent functions. Its cost and its failure on behavioural marks are untested.

**G10. Behavioural fingerprints are the hard case for removal.**
- **Established**: instructional fingerprints persist through fine-tuning in the authors'
  evaluation; merging weakens weight marks more than representation fingerprints (Cong et al.).
- File 11, R6 reports what a 300-step full fine-tune does to the `instructional` baseline on a
  135M model.
- Missing: keyless discovery of trigger prompts (the space is too large to search), and removal
  that does not need the trigger. Unlearning by fine-tuning on broad data is the published
  answer and its sample complexity as a function of fingerprint count is unknown.

## D. Numerical and format questions

**G11. Storage precision is part of the channel.**
- **Reproduced** (file 11, R2): a mark with margin below the bf16 rounding step of the carrier is
  lost on save unless the embedder rounds inside its loop.
- Missing: capacity of the sub-rounding channel itself. A bf16 checkpoint upcast to float32 has
  16 free low bits per weight (EvilModel's channel); a float32 checkpoint trained in bf16 has
  none that are meaningful. A test that every float32 value is bf16-representable, or that
  low-order mantissa bits are uniformly distributed, is a serialization-level detector that
  needs no model of the weights. Whether llmscan's inspection team already has this is an
  interface question (see the report).

**G12. Verifiers assume names, shapes and index order.**
- **Reproduced** (file 11, R8): the Uchida verifier fails after a permutation that changes
  nothing functionally. Format conversion (GGUF export, layer renaming, tied-weight
  materialization) is an untested, entirely benign instance of the same failure.
- Experiment: round-trip marked checkpoints through GGUF conversion at f16 and Q8_0 and re-run
  the verifiers.

## E. Evaluation methodology

**G13. Published robustness numbers are single runs.**
- **Established**: Fernandez et al. average over 100 marked models but fine-tune one; the others
  report one model per configuration.
- File 11 has the same weakness (one key, one seed per row) and labels its results accordingly.
- Missing: variance over keys, target layers and seeds, and a pre-registered threshold.

**G14. Image-classifier results do not transfer by default.**
- File 11 lists where transfer held and where it did not. The structural reason transfer is
  uncertain: classifiers are trained from scratch with the regularizer and have BatchNorm;
  LLMs are marked post hoc, are pre-norm with RMSNorm, and have a residual stream whose
  all-ones direction is nearly unused, which absorbs rank-one edits cheaply (file 11, R3).

## Requests to other teams

- Theory: G2 (averaging collusion bound for additive marks), G5 (detectability of \(\pm 1\)
  under data-aware quantizers), G7 (trade-off statement).
- Original research: G4 (empirical nulls), G6 (canonical forms), G9 (self-distillation remover).
- Evaluation: adopt "survival at fixed capability cost" (G8) as the removal metric.
