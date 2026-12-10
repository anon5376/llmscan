# 10. What does the primary literature establish about identifying information in weights?

Status: review complete; reproduction status of each claim is in [11](11-baseline-scheme-reproductions.md),
open problems in [12](12-gap-analysis.md).

## Question

If a distributor embeds a per-recipient identifier in the weights of an open-weight LLM, what does
published work say about (a) how it would be embedded, (b) how robust it would be, (c) whether a
recipient without the key could detect it, and (d) whether it could be removed at low capability
cost?

## How to read this file

- **[read]** means the full text was read for this review (PDF text extracted locally).
- **[abstract]** means only the arXiv abstract and metadata were checked here; claims attributed to
  such papers are what the authors state, and are not independently confirmed.
- **[memory]** means the citation is a standard reference recalled without re-reading; verify
  page-level details before quoting them.

Every claim below carries a label from `README.md`. "Established" means "stated and supported in the
cited primary source", not "true for LLMs". Whether it holds on a real small LLM is in file 11.

## 1. White-box weight watermarking

### 1.1 Projection regularizers

- Uchida, Nagai, Sakazawa, Satoh. "Embedding Watermarks into Deep Neural Networks." ICMR 2017,
  pp. 269-277. arXiv:1701.04082. **[read]**
  - Method: a secret matrix \(X \in \mathbb{R}^{T \times M}\); the carrier \(w\) is a conv kernel
    averaged over output filters; the loss adds \(\lambda \cdot \mathrm{BCE}(\sigma(Xw), b)\). The
    verifier thresholds \(Xw\) at 0.
  - **Established**: 256 bits embedded in a Wide ResNet layer with no test-error increase when
    trained from scratch or fine-tuned (their Table 3 and Sec. 4.2).
  - **Established**: zero bit errors after removing 65% of the layer's parameters by magnitude,
    2/256 errors at 80% (their Fig. 5b); survives fine-tuning on the same or another dataset.
  - **Established** (their overwriting paragraph): embedding a second mark in the same layer
    caused 30.9%, 8.6% and 0.4% bit errors in the first mark in their three settings, and they
    state that robustness to overwriting needs further work.
- Wang and Kerschbaum. "Attacks on Digital Watermarks for Deep Neural Networks." ICASSP 2019,
  pp. 2622-2626. **[memory]**
  - **Established**: Uchida embedding raises the standard deviation of the marked layer's weights,
    which reveals the mark's presence and approximate length without the key; an overwriting attack
    with a longer mark removes it.
- Wang and Kerschbaum. "RIGA: Covert and Robust White-Box Watermarking of Deep Neural Networks."
  WWW 2021. arXiv:1910.14268. **[abstract]**
  - **Established** (authors' claim): an adversarially trained discriminator keeps the marked
    weight distribution indistinguishable from unmarked weights, and a DNN extractor replaces the
    linear projection. Covertness is with respect to the discriminator family used in training.
- Darvish Rouhani, Chen, Koushanfar. "DeepSigns: A Generic Watermarking Framework for IP Protection
  of Deep Learning Models." ASPLOS 2019. arXiv:1804.00750. **[abstract]**
  - **Established** (authors' claim): the payload is embedded in the mean of activation
    distributions (a Gaussian-mixture centre projected by a secret matrix) rather than directly in
    weights, so verification needs key inputs plus white-box activations.

### 1.2 Residual and sign schemes

- Liu, Weng, Zhu. "Watermarking Deep Neural Networks with Greedy Residuals." ICML 2021, PMLR
  139:6978-6988. **[read]**
  - Method: flatten a layer, average-pool to \(T \times W\) values, keep the top \(\eta\) fraction
    by magnitude in each row, and train so the sign of each row's sum equals an RSA signature bit;
    no secret projection matrix or trigger set.
  - **Established**: 100% detection after fine-tuning all layers with the output layer replaced
    (their Table 3), and under pruning until accuracy collapses (their Fig. 3), on image
    classifiers.
  - **Established** (their Sec. 4.2, Table 7): under overwriting, detection of the original mark
    stays near 100% and the adversary's new mark is detected at about 49%, that is, the second
    embedding fails in their training-based setting.
- Fan, Ng, Chan. "Rethinking Deep Neural Network Ownership Verification: Embedding Passports to
  Defeat Ambiguity Attacks." NeurIPS 2019. arXiv:1909.07830. **[abstract]**
  - **Established** (authors' claim): forging a second, equally valid mark (ambiguity attack)
    defeats Uchida-style schemes; passports tie model accuracy to the key.

### 1.3 Quantized-model schemes

- Zhang and Koushanfar. "EmMark: Robust Watermarks for IP Protection of Embedded Quantized Large
  Language Models." DAC 2024. arXiv:2402.17938. **[read]**
  - Method: score each quantized weight by \(\alpha S_q + \beta S_r\) (magnitude and activation
    saliency), pick a keyed subset of the best-scoring candidates, add \(\pm 1\) in the integer
    domain. Verification subtracts the owner's original quantized weights.
  - **Established**: 100% extraction with near-zero perplexity change on OPT, LLaMA-2 and others
    at INT8 and INT4 (their Table 2).
  - **Established**: they exclude fine-tuning and pruning from the threat model, arguing that
    pruning a quantized model breaks it and QLoRA leaves base weights unchanged (their Sec. 3.2
    and 5.3). This is a scope restriction, not a robustness result.
  - **Established**: over 99% extraction when 100-500 random weights per layer are perturbed by
    one level (their Fig. 2a).

### 1.4 Function-preserving schemes

- Fernandez, Couairon, Furon, Douze. "Functional Invariants to Watermark Large Transformers."
  ICASSP 2024. arXiv:2310.11446. **[read]**
  - Method: choose one of \(k\) keyed transformations per block (neuron or head permutation,
    RMSNorm scaling, block-diagonal rotations in QK); the output is unchanged up to rounding.
    Extraction compares against every candidate transform of the original weights.
  - **Established**: byte accuracy 100% after fine-tuning (3 epochs, lr 2e-5) and after 50%
    pruning on LLaMA-7B; 99.6-100% under noise \(\sigma = 1.0\) and 3-bit quantization without the
    row-subsampling speed-up (their Table 1).
  - **Established** (their Sec. 5): "the watermark is robust to mild model manipulations
    (fine-tuning, quantization, etc.) but not against a malicious user" who re-applies an
    invariant. The scheme is a non-blind fingerprint: extraction needs the original weights.

## 2. Black-box and instructional fingerprints

- Adi, Baum, Cisse, Pinkas, Keshet. "Turning Your Weakness Into a Strength: Watermarking Deep
  Neural Networks by Backdooring." USENIX Security 2018. arXiv:1802.04633. **[abstract]**
- Xu, Wang, Ma, Koh, Xiao, Chen. "Instructional Fingerprinting of Large Language Models."
  NAACL 2024. arXiv:2401.12255. **[read]**
  - Method: a few secret (instruction, target) pairs are trained in with regularization data,
    either by full fine-tuning (SFT), embedding-only training, or an adapter (F-Adapter).
  - **Established**: on 11 LLMs the fingerprint success rate after downstream fine-tuning
    (FSR_post) is reported as consistently perfect for their adapter variant; they report the SFT
    variant as more harmful to the model.
- Russinovich and Salem. "Hey, That's My Model! Introducing Chain & Hash, An LLM Fingerprinting
  Technique." arXiv:2407.10887. **[abstract]**
- Li et al. "Double-I Watermark: Protecting Model Copyright for LLM Fine-tuning."
  arXiv:2402.14883. **[abstract]**
- Nasery et al. "Scalable Fingerprinting of Large Language Models." arXiv:2502.07760.
  **[abstract]** **Established** (authors' claim): tens of thousands of fingerprints can be embedded
  without degrading utility, which is the capacity regime per-recipient marking needs.
- Gu, Li, Liang, Hashimoto. "On the Learnability of Watermarks for Language Models." ICLR 2024.
  arXiv:2312.04469. **[abstract]** **Established** (authors' claim): a model can be trained so
  its weights reproduce a decoding-time text watermark; the effect weakens under fine-tuning.
- Kirchenbauer et al. "A Watermark for Large Language Models." ICML 2023. arXiv:2301.10226.
  **[abstract]** Output-side baseline with a z-test verifier; relevant as the statistical template.

Non-invasive fingerprints (no embedding, so nothing identifies a recipient, but they define what
survives fine-tuning):

- Zeng et al. "HuRef: HUman-REadable Fingerprint for Large Language Models." NeurIPS 2024.
  arXiv:2312.04828. **[abstract]** **Established** (authors' claim): invariant terms built from
  weight products survive fine-tuning, and are unchanged by permutation and rotation.
- Zhang et al. "REEF: Representation Encoding Fingerprints for Large Language Models." ICLR 2025.
  arXiv:2410.14273. **[abstract]** CKA between representations as a fingerprint.

## 3. Removal, evasion and ambiguity attacks

- Lukas, Jiang, Li, Kerschbaum. "SoK: How Robust is Image Classification Deep Neural Network
  Watermarking?" IEEE S&P 2022. arXiv:2108.04974. **[abstract]** **Established** (authors'
  claim): none of the surveyed schemes is robust against all evaluated removal attacks, and attack
  combinations matter; evaluating a single attack overstates robustness.
- Yan, Pan, Zhang, Yang. "Rethinking White-Box Watermarks on Deep Learning Models under Neural
  Structural Obfuscation." USENIX Security 2023. arXiv:2303.09732. **[abstract]**
  **Established** (authors' claim): injecting dummy neurons that leave the function unchanged
  breaks nine white-box schemes with no accuracy loss. This and permutation are the
  function-preserving attack class.
- Aiken, Kim, Woo. "Neural Network Laundering: Removing Black-Box Backdoor Watermarks from Deep
  Neural Networks." Computers & Security 2021. arXiv:2004.11368. **[abstract]**
- Shafieinejad et al. "On the Robustness of the Backdoor-based Watermarking in Deep Neural
  Networks." IH&MMSec 2021. arXiv:1906.07745. **[abstract]**
- Guo et al. "Fine-tuning Is Not Enough: A Simple yet Effective Watermark Removal Attack for DNN
  Models." IJCAI 2021. arXiv:2009.08697. **[abstract]**
- Hitaj and Mancini. "Have You Stolen My Model? Evasion Attacks Against Deep Neural Network
  Watermarking Techniques." arXiv:1809.00615. **[read]** Evasion of black-box verification by
  detecting trigger queries, an attack class outside weight removal.
- Cong et al. "Have You Merged My Model? On The Robustness of Large Language Model IP Protection
  Methods Against Model Merging." arXiv:2404.05188. **[abstract]** **Established** (authors'
  claim): merging removes weight watermarks tested, while representation fingerprints persist.
- Yamabe et al. "MergePrint: Merge-Resistant Fingerprints for Robust Black-box Ownership
  Verification of Large Language Models." arXiv:2410.08604. **[abstract]**
- Ainsworth, Hayase, Srinivasa. "Git Re-Basin: Merging Models modulo Permutation Symmetries."
  ICLR 2023. arXiv:2209.04836. **[abstract]** Weight matching recovers a permutation between two
  networks; it is both the attack's inverse (re-alignment for a verifier that holds a reference)
  and the reason permutation alone does not defeat a non-blind verifier.

Collusion: Boneh and Shaw, "Collusion-Secure Fingerprinting for Digital Data", IEEE Trans. Inf.
Theory 44(5), 1998; Tardos, "Optimal Probabilistic Fingerprint Codes", STOC 2003 / J. ACM 55(2),
2008. **[memory]** **Established**: codes of length \(O(c^2 \log(n/\epsilon))\) identify at least
one of \(c\) colluders among \(n\) recipients. Two recipients who diff their checkpoints see every
position where their identifiers differ; none of the weight-watermark papers above evaluates this,
and it is the central threat for per-recipient marking.

## 4. Classical watermarking and information theory

**[memory]** for all of this section.

- Cox, Kilian, Leighton, Shamoon. "Secure Spread Spectrum Watermarking for Multimedia." IEEE
  Trans. Image Process. 6(12), 1997. Additive keyed pseudo-noise in perceptually significant
  coefficients; correlation detector. Uchida's projection is the same detector on weights.
- Costa. "Writing on Dirty Paper." IEEE Trans. Inf. Theory 29(3), 1983; Chen and Wornell,
  "Quantization Index Modulation." IEEE Trans. Inf. Theory 47(4), 2001. **Established**: with
  the host known to the embedder, capacity does not depend on host variance, and QIM approaches
  it; additive spread spectrum is host-interference limited. EmMark's \(\pm 1\) on an integer
  lattice is non-blind additive embedding, not QIM.
- Moulin and O'Sullivan. "Information-Theoretic Analysis of Information Hiding." IEEE Trans.
  Inf. Theory 49(3), 2003. Capacity as a game between embedder and attacker under distortion
  constraints. **Speculation**: the right distortion measure for weights is functional (output
  KL or loss change), not squared error on parameters, which is why this theory does not transfer
  directly; see file 12, G2.
- Cachin. "An Information-Theoretic Model for Steganography." Information Hiding 1998 / Inf.
  Comput. 192(1), 2004. **Established**: detectability is bounded by the KL divergence between
  cover and stego distributions; a scheme is \(\epsilon\)-secure if that divergence is at most
  \(\epsilon\).
- Ker. "Batch Steganography and Pooled Steganalysis." Information Hiding 2006; Ker, Pevný, et
  al. "Moving Steganography and Steganalysis from the Laboratory into the Real World."
  IH&MMSec 2013. **Established**: the square-root law, payload that stays undetectable grows as
  \(\sqrt{n}\) in cover size when the cover model is imperfectly known.

## 5. Steganalysis and detection without the key

- Fridrich and Kodovský. "Rich Models for Steganalysis of Digital Images." IEEE Trans. Inf.
  Forensics Secur. 7(3), 2012. **[memory]** **Established**: high-dimensional co-occurrence
  features of noise residuals with ensemble classifiers detect unknown content-adaptive embedding
  in images. It depends on a large supply of covers from the same source, which a single LLM
  checkpoint does not give.
- Westfeld and Pfitzmann. "Attacks on Steganographic Systems." Information Hiding 1999.
  **[memory]** Chi-square test on pairs of values; the template for LSB tests on weights.
- Wang, Liu, Cui. "EvilModel: Hiding Malware Inside of Neural Network Models." ISCC 2021.
  arXiv:2107.08590. **[abstract]** **Established** (authors' claim): megabytes of arbitrary
  payload fit in low-order bytes of float32 weights with about 1% accuracy loss. This is the
  serialization-level channel: mantissa bits below the training noise floor.
- Goldwasser, Kim, Vaikuntanathan, Zamir. "Planting Undetectable Backdoors in Machine Learning
  Models." FOCS 2022. arXiv:2204.06974. **[abstract]** **Established**: under standard
  cryptographic assumptions there are backdoored models that no efficient white-box distinguisher
  separates from honestly trained ones (for random-feature and related constructions).
- Christ, Gunn, Zamir. "Undetectable Watermarks for Language Models." COLT 2024.
  arXiv:2306.09194. **[abstract]** Same notion for output watermarks.
- Martin and Mahoney. "Implicit Self-Regularization in Deep Neural Networks: Evidence from Random
  Matrix Theory and Implications for Learning." JMLR 22, 2021. arXiv:1810.01075. **[abstract]**
  **Established**: trained weight matrices have heavy-tailed spectra departing from
  Marchenko-Pastur, which is why a random-matrix null is the wrong null for a weight detector.

Consequence. **Established** by the two results above taken together: universal keyless detection
is impossible in the worst case (Goldwasser et al.), and is bounded by cover-model KL in general
(Cachin). **Speculation**: published practical schemes are far from that worst case, because they
optimize robustness and not covertness; Wang and Kerschbaum's standard-deviation attack on Uchida
is the one published instance. File 11 tests whether it carries over to an LLM layer (P10).

## 6. Hypothesis testing

**[memory]** for this section.

- Neyman and Pearson, Phil. Trans. R. Soc. A 231, 1933: the likelihood ratio is the most powerful
  test of simple hypotheses. A keyed verifier is close to this case; a keyless detector faces a
  composite alternative.
- Benjamini and Hochberg, J. R. Stat. Soc. B 57(1), 1995: false-discovery-rate control across
  many tests. A scan over all tensors of a checkpoint is hundreds to thousands of tests.
- Donoho and Jin. "Higher Criticism for Detecting Sparse Heterogeneous Mixtures." Ann. Stat.
  32(3), 2004; Ingster, Math. Methods Stat. 6, 1997. **Established**: there is a detection
  boundary in (sparsity, amplitude); below it no test detects a sparse signal among \(n\)
  Gaussian coordinates, and Higher Criticism attains it. This is the right frame for "a few
  hundred edited weights among \(10^8\)", such as EmMark, if the null is known.
- Verifier p-values in the papers reviewed: Uchida, greedy residuals, EmMark and invariants all
  report bit or byte accuracy, and only EmMark and Fernandez et al. convert it to a
  false-positive probability. This toolkit reports a binomial tail against a random key for every
  scheme (`_common.match_result`).

## 7. Compression, merging and fine-tuning as channel models

- Frantar et al., "GPTQ", ICLR 2023, arXiv:2210.17323; Lin et al., "AWQ", MLSys 2024,
  arXiv:2306.00978. **[abstract]** Data-aware quantizers change weights to preserve layer outputs,
  which is a different perturbation from round-to-nearest. No reviewed white-box paper evaluates
  against them except EmMark, which embeds after them.
- Sun, Liu, Bair, Kolter, "A Simple and Effective Pruning Approach for Large Language Models"
  (Wanda), ICLR 2024, arXiv:2306.11695. **[abstract]**
- Hu et al., "LoRA", ICLR 2022, arXiv:2106.09685. **[abstract]** A merged LoRA update is a
  low-rank perturbation of each adapted matrix.
- Ilharco et al., "Editing Models with Task Arithmetic", ICLR 2023, arXiv:2212.04089; Yadav et
  al., "TIES-Merging", NeurIPS 2023, arXiv:2306.01708. **[abstract]**
- Abadi et al., "Deep Learning with Differential Privacy", CCS 2016, arXiv:1607.00133.
  **[abstract]** **Speculation**: DP-SGD's per-coordinate Gaussian noise is a calibrated version of
  the noise attack; a noise level that gives a DP guarantee on a fine-tuning set is unrelated to
  the level needed to erase a mark, so DP is a source of analysis tools (privacy accounting as
  hypothesis-testing bounds) and not a removal method. No reviewed paper connects the two.

## 8. Which published claims hold under realistic conditions

"Realistic" here means: a decoder-only LLM, weights stored as bf16, the mark applied after
training by a distributor (no access to the training run), and a recipient who may quantize,
prune, fine-tune, merge or re-index. Evidence labels refer to file 11.

| claim | source | status on SmolLM2-135M (file 11) |
|---|---|---|
| a projection mark costs no capability | Uchida 2017 | Reproduced: PPL +0.06% (P1) |
| a projection mark survives 65% magnitude pruning | Uchida 2017 | Reproduced at 50%, where PPL is 60 times higher; uninformative (P5) |
| a projection mark survives fine-tuning | Uchida 2017 | Reproduced for 300 steps, direct mode (P6) |
| embedding raises the weight standard deviation detectably | Wang and Kerschbaum 2019 | Negative for direct mode (+0.53%); a column-mean statistic detects it instead (P10) |
| greedy residuals survive overwriting | Liu et al. 2021 | Negative in direct mode: 141/256 (P9) |
| EmMark has near-zero perplexity cost at INT8 | Zhang and Koushanfar 2024 | Reproduced: no cost beyond quantization (P1) |
| EmMark need not consider fine-tuning or pruning | Zhang and Koushanfar 2024 | Negative: fine-tuning at lr 1e-4 leaves 74.6%, int4 leaves 5.0% (P4, P6) |
| invariants survive pruning, quantization, fine-tuning | Fernandez et al. 2024 | Reproduced (P4-P6) |
| invariants do not survive re-applying an invariant | Fernandez et al. 2024 | Reproduced: 0/30 at unchanged PPL (P8) |
| instructional fingerprints persist through fine-tuning | Xu et al. 2024 | Reproduced at lr 2e-5, but the fingerprint is not key-specific (P6) |

All rows are Preliminary: one model, key, layer and seed.

Papers evaluated only on image classifiers (Uchida, DeepSigns, RIGA, greedy residuals, passports,
the SoK) make no claim about LLMs; reproducing their numbers on an LLM tests transfer, not the
original claim.

## Limitations of this review

- Six papers were read in full; the rest are cited at abstract level or from memory, as marked.
  Venue and year for **[abstract]** entries come from arXiv metadata and the venue named in the
  listing where present, otherwise from memory.
- The review is not systematic: there was no keyword protocol, and 2025 work on LLM fingerprinting
  is covered thinly.
- No claim here is about the sealed evaluation team's held-out families.
