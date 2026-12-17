# 60. Pre-registered hypotheses: identifiers outside the weights, and the multi-copy setting

Status: predictions written before any experiment was run. This file is committed before the
code that tests it. Results live in files 61-65; this file is not edited afterwards except to
link to them.

## Questions

1. Which parts of a distributed checkpoint, other than the trained weight values, can carry a
   per-download identifier without changing what the model computes, and how many bits each?
2. Can a canonical re-serialization remove all of them and be proven functionally identical?
3. Given two or more differently fingerprinted copies, what can be learned about the code, and
   which combination of copies removes the fingerprint at what capability cost?
4. Which embedding designs would a competent distributor choose, and how detectable is each?

## Background (Established; primary sources)

- Marking assumption and collusion-secure codes: Boneh and Shaw, "Collusion-secure
  fingerprinting for digital data", IEEE Trans. IT 44(5), 1998.
- Probabilistic codes of length O(c^2 log(n/eps)): Tardos, "Optimal probabilistic fingerprint
  codes", STOC 2003 / J. ACM 55(2), 2008.
- Symmetric accusation score: Skoric, Katzenbeisser, Celik, "Symmetric Tardos fingerprinting
  codes for arbitrary alphabet sizes", Des. Codes Cryptogr. 46, 2008.
- Erasures and noise in the attack model (combined digit model): Skoric, Katzenbeisser,
  Schaathun, Celik, "Tardos fingerprinting codes in the combined digit model", IEEE TIFS 6(3), 2011.
- Gaussian spread-spectrum fingerprints under averaging: Cox, Kilian, Leighton, Shamoon, IEEE
  TIP 6(12), 1997; Kilian et al., "Resistance of digital watermarks to collusive attacks", ISIT
  1998; Wang, Wu, Zhao, Trappe, Liu, "Anti-collusion forensics of multimedia fingerprinting
  using orthogonal modulation", IEEE TIP 14(6), 2005.
- White-box weight watermarks: Uchida, Nagai, Sakazawa, Satoh, "Embedding watermarks into deep
  neural networks", ICMR 2017. Per-user fingerprints with anti-collusion codes: Chen, Rouhani,
  Fu, Zhao, Koushanfar, "DeepMarks", ICMR 2019.
- Function-preserving symmetries as an attack on weight watermarks: Yan, Pan, Zhang, Yang,
  "Rethinking white-box watermarks on deep learning models under neural structural
  obfuscation", USENIX Security 2023; Lukas, Jiang, Li, Kerschbaum, "SoK: How robust is image
  classification deep neural network watermarking?", IEEE S&P 2022.
- Function-preserving symmetries as a watermark carrier: Fernandez, Couairon, Furon, Douze,
  "Functional invariants to watermark large transformers", ICASSP 2024.
- Formats: safetensors README (header = u64 length + JSON, tensors tile the buffer); GGUF
  specification in ggml/docs/gguf.md.

## Hypotheses and predictions

H1 (serialization channels). A safetensors model directory has channels that carry far more than
a 128-bit identifier with zero functional change: free-form `__metadata__`, header padding,
header whitespace, per-entry key order, tensor payload order (about log2(N!) bits for N tensors),
shard assignment, JSON key order and whitespace in config and tokenizer files, unused
tokens, file timestamps, and NaN payload / zero sign bits where such values exist.
Prediction: for each planted channel, (a) the reference loader gives bit-identical logits to the
unmarked copy, (b) our scanner flags the channel, (c) the canonical copy no longer yields the
payload, and (d) the canonical copy gives bit-identical logits. Falsified by any channel that
changes logits, or any planted payload that survives scrubbing.

H2 (ordinary files are not canonical). Checkpoints as published on the Hub already carry
non-functional variable fields (writer versions, paths, timestamps, download bookkeeping).
Prediction: every one of at least five real repositories has at least one such field, so
"non-canonical" alone cannot be evidence of fingerprinting; only a cross-copy difference is.

H3 (GGUF). GGUF has the same classes of channels (free KV fields, KV order, tensor-info order,
alignment padding bytes, gaps, trailing bytes). Prediction: non-zero alignment padding and
trailing data are ignored by llama.cpp, so a payload there loads and generates identically; the
scrubbed file is byte-identical in every tensor.

H4 (gauge channels). Function-preserving symmetries of the network act as a serialization
channel inside the weights. For SwiGLU MLP blocks `down(act(gate x) * up x)`: hidden-unit
permutation, and a sign flip of (up row i, down column i). Prediction: (a) sign flips give
bit-identical logits in float32; permutations change logits by at most float summation-order
noise (max |dlogit| < 1e-3); (b) capacity is at least d_ff bits per layer for signs and
log2(d_ff!) for permutations; (c) because both groups are symmetries of the training
distribution (i.i.d. initialisation, equivariant optimiser), no single-copy statistic separates
marked from unmarked at better than chance: a detector built on sign and order statistics has
AUC within 0.5 +/- 0.1 on held-out layers; (d) a power-of-two rescaling (up row * 2^k, down
column * 2^-k) is function-exact but is NOT a symmetry of training with weight decay, so the
row/column norm-balance statistic detects it (AUC > 0.9 for |k| >= 1 on 5% of units);
(e) mapping every block to a canonical representative (sorted, sign-fixed) removes any
sign/permutation payload without a reference and without the key.

H5 (collusion, antipodal symbols). If code symbols are embedded antipodally (w0 +/- delta) at
shared positions, then at every position where colluders' copies differ, the midpoint of the
two observed values equals w0 exactly. Prediction: against a binary Tardos code with the
symmetric score, the midpoint output leaves colluder scores coming only from positions where all
colluders agree; the fraction of fingerprint energy remaining is E[p^c + (1-p)^c], and for
unbiased symbols 2^(1-c).

H6 (collusion, Gaussian symbols). If each user's mark is an independent dense Gaussian vector of
per-weight std alpha over N weights, every position is detectable, no combination of c copies
does better than the mean, and an informed detector (knows w0 and the user's vector) keeps a
z-score of about alpha*sqrt(N)/sqrt(c * (alpha^2 + c*sigma_n^2))-order, i.e. about sqrt(N/c)
with no added noise. Prediction: on a real model with N >= 1e7 marked weights, averaging c <= 8
copies leaves every colluder with z > 100, and remaining energy fraction 1/c within 5%.
Corollary to test: antipodal marks lose to Gaussian marks for c >= 3 under the best attack
(2^(1-c) < 1/c).

H7 (sparse marks). If each user's mark touches a user-specific sparse subset (density rho), the
elementwise median of c >= 3 copies restores w0 except where at least c/2 copies coincide;
remaining fraction about 3*rho for c = 3 relative to one copy's marks (3 rho^2 / rho).
Prediction: with rho = 1e-3 and c = 3 the median copy has < 1% of any colluder's marked
positions still marked.

H8 (Tardos scaling, reproduction). With the symmetric score and code length m, the number of
colluders that can be traced at fixed error grows like sqrt(m): catching at least one of c
colluders with FP 1e-3 per innocent user needs m roughly proportional to c^2. Prediction:
log-log slope of required m against c between 1.6 and 2.4 for interleaving and majority attacks.

H9 (structure estimation). From c >= 4 copies alone, the histogram of minority counts over
differing positions separates a biased (arcsine/Tardos) code from an unbiased one, and a
Beta(a, a) fit predicts the number of marked positions that are not visible. Prediction: the
estimate of the total marked-position count is within 15% of ground truth for c >= 4.

H10 (precision floor). In a bf16 checkpoint every stored value is on a 8-bit-significand grid,
so the smallest per-weight mark is one unit in the last place (0.4-0.8% relative).
Prediction: flipping a fraction rho of all matrix weights by one ULP raises perplexity by less
than 1% for rho <= 0.01 and measurably (> 1%) for rho = 1 on at least one of the test models.
An f32 checkpoint has 2^16 times more room, so the same payload costs no measurable perplexity.

H11 (capability). The removal outputs of H5-H7 have perplexity no worse than the worst
individual fingerprinted copy.

## Design common to all experiments

Models: HuggingFaceTB/SmolLM2-135M, Qwen/Qwen2.5-0.5B, EleutherAI/pythia-70m (revisions recorded
with results). CPU only. Fingerprints are embedded by code in this repository
(`llmscan.watermark.collusion`), so these are development fixtures, not blind ones; the sealed
team's families are separate. Detectors used to judge removal are the embedding scheme's own
informed verifier (it knows w0 and the key), never the removal method's statistics. Capability is
mean next-token cross-entropy on fixed text, same tokens for every checkpoint.
