# 25. Numerical checks of the predictions in file 24

Run after file 24 was committed (`e6c4188`). Thresholds were not changed afterwards; where a
prediction failed as registered, it is recorded as failed and the reason is given.
Every row is Preliminary (one team, three models, seeds 0-2) unless marked otherwise.

## Setup

| | |
|---|---|
| Hardware | 8 CPUs, 31 GiB RAM, no GPU |
| Software | Python 3.11.18, NumPy 2.4.6, Torch 2.15.0+cpu, Transformers 5.27.0 |
| SmolLM2 | `HuggingFaceTB/SmolLM2-135M` @ `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` (BF16) |
| Qwen | `Qwen/Qwen2.5-0.5B` @ `060db6499f32faf8b98477b0a26969ef7d8b9987` (BF16) |
| Pythia | `EleutherAI/pythia-70m` @ `a39f36b100fe8a5377810d56c3f4789b9c53ac42` (F16) |

`$M` is the snapshot directory, e.g.
`~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B/snapshots/060db6…`.

```
llmscan run watermark.theory_channels model=$M tensors=true     # P1
llmscan run watermark.theory_checks   model=$M seed=0           # P2-P9, P11 (seeds 0, 1, 2)
llmscan run watermark.theory_leak     model=$M                  # P3, P10 (needs the runtime extra)
llmscan run watermark.theory_symmetries model=$M                # P12 (needs the runtime extra)
llmscan run watermark.theory_bounds   parameters=1e8 amplitude=1e-3 noise=0.5
```

| Operation | Peak memory by design | Measured peak RSS / wall time |
|---|---|---|
| `theory_bounds` | O(1) | - |
| `theory_channels` | 1 MiB read buffer plus counters | SmolLM2 40 MiB / 2.7 s; Qwen 40 MiB / 3.9 s; Pythia 41 MiB / 1.0 s |
| `theory_checks` | a few float32/float64 copies of the largest sampled matrix (the embedding is only streamed) | SmolLM2 0.83 GiB / 14 s; Pythia 0.76 GiB / 11 s; Qwen 3.84 GiB / 51 s |
| `theory_symmetries` | the float32 model plus one layer copy | SmolLM2 1.93 GiB; Qwen 2.15 GiB |
| `theory_leak` | the float32 model plus one copy of its weight matrices | 6.46 GiB on Qwen |

`theory_checks` is not out-of-core for a single matrix: its SVD and Gram steps hold one matrix
in RAM. It samples at most `sample` matrices per kind and never loads the whole checkpoint.

## Results

| # | Registered outcome | SmolLM2 | Qwen | Pythia | Status |
|---|---|---|---|---|---|
| P1 | low bit uniform in ≥ 95% of large tensors | pass: 211/211, LSB fraction 0.4954-0.5023 | **fail: 0/169**, median LSB fraction 0.4288 | pass: 26/26, 0.4983-0.5015 | Negative as a universal claim. As a detector on sealed round 1 the same channel test gave 2 false alarms on 10 controls and 1 detection on 18 marked (file 40-blind-round-1) |
| P2 synthetic | power within 3 s.e.; α+β ≥ 0.91 at c = 0.5 | pass (host-independent): power 0.0695/0.1735/0.884 against 0.071/0.174/0.882 at c = 0.5/1/2; observed α+β 0.99 | same | same | Reproduced (textbook) |
| P2 real | shift < 5% of natural spread; 0 informed bit errors | pass: ≤ 0.5% rms, ≤ 1.3% kurtosis, 0 errors | pass: ≤ 0.3%, ≤ 1.5%, 0 errors | pass: ≤ 0.3%, ≤ 0.5%, 0 errors | Preliminary |
| P3 decoding | bit error = Q(ε√n_b/σ_a) within 3 s.e. | pass | pass | pass | Preliminary |
| P3 cost | mark < 0.01 nats, erasing noise > 2 nats | pass: −0.0003 against +23.9 | pass: −0.0003 against +25.2 | not run | Preliminary |
| P4a | deterministic rounding error = ½(1−ε/Δ)^{n_b} | **fail**: 0.209 against 0.183 (n_b = 100) | **fail**: 0.144 against 0.183 | pass: 0.16 against 0.183, inside 3 s.e. only at this sample size | Negative |
| P4b | dither ≥ 10× worse | pass in all rows | pass | pass | Preliminary |
| P4c | sub-half-ulp F32 mark removed by casting to BF16 | pass at 0.25 ulp: 0 of 884,736 differ; at 0.4 ulp 3,724 differ | pass numerically at 0.25 ulp: 2-5 of 4,358,144 differ, all `+0 → −0`; at 0.4 ulp 20,623 differ | not applicable (F16) | Preliminary |
| P5 Gaussian | separation at the threshold ± 20% | **fail** | **fail** | **fail** | Negative (criterion was wrong) |
| P5 real | spike not top in ≥ 90% of matrices | **fail: 6/7 = 86%** | pass: 8/8 | pass: 6/6 | Preliminary |
| P6 | s_min ≥ 0.9 × bound in every trial | pass, 18 trials, min ratio 1.11 | pass, 15, 1.23 | pass, 15, 1.03 | Preliminary |
| P7 | gauge std < 0.5 in ≥ 90% of layers | pass: median 0.046, all layers | pass: median 0.047, all layers | not applicable (no SwiGLU) | Preliminary |
| P8 | CV of embedding column norms falls ≥ 2× under rotation | **fail: 1.63-1.72×** | **fail: 1.35-1.37×** | **fail: 1.70-1.81×** | Negative at the registered threshold |
| P9 | all neurons matched; 0 errors aligned; 40-60% unaligned | 100% matched, 0 errors; unaligned 66%, 56%, 53% (**seed 0 outside the band**) | pass: 42%, 53%, 50% | not applicable | Preliminary |
| P10 | slope in [1.7, 2.3]; KL < 1e-4 at 1e-3 rms | slope 1.89; **KL 1.06e-4, fail** | slope 2.00; KL 3.3e-5, pass | not run | Preliminary |
| P11 | depth trend in ≥ half of tensor kinds | pass: 7/7 | pass: 7/7 | pass: 4/4 | Preliminary |
| P12 | each symmetry moves logits < 1e-3 | pass: ≤ 1.8e-4 (logit scale 35) | pass: ≤ 9.3e-5 (scale 27) | not run | Preliminary |

## What the failures mean

**P1 (Negative).** Qwen2.5-0.5B's lowest BF16 mantissa bit is 1 in about 43% of elements of every
large tensor (z-scores in the hundreds to 1e5). The premise "clean weights were cast from wider
floats, so the lowest stored bit is uniform" is false for this release. Consequences:
Corollary 21.2c gives no hidden capacity there by the uniform argument; an encrypted LSB
payload would *raise* the bit towards 0.5 and so would be visible against same-pipeline peers,
but a blind analyst without such peers cannot tell "pipeline bias" from "mark".
`theory_channels` therefore returns `insufficient-evidence` for all three models, for opposite
reasons: uniform bits could hide 1.3e8 (SmolLM2) and 7.0e7 (Pythia) payload bits; Qwen's bits
violate the null for the whole file. The cause of Qwen's bias was not established.

**P4a (Negative).** Cause, corrected after review (file 26 §10): the hosts are stored on the BF16
lattice and the mark `ε = rms/1600` is about five times smaller than their own ulp, so whether a
value crosses depends on how the two lattices align. A Gaussian host rounded to BF16 gives
crossing rates of 0.88-1.12 times `ε/Δ` as `Δ` varies; a float64 host gives 0.992. 23.4(b) needs
`ε` large against the host's grid spacing. At
Δ = rms/16 the measured rate of marked elements crossing a rounding boundary was 0.0087
(SmolLM2), 0.0123 (Qwen), 0.011 (Pythia) against the assumed 0.0100. Substituting the measured
rate reproduces the observed error (0.208 against 0.209; 0.145 against 0.144). Proposition 23.4(b)
holds with the crossing rate as a measured quantity.

**P4c (pass at 0.25 ulp only; Negative for "below half a step").** The registered check marks at
0.25 ulp, which is the round-to-even tie. A check added after review marks at 0.4 ulp: 3,724 of
884,736 elements (0.42%, SmolLM2) and 20,623 of 4,358,144 (0.47%, Qwen) do not return to the
clean value. All are powers of two marked toward zero, so the mark's sign is readable from each.
P17 as worded is false for float formats; the bound is a quarter step.

**P3 cost (weaker than registered).** `σ_a = ε√(n/(4 ln N))` is the level below which 23.2 proves
the mark *survives*, not the level that erases it; error ≥ ½ is proved at twice that amplitude.
The +23.9 nats is above `ln 49152 = 10.8`, the NLL of a uniform guess, so the model is destroyed
and outside any quadratic range, and −0.0003 is below measurement noise. P3 shows that isotropic
noise at even the survival level destroys the model. It does not measure the `n/ln N` ratio, and
says nothing about curvature-shaped noise (file 26 §4).

**P5 (Negative).** On the Gaussian matrix the singular value follows the spiked-model formula
within 3% in most runs, and the singular vector starts to align at 0.8-1.5× the threshold, but
`s1/s2 > 1.1` is first reached at 1.5-2×. The registered criterion confused the transition
with a 10% gap; the transition location is supported, the criterion is not. On trained
matrices the top singular value is 1.1-8.8× the Gaussian edge and 15-57 singular values exceed
a spike at twice the threshold; the spike was top-ranked in one SmolLM2 matrix of seven, the
one whose spectrum is nearly Gaussian (1.11× the edge).

**P8 (Negative at 2×).** A random rotation lowers the spread of embedding column norms by
1.35-1.81×, and the max/median column norm from 6.3 to 2.7 (SmolLM2) and 3.1 to 1.6-2.0 (Qwen).
The basis is privileged, but less sharply than registered; on Pythia max/median is 1.05 before
and 1.08 after, so this statistic sees nothing there.

**P9 (band too narrow).** With 64 bits, chance agreement has standard deviation 6.25 points, so
a 40-60% band fails by chance in about 11% of runs. The 66% on SmolLM2 seed 0 is 2.5 s.d.; the
other five runs are inside. The band was mis-specified; the alignment claim itself held in all
six runs.

**P10.** SmolLM2 leaks 1.06e-4 nats per token at ε = 1e-3 rms, Qwen 3.3e-5. The operation
reports `(½ ln N − ln 2)/κ` (error ≥ ½ below it): 2.0e5 and 6.4e5 tokens. The registered "4e5"
was `(ln N − ln 2)/κ` at κ = 1e-4; on that formula SmolLM2 gives 4.1e5 and Qwen 1.3e6, so only
the `KL < 1e-4` clause fails. Both were measured on one fixed 1,024-token passage, as the
average of `KL(clean ‖ marked)`, not the maximum divergence to the mixture that 23.6 uses.
Either way the token counts are far below what a useful student needs, so 23.6 gives no removal
guarantee in practice (file 26 §2).

## What the red team found (file 27, Preliminary, not rerun by this team)

- **P2 is false for one realistic embedder.** A constant-amplitude ±ε mark added to the
  already-stored 16-bit values is flagged by a per-binade low-bit parity test in 211/211 SmolLM2
  and 26/26 Pythia tensors at ε = 0.5 and 0.1 × n^(-1/4)·rms, with 2/211 and 0/26 false
  positives. Theorem 21.3 is not contradicted: its Gaussian model has no storage grid. A mark
  made on a wider master before export, or with Gaussian amplitudes, was not detected
  (AUC 0.39-0.56 for moment, zero-dip and row/column tests).
- **P1 passes its registered test on SmolLM2 and Pythia, but the low bit is not uniform.** Cast
  weights have a narrower rounding cell at powers of two and a density slope inside each binade.
  A test built on these flags full-rate LSB replacement of ciphertext in 211/211, 169/169 and
  20/20 decidable tensors with 0/400 false positives; half-rate 116/211, 3/169, 11/20. LSB
  matching evades it. So the capacity reported by `theory_channels` is an upper bound for that
  operation's tests only, and the premise of Corollary 21.2c fails for plain replacement.
- **P5 confirmed.** Three spectral and cross-layer detectors had no power at 0.8× and 2× the
  threshold; at 4× the best AUC was 0.82 with at most 5% power at a 1% threshold.
- On Qwen, one marked tensor among clean peers is flagged in 164-168 of 168 cases at 1/168 false
  positives, because any dense perturbation erases the file-wide low-bit bias. This needs clean
  peers; a mark on every tensor is not flagged.

## What the held-out replication found (file 28, Preliminary)

Five held-out models (Qwen3-0.6B, Qwen2.5-0.5B-Instruct, pythia-160m, TinyLlama-1.1B-Chat,
SmolLM2-360M), seeds 0-2, at commit `199a62c`. Only the P12 rerun below was repeated by this team.

| Prediction | Held-out models passing | Note |
|---|---|---|
| P1, P2, P3, P4b, P6, P11 | 5/5 | P2 informed-verifier, P3 decoding and P4c pass by construction |
| P4a | 2/5 | BF16 hosts coarser than the mark; 7 s.e. residual on Qwen3-0.6B unexplained |
| P4c, P7, P9 | 4/4 applicable | |
| P5 Gaussian | 0/5 | criterion unsatisfiable: s1/s2 > 1.1 needs 1.56× the threshold |
| P5 real | 4/5 | Qwen3-0.6B: spike is top direction in 1-2 of 8 matrices |
| P8 | 1/5 | 1.35-1.98×; TinyLlama 4.5× |
| P10 | 4/5 | pythia-160m KL 1.6e-3 nats/token, 16× the registered bound |
| P12 | 3/4, then 4/4 | Qwen3-0.6B failed from a head-width bug in the check; fixed, rerun: 4.5e-05 |

- **Checks that cannot fail** on any model: the "informed verifier, zero errors" clauses of P2
  and P9 (decoded from the mark itself), P3 decoding and P2 synthetic (no model data), P4c (an
  identity of round-to-nearest). They verify arithmetic, not a property of real weights.
- **P3 cost is vacuous on the held-out models**: the erasing noise is 0.96-2.49× the weights'
  own rms.
- **Qwen's low-bit bias** appears in Qwen base releases (Qwen1.5 to Qwen3) and in no Instruct
  release or non-Qwen model sampled. No float32-to-BF16 cast reproduces it; a toy simulation of
  parameters updated in BF16 does (0.37-0.45 against 0.43). The mechanism is an inference: the
  training code was not available. So P1's premise fails for a model family, not one file.
- **GGUF**: the official F16 GGUF of Qwen2.5-0.5B-Instruct fails P1 (16 of 170 tensors) and is
  in a different gauge from its SafeTensors sibling (norm gains moved into reader columns).
  Q8_0 files have no float matrix; `theory_checks` exits 1 on them.

## What these checks do not show

- All marks here were embedded by this team with known keys. Nothing here is a blind result;
  blind detection is tested by the sealed evaluation (P13-P18).
- "NLL" is on one built-in passage. It is not a capability benchmark.
- No removal claim is made. P3 measures what blind noise *costs*; it does not show any mark
  removed from any third-party scheme.
- Pythia was not run through the runtime operations (GPT-NeoX layout is refused by
  `theory_symmetries`). `theory_channels` and `theory_checks` read float GGUF files but P7/P9 do
  not recognise GGUF tensor names; integer-quantized tensors are skipped; `theory_leak` and
  `theory_symmetries` refuse GGUF files.

Independent challenges to this file are in files 26 (proof review), 27 (red team) and 28
(held-out replication).
