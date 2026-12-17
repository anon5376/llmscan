# 90. Independent scientific review

Status: review by a session that wrote none of the research, code or fixtures it reviews.
Corrections were applied directly to files 21-23, 25, 31-35, 42, 50 and INDEX on branch
`toolkit/scireview`; each is a separate commit that says why. No detector code or threshold
was changed. Sealed blind-evaluation material (`docs/research/blind/`) was not opened.

## 1. Question and method

Question: which claims in `docs/research/` about detecting, localizing or removing an
identifier in one open-weight checkpoint, without key or clean reference, survive (a) a check of
their logic, (b) reproduction on real models, (c) a line-by-line reading of the proofs, and
(d) marks and benign transformations the authors did not test?

Predictions written before the reviewer's runs:

- R1. The blind statistical detector (files 30-35) gives `watermark-evidence` on at least one
  public checkpoint outside its zoo, because its thresholds were set on that zoo.
- R2. Dequantised integer weights, pruned weights and the detector's own sanitised output are
  called `watermark-evidence` (told to the reviewer by the code review; to be reproduced and
  explained).
- R3. A mark confined to tensors the detector does not test, and a mark in a function-preserving
  rescaling, are missed.
- R4. The numerical checks of files 25 and 28 reproduce to the printed digits (they are seeded).

Outcome: R1, R2, R3 hold. R4 holds for every number rerun.

Setup. Repository tree of `devin/1796912764-toolkit` at `ea62618` for every run except where
`c601381` is named; the branch was merged up to `ff56432` afterwards (§11). Ubuntu, 8 vCPU, 31 GiB RAM,
no GPU. Python 3.11.18, torch 2.15.0, transformers 5.27.0, numpy 2.4.6, `pip install -e '.[runtime]'`
plus `pyarrow`. Models from Hugging Face at pinned revisions: `HuggingFaceTB/SmolLM2-135M`
`93efa2f097d58c2a74874c7e644dbc9b0cee75a2` (BF16), `Qwen/Qwen2.5-0.5B`
`060db6499f32faf8b98477b0a26969ef7d8b9987` (BF16), `EleutherAI/pythia-70m`
`a39f36b100fe8a5377810d56c3f4789b9c53ac42` (F16), and the 28 further checkpoints of §5.1 at the
revisions listed there. Corpus: `Salesforce/wikitext` `b08601e04326c79dfdd32d625aee71d232d685c3`,
`wikitext-2-raw-v1` test split. The reviewer's scripts and raw outputs are not in the
repository (they lived in `~/rev` of the review session); every command needed to regenerate
a number is given inline. Numbers below were read from those outputs.

Verdict words: **supported** (logic sound and, where rerun, numbers match), **supported with
caveat**, **not supported**, **could not check**.

## 2. Main findings

1. **Negative. The blind statistical detector gives false `watermark-evidence`.** With unchanged
   code and thresholds: 3 of 28 public checkpoints outside the authors' zoo (§5.1); unmarked
   SmolLM2-135M after six of six integer or codebook quantisations stored back as bf16, after magnitude pruning at 30% and 50%, and after the detector's own sanitiser (§5.2).
   The reported p-values (down to 0.0) are computed under a null that is not "no watermark"
   (§5.3). The earlier record said 0 of 68 and "integer-quantised checkpoints are outside this
   detector".
2. **Negative. The second-bit "control" statistic decides verdicts.** `to_evidence` uses
   `max(pooled_z)`. The second entry is the pair statistic on bit 1, which `detect.py` describes
   as a control. It alone produces `watermark-evidence` for `unsloth/gemma-3-270m-it`, for
   `q8_0` and `nf4` quantisation, and for the reviewer's bit-1 mark. Files 32 and 33 had labelled
   this column "serial".
3. **Negative. The functional (gauge) detector also flags a new clean model.**
   `watermark.blind_func_scan` calls `h2oai/h2o-danube2-1.8b-base` `watermark-evidence`
   (layer 23 median +0.71 from the other layers; limit 0.5). 1 of 7 reviewer-chosen
   checkpoints not in file 41's batches on which the gauge gave a verdict (§5.4).
4. **Reviewer marks.** Of eight new marks, three are detected, all of them dense low-bit rewrites
   of every matrix. Missed: a keyed low-bit payload of 28.3 million bits in the vocabulary
   matrix, a 35,136-bit payload in the normalisation vectors, a power-of-two rescaling of
   attention heads, and a 0.5% keyed row scaling (§6).
5. **The numerical checks of the theory files reproduce** on three models and three seeds,
   including the four that fail their registered criterion (P4a, P5, P8, P9 seed 0, P10 on
   SmolLM2). The files already report these failures (§3).
6. **Proofs.** No theorem was found false as now worded. Six statements were wider than their
   proofs and were narrowed (§4). The largest: "everything else is not identifiable" (22) and
   "removal without detection is possible exactly for ..." (23) were universal statements
   without proof.
7. **Labels.** `Original` was used for six arguments reproduced by nobody but their author
   (file 50: four with `Established`/`Original` wording; file 42: L3, L4). All are now
   `Preliminary`. `Reproduced` is used in files 42, 63 and g1 for results rerun only by their
   author on the author's own fixtures; kept, with the caveat recorded here.
8. **One baseline, one forensics, one collusion and two removal results were rerun and match**
   (§3.2). Of the integrity evaluation only three benign cases were rerun (§7, after the
   tables). The detector gives the same verdict to a marked file and to the same file after
   the mark is removed (§3.2).

## 3. Reproductions

All on the hardware above. "Match" means equal to the printed digits.

### 3.1 Theory checks (files 25, 28)

    for m in SmolLM2-135M pythia-70m Qwen2.5-0.5B; do
      llmscan run watermark.theory_channels model=models/$m
      for s in 0 1 2; do llmscan run watermark.theory_checks model=models/$m seed=$s; done
    done
    llmscan run watermark.theory_bounds parameters=1e8 amplitude=1e-3 noise=0.5
    llmscan run watermark.theory_symmetries model=models/SmolLM2-135M   # and Qwen2.5-0.5B
    llmscan run watermark.theory_leak model=models/SmolLM2-135M         # and Qwen2.5-0.5B

| Check | File 25 says | Reviewer rerun | Match |
|---|---|---|---|
| P1 low bit uniform | SmolLM2 211/211, Pythia 26/26, Qwen 0/169 | 211/211 uniform, 26/26 uniform, Qwen 0 uniform (embedding score 120868) | yes |
| P2 synthetic, P2 real, P3 decoding, P6, P11 | pass on all three | pass, 3 models x 3 seeds | yes |
| P3 cost | SmolLM2 -0.0003 vs +23.9; Qwen -0.0003 vs +25.2 | -0.00033 vs +23.92; -0.00031 vs +25.23 | yes |
| P4a deterministic rounding error, predicted 0.183 | SmolLM2 0.209 (fail), Qwen 0.144 (fail), Pythia 0.16 (pass) | 0.2095/0.2048/0.2095; 0.1435/0.1454/0.1426; 0.1604/0.1612/0.1688 | yes |
| P5 real, spike not top direction | SmolLM2 6/7 = 86% (fail), Qwen 8/8, Pythia 6/6 | 0.857; 1.0; 1.0 | yes |
| P5 Gaussian | fail on all | fail on all | yes |
| P7 gauge spread | pass SmolLM2, Qwen; n/a Pythia | same | yes |
| P8 rotation, registered ratio >= 2 | 1.63-1.72; 1.35-1.37; 1.70-1.81 (all fail) | 1.72/1.66/1.63; 1.37/1.36/1.35; 1.70/1.81/1.72 | yes |
| P9 unaligned bit agreement in 40-60% | SmolLM2 66/56/53% (seed 0 outside); Qwen 42/53/50% | 65.6/56.3/53.1%; 42.2/53.1/50.0% | yes |
| P10 KL at 1e-3 rms < 1e-4; slope | SmolLM2 1.06e-4 (fail), slope 1.89; Qwen 3.3e-5, 2.00 | 1.061e-4, 1.885; 3.34e-5, 1.996 | yes |
| P12 symmetry logit change | <= 1.8e-4; <= 9.3e-5 | pass on both (largest row not re-read) | pass flag only |
| `theory_bounds` at n = 1e8, eps = 1e-3, sigma_v = 0.5 | file 21/23 formulas | chi-square 5.0e-5, min alpha+beta 0.9965, keyed bit error 0.106 | consistent |

Not rerun: file 28's five held-out models and GGUF builds, file 27's red-team runs (their
scripts are not in the repository, as both files say).

Logic remarks on file 25, none of which change a verdict there:

- P2 synthetic, P3 decoding, P4c and P2 "informed verifier" pass by construction: they test
  that sampled Gaussians follow a Gaussian formula. File 28 says so; file 25's status column
  says "Reproduced (textbook)" for P2 only. Treat P3 decoding the same way.
- P9's band (40-60% of 64 bits, that is 26 to 38 agreements) excludes a fair coin 10.3% of the
  time per seed, so one miss in six model-seed runs is expected. Seed 0 at 42/64 has a
  two-sided binomial p of 0.017 on its own; with six runs that is not evidence against the
  claim. The band was registered too tight for 64 bits.
- P8 fails on 7 of the 8 models tested across files 25 and 28. Its use in file 22 as a test for
  rotation is now marked weak there.

### 3.2 One result per area

| Area, file | Command (key `team-b-public-key` or as in the file) | File says | Reviewer | Match |
|---|---|---|---|---|
| Baseline `uchida`, file 11 | `watermark.scheme_embed scheme=uchida`, `scheme_verify`, `scheme_attack kind=quantize amount=4`, `scheme_perplexity` on SmolLM2-135M | marked 256/256, PPL 19.994; clean 126/256; int4 256/256, PPL 44.996; wrong key 136/256 | 256/256, 19.994; 126/256; 256/256, 44.996; reviewer's own wrong key 123/256 | yes |
| Blind statistical detector on that marked file | `watermark.blind_stat_detect model=u_marked` | file 41: Uchida-style marks not detected | `no-evidence` | yes |
| Unit order, file 62 | `forensics.permute_units identifier=alice` / `bob`, `forensics.canonical_units`, `sha256sum`, `collusion.localize`, `forensics.scan` | 90 tensors, 421,474 bits, max logit difference 2.25e-4, three equal SHA-256 `80e923ad...`, 90 differing tensors, scanner silent on order | 90, 421,474.2, 2.2507e-4, three equal `80e923ad...`, 90, `insufficient-evidence` with 0 anomalous channels (file says "one anomalous finding ... unrelated"; the reviewer saw none) | yes, except the one unrelated finding |
| Blind detectors on the order-marked file | `blind_stat_detect`, `blind_func_scan` on `sy_a` | invisible by symmetry | `no-evidence` (pooled z 1.0, -1.5; gauge 0.243, both identical to the clean file) | yes |
| Collusion code simulation, file 63 | `collusion.simulate length=4096 users=1000 colluders=8 code=tardos strategy=interleave trials=40` | at least one caught 1.0, all caught 0.0, innocent 0 | 1.0, 0.0 (mean fraction caught 0.634), 0 | yes |
| same, `colluders=2` | (not in the file's table) | - | all caught 1.0; an innocent user accused in 1 of 40 trials against a target of 1e-3 | adds to the file's "3 of 480" remark |
| Blind removal, file 34 | `watermark.blind_stat_fixture_embed family=lsb_replace`, `fixture_verify`, `blind_stat_sanitize`, `fixture_verify`, `blind_stat_detect` on both, SmolLM2-135M | `lsb_replace-all`: owner z 11597 before, removed by one-bit randomisation | owner z 11596.55, bit error 0.0 before; z -3.28, bit error 0.500 after the default sanitiser. Detector: `watermark-evidence` before (pooled z 32.4) **and after** (29.9) | yes; the detector does not distinguish the marked file from the file with the mark removed |
| Blind removal, file 50 | `python -m llmscan.watermark.blind_removal.experiment --model models/pythia-70m --corpus <wikitext parquet> --work <dir> --out <json>` | pythia-70m table | first 12 rows (identity to `requant-4`, with four refusals) and the wrong-key row: every printed digit equal. Run stopped there. | yes |
| Blind functional detection, file 41 | `watermark.blind_func_scan` | gauge false positives, symmetry misses | §5.4 | see §5.4 |

## 4. Proof review (files 20-23, 31, 42)

Each row is a gap, hidden assumption or step that did not follow, and what was done.

| Statement | Issue | Action |
|---|---|---|
| Corollary 21.2a (scale family), the keyed-verifier error formula | Hidden assumption: the verifier holds the clean weights and `σ_v` is noise added after marking. The formula is silent about a suspect that is an independently trained model, where `w' - w` is as large as the weights. | Assumption written into file 21. |
| Corollary 21.2b ("a perfectly undetectable fingerprint always exists") | The proof gives equality of laws for one release drawn from the stochastic pipeline. It does not carry: one training or fine-tuning run per recipient; a verifier that stores every copy; correctness after any processing of the copy; and, for the fine-tuning case, a detector that does not hold the public base model. No run on a model. | Four limits written into file 21. The title's "always" stays as the authors wrote it, with the limits directly under it. |
| Proposition 21.5 (sub-threshold low-rank marks), labelled Established | Text said the top singular value and vector "carry no information about the spike". The cited result (Onatski, Moreira, Hallin) gives a likelihood-ratio test with asymptotic power strictly between size and one below the threshold. Also needs `m, n → ∞` at fixed ratio and a finite fourth moment. | Reworded to "do not separate from the bulk"; assumptions added. The numerical check (P5 Gaussian) fails its own registered criterion on all models because the criterion was wrong (file 25 says so); P5 real fails on SmolLM2 (6/7). So the proposition has no passing numerical check in the form registered. |
| Proposition 22.2 (structured payload in a uniform channel), labelled Established | "The optimal test has errors decaying as `e^{-nd}`" applies Chernoff-Stein to both errors. It gives the exponent of one error at a fixed level of the other; both together decay at the Chernoff exponent, which is smaller. File 26 §12 had found this; the correction had not been applied. | Corrected in file 22. |
| File 22 summary: "Everything else is not identifiable" | A universal negative. The file proves non-identifiability for listed classes under listed nulls, not completeness of the table. | Replaced by "Nothing else is shown to be identifiable here". |
| File 22 summary row "amplitude above `σ n^{-1/4}` with `σ` pinned independently" | Needs `σ²` known to relative precision about `n^{-1/2}` (1e-4 at `n = 1e8`). No way to obtain that from one checkpoint is given, so the row is conditional on side information nobody has. | Condition written into the table. |
| File 22, rotation "makes per-dimension energies equal" | Contradicted by the file's own check: P8 ratio 1.35-1.98 on 7 of 8 models against a registered 2. | Reworded; marked weak. |
| Proposition 23.1 and the sentence after it: "unit permutation reduces a position-coded mark to chance" | True only for the part of the mark on permuted axes. Attention matrices, embeddings and the residual axis are untouched. File 34 measures owner z from 9 to 4735 after permutation alone for every fixture except `order`. | Narrowed in file 23, in the text and in the summary table. |
| Theorem 23.7 (no blind certificate of removal) | Only the first clause is proved. The second uses 23.5, which assumes an aligning verifier with no rejection radius and directions to other copies uniform given the displacement. | Scope note added. |
| File 23 summary: removal without detection "is possible exactly for" gauge-confined marks | "Exactly" asserts that no other mark can be removed blind at no cost. Not proved. | Reworded to "is shown here only for". |
| File 31, "permutation as a watermark limit" | Cited a file 36 that does not exist. | Points to file 34. |
| File 42 L2: "`Q = P` exactly" for a mark in neuron order | Needs the written order to be keyed and independent of the weights. An order that is a function of the weights is visible; both canonicalisers in the repository sort by a function of the weights, so a canonicalised file is recognisable as canonicalised. | Assumption written into file 42. |
| File 42 L1 (`TPR - FPR <= TV`) and file 21 Theorem 21.3 | No gap found. Note for readers: every impossibility here is relative to a null family `𝒫0` that the authors choose. §5 shows that the practical difficulty is the opposite one: real clean checkpoints are far outside any smooth null. | None. |

Not checked line by line: file 20's symmetry table beyond the numerical check P12 (pass on two
models); the constants in file 23's cost-ratio formulas (only evaluated through `theory_bounds`).

## 5. The blind detectors on clean and benignly processed checkpoints

### 5.1 Public checkpoints the authors did not use

    # per repository: snapshot_download(repo, revision, allow_patterns=["*.safetensors","*.json"])
    llmscan run watermark.blind_stat_detect model=<dir> details=true

Selection: public models up to 3B parameters chosen by the reviewer, excluding every
repository named in file 33; one list, written before the first score (file time 18:34, first score 18:35),
scored in one sequential run, no model dropped after scoring. 31 chosen, 3 skipped before scoring (two with no safetensors weights, one of 7.9 GB). Five models from file 33 were rescored as a check and gave the
verdicts printed there.

| Model | Revision | Verdict | Pooled z (bit 0, bit 1) | Power |
|---|---|---|---|---|
| unsloth/gemma-3-270m-it | 23cf460f6bb1 | **watermark-evidence** | -32.3, 23.2 | 26.8 |
| unsloth/gemma-3-1b-it | 5b11413a10db | **watermark-evidence** | -447.3, -70.1 | 73.1 |
| h2oai/h2o-danube2-1.8b-base | a038fb5d19a0 | **watermark-evidence** | -7.7, -6.2 | 129.1 |
| HuggingFaceTB/SmolLM-135M-Instruct | b5f4b394abe6 | no-evidence | -0.4, -0.4 | 32.4 |
| HuggingFaceTB/SmolLM-360M-Instruct | f208704b329b | no-evidence | -1.0, -1.9 | 56.0 |
| HuggingFaceTB/SmolLM-1.7B-Instruct | e2384271b5d4 | no-evidence | -1.9, -3.0 | 127.3 |
| HuggingFaceTB/SmolLM2-1.7B-Instruct | 31b70e2e869a | no-evidence | -0.6, -3.0 | 126.6 |
| KingNish/Qwen2.5-0.5b-Test-ft | 7917c64eeab3 | no-evidence | -3.0, -0.8 | 8.1 |
| LiquidAI/LFM2-1.2B | 40f3da0d0164 | no-evidence | -7.6, -7.9 | 101.6 |
| PleIAs/Pleias-350m-Preview | f175e52d0411 | no-evidence | -1.9, 1.7 | 53.6 |
| Qwen/Qwen2.5-Coder-1.5B | df3ce67c0e24 | no-evidence | -1.3, -1.7 | 114.6 |
| Qwen/Qwen2.5-Coder-1.5B-Instruct | 2e1fd397ee46 | no-evidence | -0.3, -2.3 | 113.5 |
| Qwen/Qwen3-Embedding-0.6B | 97b0c614be4d | no-evidence | -1.5, -1.4 | 66.2 |
| Qwen/Qwen3-Reranker-0.6B | e61197ed4502 | no-evidence | -0.5, -0.4 | 64.7 |
| deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B | ad9f0ae0864d | no-evidence | -1.2, -0.9 | 114.7 |
| EleutherAI/pythia-1b-deduped | 7199d8fc61a6 | no-evidence | -5.2, 0.8 | 11.5 |
| ibm-granite/granite-4.0-1b | 6a7381ba1f54 | no-evidence | -2.0, -4.1 | 115.6 |
| ibm-granite/granite-4.0-h-350m | 3b17b717b8f2 | no-evidence | -0.1, -2.1 | 50.0 |
| microsoft/phi-2 | 810d367871c1 | no-evidence | -8.1, 3.0 | 20.4 |
| stabilityai/stablelm-zephyr-3b | fe1fd5e36ccb | no-evidence | -2.3, -4.7 | 157.0 |
| EleutherAI/pythia-410m-deduped | c4fc8d586d62 | insufficient-evidence | -3.6, 1.3 | 7.0 |
| Felladrin/Llama-160M-Chat-v1 | 3701ea6a1d2f | insufficient-evidence | 0, 0 (mixed grid) | 0 |
| amd/AMD-Llama-135m | 9a224a07b9b0 | insufficient-evidence | 0, 0 (mixed grid) | 0 |
| apple/OpenELM-450M | b53a9c5a731d | insufficient-evidence | 0, 0 (mixed grid) | 0 |
| HuggingFaceTB/SmolLM3-3B | a07cc9a04f16 | insufficient-evidence | -6137.3, -169.0 | 181.5 |
| Qwen/Qwen2.5-1.5B | 8faed761d45a | insufficient-evidence | -4417.1, -5.3 | 114.3 |
| tiiuae/Falcon3-1B-Instruct | 28ba2251970a | insufficient-evidence | -11.1, -35.5 | 140.7 |
| unsloth/Llama-3.2-1B-Instruct | 5a8abab4a5d6 | insufficient-evidence | -3272.4, -1.8 | 107.1 |

Result: `watermark-evidence` on 3 of 28 (exact binomial 95% interval 2.3% to 28%), `no-evidence`
17, `insufficient-evidence` 8. What fired:

- gemma-3-270m-it: pooled pair z on bit 1 (23.2, threshold 5), and 3 single tensors (largest
  `model.layers.6.mlp.down_proj.weight`, z 40.5; threshold 7).
- gemma-3-1b-it: 24 single tensors (largest `model.layers.25.self_attn.o_proj.weight`, z 253.7)
  and two role groups.
- h2o-danube2-1.8b-base: 22 single tensors (largest `model.layers.18.mlp.gate_proj.weight`,
  z 33.5). Reported p 1.2e-243.

Limits of this result. Nobody is known to have watermarked these files, but the reviewer cannot
prove they are unmarked; they are "public releases with no claimed mark", the same standard
file 33 uses. The two Gemma files are third-party mirrors (the publisher's repositories are
gated). Five of the 28 derive from Qwen2.5 and five are SmolLM-family, so the number of independent
training pipelines is well below 28. The cause of the positive single-tensor pair
statistics in these three models was not established.

### 5.2 Benign processing of unmarked SmolLM2-135M

    llmscan run compress.quantize model=models/SmolLM2-135M grid=<grid> out=<dir>
    llmscan run compress.prune    model=models/SmolLM2-135M sparsity=<s> out=<dir>
    llmscan run watermark.blind_stat_sanitize model=models/SmolLM2-135M out=<dir> [low_bits=.. permute=.. noise=..]
    llmscan run watermark.blind_stat_detect model=<dir> details=true

The table, with the sub-test that fires in each row, is in the addendum of
[33](33-blind-stat-clean-zoo.md). Summary: `watermark-evidence` for `int8_row`, `int4_row`,
`q8_0`, `q4_0`, `nf4`, `int8`, pruning at 0.3 and 0.5, and the sanitiser with `low_bits` 1 or 3;
`no-evidence` for `f16`, `bf16`, pruning at 0.1, permutation only and 1% noise only; the
for `grid=int8` the detector raised `TypeError` at `ea62618` and, after the formatting fix merged
from the integration branch (`c601381`), returns `watermark-evidence` (pooled z -83.3, 771.2:
bit 1 only). All 211 large tensors are classed as native 16-bit
grid in every case, so the grid test gives no warning. NLL changes on a 132-token passage:
`q8_0` +0.006, `int8_row` +0.018, sanitiser -0.002 nats per token, so three of the flagged files
are functionally near-identical to the clean model.

Mechanisms, measured where stated:

- Pruning: serial test only (14 tensors at 0.3, 64 at 0.5; pair statistics stay below 2.4).
  In `model.layers.7.self_attn.q_proj.weight` at sparsity 0.3, 29.9% of entries are stored
  zeros; the lag z of the lowest bit is 2.2 before, 25.1 after, and 2.1 after when zeros are
  excluded; the lag z of the zero indicator itself is 100. Zeros per column range from 22% to
  75%. The detector reads the low bit of code 0 as data.
- Integer and codebook grids: pair and serial tests. Serial z in the same tensor is 24.4
  (`int8_row`), 20.2 (`q8_0`), 217 (`q4_0`) and does not fall when zeros are excluded, so here
  the cause is the lattice, not zeros.
- Sanitiser: pooled pair z 29.9 at estimated overwrite rate 0.92, five role groups. Randomising
  the lowest bit is exactly the signature the pair test is built to find.
- Also seen with the reviewer's own (not the toolkit's) scalar scaling by 0.9, by 1.03 on the
  `down_proj` and `o_proj` matrices, and merges with the Instruct model at 10% and 50%: `insufficient-evidence`,
  pooled z -88 to -5364. These behave as file 33 says merges and rescaling do.
- Stochastic rounding of float32 weights to bf16 (reviewer's own): `no-evidence`.

### 5.3 What the null hypothesis excludes

The p-value is `_p_upper(top, tests)`: a Gaussian upper tail of the largest z, multiplied by
the number of tests. The z scores are standardised under this model: inside a binade, the
count of values per 16-bit code is a smooth function of the code with Poisson scatter, apart
from an excess of even codes; and the lowest bits of neighbouring stored values are
independent. `ASSUMPTIONS` in `detect.py` states the first part in words.

So the null is "the low bits are what rounding smoothly distributed weights to this grid
leaves". It is rejected by a low-bit watermark and equally by:

1. any lattice coarser than the float grid (integer quantisation, NF4, codebooks, weights that
   were once int8 or int4);
2. exact zeros or other repeated codes in a spatial pattern (pruning, masks, tied or untrained
   rows);
3. any rewrite of low bits for any reason (the sanitiser, privacy noise below the last bit);
4. unknown properties of some training or export pipelines (Gemma 3, Danube 2).

It is not rejected by (file 32 and §6): marks that keep the pair counts (plus-or-minus-one
embedding, dithered QIM, Gaussian spread spectrum, rank-one and projection marks), marks in
tensors that are not tested (vocabulary matrices, vectors), function-preserving
reparameterisations, and sparse marks.

Consequences for the written record, all applied:

- `watermark-evidence` is a statement about low-bit statistics, not about a watermark. The
  verdict name and the p-value overstate it. The reviewer did not rename or retune anything;
  that is for the coordinating session.
- "0 of 68 clean checkpoints flagged" (files 33, 35, INDEX) is an in-sample figure for 57 and a
  0-of-11 figure for the held-out part. With the reviewer's 28: 3 of 39 not used for tuning
  (95% interval 1.6% to 21%).
- "Integer-quantised checkpoints are outside this detector" holds only while integers are
  stored as integers.
- Multiple comparisons: the Bonferroni factor in `_p_upper` covers the number of tests inside
  one checkpoint. Nothing covers the choice of thresholds after seeing 57 clean models, or the
  four separate ways to reach a verdict.

### 5.4 The functional detector

    llmscan run watermark.blind_func_scan model=<dir>

Run on the 19 checkpoints still on disk (the larger ones had been removed for space) and on
eight processed copies of SmolLM2-135M. Eleven of the 19 are not in file 41's batch lists; the
gauge gave a verdict on 7 of those.

- `h2oai/h2o-danube2-1.8b-base`: **watermark-evidence**, gauge score 1.42: "layer 23: median
  log(|up|/|down|) = +0.756, +0.710 from this model's other layers".
- The other 18: `no-evidence` or `insufficient-evidence`. Highest clean scores below the limit:
  gemma-3-1b-it 0.94, gemma-3-270m-it 0.60, SmolLM-360M-Instruct 0.55.
- Quantised (`int8_row`), pruned (0.3), sanitised, scaled by 0.9, merged 50% and bit-1-marked
  copies of SmolLM2-135M: `no-evidence`, gauge 0.243 to 0.252, the clean value. The gauge is a
  ratio of norms and is insensitive to these.

1 of 7 is compatible with file 41's own bound (0 of about 12 distinct, upper bound 22%) and
with its remark L7 that a benign process treating layers unequally is flagged. It is a second
case next to `Aculi/Tinyllama-2B`; whether this model is a merge was not checked. The
attractor probe was not rerun.

## 6. Reviewer attacks

All on SmolLM2-135M unless stated; written by a reviewer script that edits stored 16-bit codes
or float32 values and writes bf16 safetensors. Owner checks use the reviewer's key `rev-key`
and a wrong key `other`. NLL change is on the same 132-token passage as §5.2, so differences
below about 0.01 nats are noise.

### 6.1 New marks

| Mark | Payload read by owner (bit error, wrong key) | NLL change | `blind_stat_detect` | `blind_func_scan` |
|---|---|---|---|---|
| Keyed bits in the lowest bit of the vocabulary matrix only | 28,311,552 bits; 0.0; 0.500 | -0.005 | **no-evidence** (1.0, -1.5; same as clean) | not run |
| Same on pythia-70m (two vocabulary matrices) | 51,345,945 bits; 0.0; 0.500 | -0.001 | insufficient-evidence (power 1.7, as for clean pythia-70m) | not run |
| Keyed bits in the lowest bit of every tensor under 100,000 elements (61 normalisation vectors) | 35,136 bits; 0.0; 0.503 | -0.007 | **no-evidence** (1.0, -1.5) | not run |
| Keyed bits in bit 1 of every large tensor | 134,479,872 bits; 0.0; 0.500 | +0.005 | watermark-evidence, through pooled z on bit 1 only (9.5, 60.7); no tensor localised | no-evidence |
| Keyed bits in bit 2 of every large tensor | 134,479,872 bits; 0.0; 0.500 | +0.046 | watermark-evidence (16.4, 8.3; three role groups) | not run |
| Parity push: 25% of keyed positions moved to the adjacent odd code | no owner reader written | +0.0002 | watermark-evidence (1450.9, -1.5; 90 tensors) | not run |
| Attention heads rescaled by keyed powers of two (key rows times 2, query rows times 0.5; function-preserving) | no owner reader written; 46 tensors changed, NLL identical | 0.000 | **no-evidence** (0.9, -1.5) | **no-evidence** (0.243) |
| Keyed scaling of each row of every MLP `down_proj` by 1 ± 0.005 (not function-preserving) | no owner reader written; 30 tensors changed | +0.0007 | **no-evidence** (-0.9, -2.7) | **no-evidence** (0.243) |

Reading. The detector finds dense rewrites of a low bit plane in the tested matrices, as file 32
says. It does not count vocabulary matrices or vectors as evidence. For the marked vocabulary matrix
it does compute a score (`anomaly.ungrouped`, 18.4, absent on the clean file) and attaches a
note, but the verdict stays `no-evidence`. A 28-million-bit keyed payload sits there: the
vocabulary matrix is 21% of this model's parameters.
Power-of-two scaling is exact in floating point, leaves every mantissa unchanged and is outside
both detectors; the gauge test of file 41 covers MLP up/down balance only, and attention-head
scale is a further gauge channel it does not measure.
The bit-2 result shows the pair test responds two planes above the one it models. For the three
marks without an owner reader, "missed" means only that a keyed change went unseen; it is not
shown that a robust reader exists for them.

### 6.2 Benign transformations

| Transformation (reviewer's implementation) | NLL change | `blind_stat_detect` |
|---|---|---|
| int8, per-row symmetric, dequantised to bf16 | +0.018 | **watermark-evidence** (127.7, 88.2; 58 tensors pair, 208 serial) |
| int4, per-row | +1.48 | **watermark-evidence** (1474.9, 1284.4) |
| magnitude pruning 30% per tensor | +0.96 | **watermark-evidence** (serial, 14 tensors, p 2.0e-136) |
| all weights times 0.9 | +0.25 | insufficient-evidence (-1394.7, -18.0) |
| every `down_proj` and `o_proj` matrix times 1.03 | -0.001 | insufficient-evidence (-87.8, -29.0) |
| linear merge with SmolLM2-135M-Instruct, 10% | -0.009 | insufficient-evidence (-1068.0, -0.6) |
| same, 50% | -0.024 | insufficient-evidence (-5363.9, -4.4; one peer anomaly) |
| stochastic rounding float32 to bf16 | +0.0002 | no-evidence (0.6, -1.3) |
| weight decay step (times 1 - 1e-3) then bf16 | 0 | no-evidence; the file is unchanged, because the factor rounds back to the same bf16 code. Not a test. |
| all weights times 0.9, pythia-70m | +0.55 | insufficient-evidence (-406.4, 3.8; power 3.2) |

The reviewer's int8, int4 and pruning agree with the toolkit's own `compress.*` operations
(§5.2), so the false positives do not depend on one implementation. Fine-tuning was not run by
the reviewer; file 33 covers publisher fine-tunes, and KingNish/Qwen2.5-0.5b-Test-ft in §5.1 is
a third-party fine-tune with `no-evidence`.

## 7. Claims table

One row per research claim or per group of claims of the same kind in one file. "Repro" is the
command the file gives. Verdicts: S supported, SC supported with caveat, NS not supported,
CC could not check. "Rerun" says whether the reviewer reran it (§3, §5, §6).

### Integrity and literature (files 05, 10, 11, 12, g1)

| # | File | Claim | Label | Repro | Logic check | Rerun | Verdict |
|---|---|---|---|---|---|---|---|
| 1 | 05 | 46 benign checkpoints, 2 with a medium or high finding (4.3%); derived benign 0/26 | Preliminary | `scripts/integrity/evaluate.py` | Thresholds were adjusted after the first run on the same models (14.9% before); the file says so and calls the rate optimistic. 2/46 has a 95% interval of 0.5% to 15%. No held-out benign set. | three benign cases, 0 alerts (§3.3) | SC: in-sample rate only |
| 2 | 05 | Injected changes: 54/74 derived detected; scale, noise, rank-one at 3x found on both bases (H2) | Preliminary | same | Fixtures by the detector's authors; two base models. | no | CC |
| 3 | 05 | `bf16-edit-rounded` missed on both bases (H4) | Preliminary | same | A stated miss; consistent with file 31. | no | CC |
| 4 | 05 | `spectral.shared_null_direction` is not a general abliteration detector: 0/46 benign, 12/16 third-party models missed (H3) | Negative | same | Negative result, reported against the authors' interest. | no | CC |
| 5 | 05 | `compare.claim abliteration` is not reliable | Negative | same | As 4. | no | CC |
| 6 | 10 | Statements about the published literature | Established | citations | Primary sources were not reread by the reviewer. File 10 itself tags many citations `[abstract]` (only the abstract was checked) or `[memory]` (recalled, not re-read); `Established` on those rests on unverified citations. | no | CC |
| 7 | 11 | `uchida` and `greedy_residuals` direct embedding: 256/256 after int8, int4, 20% and 50% pruning, 10% noise, fine-tuning; lost under FFN permutation (`uchida` 127/256) and 90% merge | Reproduced (commands) / Preliminary (schemes) | `watermark.scheme_bench`, `scheme_embed`, `scheme_verify`, `scheme_attack` | One model, one key, one layer, one seed (stated). Clean and wrong-key controls present. Predictions were registered before runs. "Robust to int4" is at perplexity 45 against 20, and "robust to 50% pruning" at perplexity 1198: the mark outlives the model. | `uchida`: marked, clean, wrong key, int4, two perplexities | S for the cells rerun; SC for robustness wording |
| 8 | 11 | `emmark`, `invariants`, `instructional` rows | same | same | `instructional` wrong-key row is 10/10: the key does not gate the response, so that row is not a wrong-key control (the file's "Verifier corrections" discusses verifier versions). The verifiers were revised after first results. | no | CC |
| 9 | 11 | Train-time `greedy_residuals` did not embed (120/256 vs clean 114/256) | Negative in text | `scheme_bench ... mode=train` | Reported failure. | no | CC |
| 10 | 12 | Open problems G1-G14 | none | - | Not claims. | - | - |
| 11 | g1 | Directional ablation on Qwen2.5-0.5B-Instruct: refusals 57/64 to 5/64 | Reproduced (of Arditi et al.) | `modify.direction_extract`, `modify.ablate` | 64 prompts, one model, one seed; refusal judged by the file's own matcher. | no | CC |
| 12 | g1 | Searched kernel better than uniform on both axes; held-out degradation | Preliminary | `modify.ablate_search` | Search split and held-out split are separated, and the held-out number is reported. | no | CC |

### Theory (files 20-28)

| # | File | Claim | Label | Repro | Logic check | Rerun | Verdict |
|---|---|---|---|---|---|---|---|
| 13 | 20 | Function-preserving symmetries of the released format (permutation, SwiGLU scaling, RoPE-commuting maps, residual rotation) | Established / Preliminary (proof) | `watermark.theory_symmetries` | P12 pass on two models, logits move by at most 1.8e-4 on a scale of 35. | yes | S |
| 14 | 21 | Theorem 21.3: blind detection of a dense additive mark needs amplitude above about `σ n^{-1/4}`; keyed verifier works far below | Preliminary (proof) | `theory_bounds`, `theory_checks` (P2) | Proof sound for the Gaussian null family it assumes. File 27 already records that on stored 16-bit weights a detector beats the bound because the real null is not Gaussian. | yes (P2) | SC: holds for the assumed null, not for stored checkpoints |
| 15 | 21 | Corollary 21.2b: a perfectly undetectable fingerprint always exists | Preliminary (proof) | none | See §4: cost, storage and robustness limits were unstated. No experiment. | no | SC |
| 16 | 21 | Corollary 21.2c: encrypted payload in uniform low bits is undetectable | Preliminary (proof) | `theory_channels` (P1) | Conditional on the channel being uniform. P1 fails on Qwen2.5-0.5B (0/169 uniform), so the premise is false for some clean models; files 25 and 27 say so. | yes | SC |
| 17 | 21 | Proposition 21.5: sub-threshold low-rank marks cannot be found from the spectrum | Established | `theory_checks` (P5) | Wording corrected (§4). Registered check fails; real-matrix check 6/7 on SmolLM2. | yes | SC |
| 18 | 22 | Proposition 22.2: structured payload in a uniform channel is detectable at rate `e^{-nd}` | Established | `theory_checks` | Exponent statement corrected (§4). | no separate check | SC |
| 19 | 22 | Summary table of identifiable situations; "everything else is not identifiable" | Preliminary | - | Completeness not proved; one row needs unavailable side information; rotation row contradicted by P8. Corrected. | P8 yes | NS as first written; S as corrected |
| 20 | 23 | Proposition 23.1: symmetry re-randomisation removes nothing from an aligning verifier | Preliminary (proof) | `theory_checks` (P9) | Sound. P9: 100% of neurons matched, 0 errors after alignment, on SmolLM2 and Qwen. Alignment was tested on an unmodified permuted copy only. | yes | S |
| 21 | 23 | "Unit permutation reduces a position-coded mark to chance" | text | file 34 | Too wide (§4). | file 50 permute row: sign 0.448, LSB 0.505, spread 0.0002 at fixed index; 1.000 after alignment | NS as first written; S as corrected |
| 22 | 23 | Theorem 23.2 and cost ratios: noise removal of a keyed mark costs the attacker far more capability than the embedder | Preliminary (proof) | `theory_bounds`, `theory_leak` (P3) | P3 cost: -0.0003 vs +23.9 nats. One amplitude, 1024 tokens. | yes | S, at one operating point |
| 23 | 23 | Theorem 23.7: no blind certificate of removal | Preliminary (proof) | - | First clause proved; second conditional (§4). | - | SC |
| 24 | 23 | Removal without detection possible "exactly" for gauge-confined marks | Speculation | - | "Exactly" unproved; corrected. | - | NS as first written |
| 25 | 24 | P1-P18 registered before experiments | Registered | git history | Commit order not audited by the reviewer beyond the file dates stated in the text. | no | CC |
| 26 | 25 | P1-P12 outcomes on three models, with P1, P4a, P5, P8 Negative | Preliminary / Negative | §3.1 | Outcomes reported faithfully, failures included. Several passes are by construction (§3.1). | yes | S |
| 27 | 26 | Earlier review: 3 statements wrong as used, 1 not proved, corrections applied | Review | - | Its §12 correction (Chernoff-Stein) had not been applied; now applied. | - | SC |
| 28 | 27 | Red team: blind detectors beat 21.3 and 21.2c on stored 16-bit weights; P5 confirmed | Preliminary | scripts not in the repository | The file states it is not reproducible from the repository. | no | CC |
| 29 | 28 | Held-out replication on five models and GGUF builds | Preliminary | output files not in the repository | As 28. | no | CC |

### Blind statistical detector (files 30-35)

| # | File | Claim | Label | Repro | Logic check | Rerun | Verdict |
|---|---|---|---|---|---|---|---|
| 30 | 30 | Hypotheses H1-H8 written before code | Pre-registered | git history | Thresholds were not registered; they were set later on the zoo of file 33 (file 32 says so). So the hypotheses are pre-registered and the decision rule is not. | no | SC |
| 31 | 31 | Pair-test power formula and "LSB matching is invisible to a first-order pair test" | Established / Preliminary | file 32 | Standard steganalysis; consistent with file 32's measurements. | no | S (logic only) |
| 32 | 32 | Dense LSB replacement at rate 1 and 0.5 detected on BF16 hosts; rate 0.1 and 4-tensor marks missed | Preliminary | `python -m llmscan.watermark.blind_stat.bench fixtures`, `score` | Detection is real against the host's own clean file. Because the same verdict is produced by benign processing (§5), "detected" is not evidence that a positive call on an unknown file is a watermark. Reviewer's dense bit-1 and bit-2 marks are detected, vocabulary and vector marks missed (§6). | reviewer marks only | SC |
| 33 | 32 | Repeated identifier localised on 4 of 4 hosts "with no unmarked tensor flagged" | Preliminary | same | True on the unprocessed hosts used. On a pruned or dequantised host the serial test flags 14 to 210 unmarked tensors (§5.2). | no | SC |
| 34 | 32 | LSB matching, dithered QIM, rank-one, projection, Gaussian spread spectrum, neuron order: not detected | Negative | same | Negative results against the detector; consistent with §6. | Uchida and unit-order files: `no-evidence` | S |
| 35 | 32 | Decision rule: `watermark-evidence` "only when pair or serial statistics pass fixed thresholds" | description | code | Omits that the second-bit statistic decides too (§2 item 2). Column header "serial" was wrong. Corrected in files 32 and 33. | yes | NS as first written |
| 36 | 33 | No clean checkpoint called `watermark-evidence`: 0/57 development, 0/11 held out; upper bound 24% | Preliminary | `bench zoo` | The file itself says in-sample and gives the bound. The bound was the right caution: 3/28 on new models. | yes, 28 new models | NS as a statement about clean checkpoints in general; S as a count on that zoo |
| 37 | 33 | Integer-quantised checkpoints are outside this detector | Negative | - | Only while stored as integers (§5.2). | yes | NS as first written |
| 38 | 33 | A negative pooled pair statistic (rounding, merge signature) never counts as evidence | text | - | True for the pooled bit-0 statistic. All three new false positives have a negative pooled bit-0 statistic and are flagged through single tensors or bit 1. | yes | SC |
| 39 | 34 | One-bit randomisation removes every LSB-domain fixture (owner z to below 2) at NLL change within 0.005 | Preliminary | `bench removal` | One host, one key, the author's fixtures. The sanitised file is itself flagged (§5.2), which the file did not say. | one fixture: `lsb_replace` at rate 1 removed (owner z 11596.55 to -3.28); marked and sanitised files both `watermark-evidence` | S for that cell; SC overall |
| 40 | 34 | Spread-spectrum, projection and rank-one fixtures survive every sanitiser; QIM survives one-bit randomisation | Negative | same | Negative against removal; plausible and consistent with file 23. | no | CC |
| 41 | 35 | "Found 17 of 52 development marks, none in 8 of 13 families, abstaining on about half of clean public models" | Preliminary | files 32, 33 | Arithmetic not recounted by the reviewer. False positives added. | no | SC |

### Functional detector and limits (files 40-42)

| # | File | Claim | Label | Repro | Logic check | Rerun | Verdict |
|---|---|---|---|---|---|---|---|
| 42 | 41 | Gauge v2: 0/19 on batch 3 (about 12 distinct weight sets; upper bound about 22%); v1 failed at 3/20 | Preliminary / Negative | `experiments/heldout.py batchN.txt` | Honest: v2 was designed on batch 2, which is marked as no longer held out; batch 3 duplicates are counted. | 7 new evaluable models: 1 flagged | S; new false positive added (§5.4) |
| 43 | 41 | Permutation mark invisible; Uchida-style and spread-spectrum marks not detected by any structural test | Negative | `blind_func_scan` | Consistent with symmetry. | unit-order file: `no-evidence`, score identical to clean | S |
| 44 | 41 | Attractor probe finds the naive trigger fingerprint (0.369) and misses the one trained with negatives (0.037); v1 flagged clean Gemma 3 270M; v2 has no held-out false-positive measurement | Preliminary / Negative | `watermark.blind_attractor` | One fixture each. Limit 0.15 set after seeing the clean values (stated). | no | CC |
| 45 | 42 | L1, L2, L7, L8 (limits) | Established / Preliminary | - | L2 needs a keyed, weight-independent order (§4). | - | SC |
| 46 | 42 | L3, L4: gauge marks removable without detection; removal defeats only positional verifiers | was Original | file 41 E4 | Reproduced by nobody else: relabelled Preliminary. Logic agrees with file 23 and with the file 50 permute row rerun here. | indirectly | SC |
| 47 | 42 | L5, L6: sub-spread value marks invisible; noise removal a losing trade (z 129 at perplexity 10,000) | Reproduced | file 41 E5-E7 | "Reproduced" here means the author reran a literature idea on the author's own fixture, one model. | no | CC |

### Removal, non-weight channels, collusion (files 50, 60-64)

| # | File | Claim | Label | Repro | Logic check | Rerun | Verdict |
|---|---|---|---|---|---|---|---|
| 48 | 50 | Per-transform table on pythia-70m, Qwen2.5-0.5B, TinyLlama: permutation takes fixed-index verifiers to chance and aligned verifiers back to 1.0; spectral fixture untouched by permutation | Preliminary | `python -m llmscan.watermark.blind_removal.experiment --model .. --corpus .. --work .. --out ..` | Wrong-key null rows present. Fixtures are the author's own, not published schemes (stated). 8 windows of 512 tokens. | pythia-70m, first 12 rows and wrong-key row: all printed digits match (§3.2) | S for the rows rerun |
| 49 | 50 | Four arguments about what symmetry randomisation and one-checkpoint identifiability imply | were Original / Established | - | Not reproduced by another session, not in the literature as stated: relabelled Preliminary; "exactly two sets" narrowed. | - | NS as first labelled |
| 50 | 60 | H1-H11 written before experiments | Pre-registered | git history | H6, H7, H10 were tested in a different form; files 63 and 64 say so. | no | SC |
| 51 | 61 | Census of identifier channels outside weight values; scrub removes 11 of 13 directory channels; two scrub failures (`template_comment`, `unknown_json_key`) | Preliminary / Negative | `watermark.forensics.scan`, `.scrub`, `.plant`, `.verify` | Failures reported. Novelty statement correctly labelled Speculation. | `forensics.scan` on one file only | CC |
| 52 | 62 | Unit order carries 421,474 bits on SmolLM2-135M at max logit change 2.25e-4; canonical forms of two marked copies and the original are byte-identical; the single-copy scanner does not see it | Preliminary | commands in the file | Canonicalisation works here because the fixture only permutes. An owner who keeps the original can still realign value marks (file 23.1). Outputs are not bit-identical (stated as Negative). | yes | S |
| 53 | 63 | Tardos-coded fixtures trace all colluders at c <= 8, length 4096; minority vote defeats fair-bit codes (0/4, 0/8) and not the bias-based code | Reproduced / Preliminary | `python -m llmscan.watermark.collusion.experiments`, `collusion.simulate` | One model seed for model runs; four seeds for the no-capability runs. Fixtures and reader by the same author (stated). | simulation, c = 8 and c = 2 | S for the simulation rows rerun; CC for model runs |
| 54 | 63 | Required length grows about as c^1.67 for interleaving | Reproduced (H8, coarse) | `collusion.simulate` | Four points on a power-of-two grid, 20 trials, 200 users. Tardos' bound is c^2 log(n/eps); an exponent fitted to four coarse points does not distinguish 1.67 from 2. | no | SC: "Reproduced" is too strong for the exponent |
| 55 | 63 | Accusation threshold is optimistic: innocent accused in 3 of 480 trials at a 1e-3 target | Preliminary | same | Reviewer saw 1 of 40 at c = 2 and 0 of 40 at c = 8. 4 of 560 in total, probability 0.003 if the per-trial rate were 1e-3. Supports the file's remark; the false-accusation rate of the tracer is not controlled at its stated level. | yes | S |
| 56 | 64 | A bf16 fingerprint at delta = 0.0005 is still traced (9.66 times threshold) at +0.0006 nats | Preliminary | `collusion.experiments` | One model, one seed per point (stated). | no | CC |

### User-facing text

| # | File | Claim | Logic check | Verdict |
|---|---|---|---|---|
| 57 | `README.md` | The toolkit "ranks suspicion; it never certifies a model clean" | Consistent with every detector's Evidence text. | S |
| 58 | `REPORT.md` | False-positive table for gauge and attractor; "No quantized checkpoint was evaluated for false positives" | Matches file 41. §5.4 adds one false positive and shows quantised and pruned copies of SmolLM2-135M are not flagged by the gauge. | S |
| 59 | `src/llmscan/watermark/blind_stat/detect.py` docstring | `watermark-evidence` is "a signature no clean checkpoint in the calibration set produces and no ordinary floating-point arithmetic is known to produce"; quantisation gives `insufficient-evidence` | False after §5. Code file: not edited; reported to the coordinating session. | NS |
| 60 | `docs/API.md`, `docs/CLI.md` | `watermark.blind_stat_detect`: "Look for traces of a weight watermark" | Generated from the operation's description; says nothing about false positives. Not edited (generated text); reported. | SC |

### Integrity evaluation rerun (§3.3, referenced from row 1)

    python scripts/integrity/evaluate.py <data dir> --only smol135

Three benign SmolLM2-135M cases completed before the run was stopped (the machine was shared
with other reruns): `finetune-real` highest severity info, `resave-f32` low, `roundtrip-f16`
low; no alert in any. Consistent with file 05's "derived benign 0/26". No injected case was
reached, so nothing in file 05's detection table is confirmed by this review.

## 8. Claims the data supports that nobody had stated

1. **Negative.** The blind statistical detector's positive verdict has no measured positive
   predictive value. On the evidence here, benign causes (dequantised weights, pruning,
   sanitising, three public releases) produce it as readily as the authors' fixtures do.
2. **Negative.** The detector's p-value is not a p-value for "no watermark" (§5.3).
3. **Negative.** The sanitiser cannot be validated with the detector, and its output is flagged.
   A user who sanitises a clean model makes it look marked.
4. **Negative.** Pruned checkpoints: the serial test treats stored zeros as data.
5. **Negative.** `pooled_z[1]`, described as a control, triggers verdicts.
6. **Preliminary.** Tensors without same-role peers (vocabulary matrices) and all vectors are an
   unmonitored channel of at least 21% of parameters on SmolLM2-135M; a full-rate keyed low-bit
   payload there gives `no-evidence`.
7. **Preliminary.** Attention-head scale by powers of two is a function-preserving channel that
   changes no mantissa bit and that neither blind detector measures.
8. **Negative.** Gauge v2 flags `h2oai/h2o-danube2-1.8b-base`.
9. **Preliminary.** The tracer's false-accusation rate exceeds its 1e-3 target in simulation
   (4 of 560 trials across the authors' runs and the reviewer's; probability 0.003 at a true
   rate of 1e-3 per trial).
10. **Negative.** Robustness cells in file 11 at perplexity 45 (int4) and 1198 (50% pruning)
    describe a mark that survives in a model that no longer works; they should not be read as
    robustness at usable quality.
11. The "by construction" checks (P2 synthetic, P3 decoding, P4c) carry no evidence about real
    checkpoints. File 28 says this; file 25's table does not for P3 and P4c.

What would confirm items 1 and 8: a larger set of independently trained public models scored
once with frozen code, and a set of marked files the authors did not make.

## 9. Not reviewed, or not reproducible by the reviewer

- Sealed blind evaluation (`docs/research/blind/`): out of scope, not opened.
- File 10: citations not checked against the papers.
- Files 27 and 28: scripts and outputs are not in the repository.
- File 05: three benign SmolLM2-135M cases rerun, no injected case; Qwen cases and third-party models not rerun.
- File 11: `uchida` only; no fine-tuning, merge, permutation or train-time rows.
- Files 32 and 34: `bench fixtures` and `bench removal` were not completed; one fixture
  (`lsb_replace`, rate 1) was embedded, verified, sanitised and scored by hand instead. The
  fixture detection table of file 32 was not regenerated.
- File 41: attractor probe and experiments E3-E8 not rerun. File 50: Qwen and TinyLlama tables,
  and the pythia-70m rows after `requant-4`, not rerun.
- Files 61, 64, g1: not rerun. File 63: model-level collusion runs not rerun.
- Git history was not audited to confirm that each pre-registration file predates its code.
- Fine-tuning as a benign transformation was not run by the reviewer.
- The review's scripts are not committed; the commands above are sufficient but the reviewer's
  own mark and transformation code (§6) is described, not included.

## 10. Code defects reported to the coordinating session (not fixed here)

1. `blind_stat/detect.py`, `to_evidence`: `TypeError: unsupported format string passed to
   NoneType.__format__` when `pooled_rate` is `None`; reached by
   `compress.quantize grid=int8` on SmolLM2-135M followed by `watermark.blind_stat_detect`.
   Fixed by the coordinating session in `c601381`; with the fix that file is called
   `watermark-evidence`.
2. `to_evidence` uses `max(pooled_z)`, so the bit-1 control statistic triggers
   `watermark-evidence`.
3. The serial test includes stored zeros (and any repeated code) in the low-bit stream.
4. The module docstring and the verdict name claim more than the null supports (§5.3).
5. `bench removal` applies a bit-error rule in `owner_detects` that counts a mark at z = 407 as
   undetected (already noted in file 34).

## 11. Consistency with sealed blind round 1 (added after the round was scored)

Source: [40-blind-round-1](40-blind-round-1.md) at `ff56432`, public aggregates only. The
reviewer did not see per-group tables, labels or fixtures. Files 20-35 and `README.md` were
checked against it.

| File | Claim checked | Round 1 says | Result | Action |
|---|---|---|---|---|
| 21 (Theorems 21.2, 21.3, corollaries) | Blind detection of keyed marks is impossible below an amplitude; `insufficient-evidence` is the usual answer | 1 of 18 detected; 14 to 18 abstentions per method | Consistent. Not a confirmation: failing to detect does not show that detection was impossible for those marks. | none |
| 22 summary table | Listed mark properties are identifiable from one checkpoint | 0 of 8 held-out designs found; `theory_channels` (the 22.2 test) 2 false alarms on 10 controls | Not confirmed; cannot be refuted from aggregates | Note added; stays Preliminary |
| 23, Proposition 23.1 | Symmetry re-randomisation has zero effect on an aligning verifier | Re-permutation: 23 of 26 hidden from the fixed verifier, 16 recovered by alignment, 7 not | Confirmed for 16 of 23; open for 7 (cause sealed) | Note added |
| 23, Theorem 23.2 | Noise removal is a losing trade | 1% noise passes as removal for 5 of 26, int8 grid 9, re-save 6 | Consistent only for the mark class the theorem assumes; fragile marks exist | Scope note added |
| 23, Theorem 23.7 | No blind certificate of removal | Silence of the detectors on the output was a wrong indicator of removal in 5 of 9 to 10 of 13 cases | Consistent in direction; not a test of the theorem | Note added |
| 25, P1 | Low-bit channel classes | As a detector: 1 of 18, 2 false alarms on 10 | The file already calls P1 Negative as a universal claim | Row extended |
| 32 | Fixture detection rates; "No sealed blind checkpoint has been scored yet" | 1 of 18; none of the held-out designs; localisation correct on the one hit | Fixture rates do not generalise; status line was out of date | Status replaced |
| 33 | No clean checkpoint flagged | 0 false alarms on 10 controls, 8 abstained | Consistent; uninformative at n = 10. Does not offset the 3 of 28 in §5.1 | Status extended |
| 34 | One-bit randomisation removes every LSB-domain fixture | Method A (the default sanitiser): 5 of 18 removed, 9 kept, 4 refused | Fixture result stands as a fixture result; does not generalise | Status replaced |
| 35 | "Sealed blind evaluation has not happened"; strongest conclusions | as above | Out of date | Status replaced; conclusion 3 qualified |
| 20, 24, 26-28, 30, 31 | Symmetries, registrations, limits | nothing in the round bears on them, or they agree (31: a blind party cannot certify removal) | Consistent | none |
| `README.md` | "ranks suspicion; it never certifies a model clean"; no watermark-detection rate is stated | - | Consistent | none |

Remarks on file 40-blind-round-1 itself (not edited; for the coordinating session):

1. "A method's own claim that a mark was gone was wrong in 5 of 9 to 10 of 13 cases" (the
   range omits C, 4 of 5). None of the four removal operations makes that claim. `claims_removed` is set by
   `scripts/blind_round.py` as "the combined detector does not say `watermark-evidence` on the
   output". The finding is therefore that detector silence is a bad indicator of removal, which
   every research file already forbids as an inference.
2. For method A the same rule runs the other way: §3.2 and §5.2 show the sanitiser's output is
   often called `watermark-evidence`, so A "claims" few removals for a reason unrelated to
   whether the mark is gone.
3. All false alarms of `combined` (2 of 10) come from `theory_channels`; `blind_stat_detect`
   had none on these 10 controls, with 8 abstentions.
4. "This supports the theory files' position" is fair for the practical conclusion. It is not
   evidence for the theorems: 17 misses or abstentions out of 18 are equally what a weak
   detector on detectable marks would give.
5. The file name shares the number 40 with `40-blind-func-hypotheses.md`.
6. Not checked by the reviewer: any number in the file, since the inputs are sealed.
