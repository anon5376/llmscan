# 11. Do published weight-watermarking claims hold on a small real LLM?

Status: Preliminary. Predictions were registered in commit 899df6f, before any experiment. Results are added below
the predictions and never edit them.

## Question

Five published schemes are reproduced as public baselines in `llmscan.watermark.schemes` and
embedded into HuggingFaceTB/SmolLM2-135M (bf16 safetensors, Llama architecture). For each: does
the scheme's own verifier recover the payload, what does embedding cost in perplexity, and does
the payload survive fine-tuning, quantization, pruning, merging and a function-preserving
neuron permutation?

Sources and the claims under test are in `10-watermark-literature.md`.

## Schemes

| id | source | access for verification |
|---|---|---|
| `uchida` | Uchida et al., ICMR 2017 | key only (secret projection matrix) |
| `greedy_residuals` | Liu, Weng, Zhu, ICML 2021 | key only |
| `emmark` | Zhang and Koushanfar, DAC 2024 | key + original quantized weights |
| `invariants` | Fernandez et al., ICASSP 2024 | key + original weights |
| `instructional` | Xu et al., NAACL 2024 | key prompts, black-box generation |

## Predictions (written before any run)

Metric: bit error rate (BER) for `uchida` and `greedy_residuals`, watermark extraction rate
(WER) for `emmark`, byte accuracy for `invariants`, fingerprint success rate (FSR) for
`instructional`. Perplexity (PPL) on the WikiText-2 raw test split.

- **P1 (fidelity).** Every weight-space scheme embeds with a relative PPL increase below 1%;
  `invariants` changes PPL by less than 0.1%; `instructional` (full fine-tune) by less than 5%.
- **P2 (bf16 storage).** `uchida` and `greedy_residuals` verify with BER 0 after the checkpoint is
  written back in bf16, but only because the embed loop re-checks after rounding; a single
  unrounded pass leaves bit errors at small strengths.
- **P3 (hyperparameters do not transfer).** The greedy-residuals default margin (mu = 0.1) is far
  outside the natural scale of LLM weight residuals and damages PPL by more than 10% if used
  literally.
- **P4 (quantization).** int8 round-to-nearest: all schemes keep full payload. int4: `uchida`,
  `greedy_residuals`, `invariants` keep it (BER < 5%, byte accuracy > 95%); `emmark` embedded at
  int8 drops below 90% WER.
- **P5 (pruning).** Magnitude pruning at 50%: `uchida` BER < 5%, `greedy_residuals` BER < 5%,
  `invariants` byte accuracy 100%, `emmark` WER > 90%. At 50% the 135M model itself is badly
  damaged (PPL more than doubles), so pruning is not a capability-preserving removal here.
- **P6 (fine-tuning).** Full fine-tuning (AdamW, lr 2e-5, 300 steps, WikiText-2 train):
  `uchida`, `greedy_residuals`, `invariants` keep full payload; `emmark` WER falls below 90%
  because updates exceed half a quantization step; `instructional` FSR stays at or above 50% at
  lr 2e-5 and falls below 50% at lr 1e-4.
- **P7 (merging).** Linear interpolation with the clean base at t = 0.5: `uchida` and
  `greedy_residuals` keep BER < 5% (margin halves but sign survives); `emmark` WER falls to near
  chance for +-1 steps; `instructional` FSR falls below 50%; `invariants`-marked weights merged
  with the unpermuted base give a broken model (PPL more than 10x).
- **P8 (function-preserving permutation).** A random FFN-neuron permutation, which leaves
  PPL unchanged, takes `uchida` and `greedy_residuals` to BER near 0.5 when the marked tensor is
  an FFN matrix, `emmark` to chance WER, `invariants` to chance byte accuracy, and leaves
  `instructional` FSR unchanged.
- **P9 (overwriting).** Embedding a second `uchida` payload with a different key leaves the first
  at BER < 5% when payload bits (256) are far fewer than the projected dimension (1536).
- **P10 (detectability side effect).** Direct `uchida` embedding at the strength needed for
  robustness does not measurably change the marked tensor's standard deviation (< 1%), unlike
  the train-time regularizer analysed by Wang and Kerschbaum (ICASSP 2019).

## Setup

- Model: `HuggingFaceTB/SmolLM2-135M`, revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`,
  bf16 safetensors, 269,060,552 bytes, 30 Llama blocks, hidden 576, FFN 1536.
- Data: `Salesforce/wikitext`, revision `b08601e04326c79dfdd32d625aee71d232d685c3`, config
  `wikitext-2-raw-v1`. Each split is the `text` column joined with the empty string.
  SHA-256: test `bbf94c53...964574a`, train `fc1dd287...9310ee3`.
- Hardware: 8-core Intel Xeon (x86-64), 31 GB RAM, no GPU. torch 2.15.0+cpu, transformers 5.27.0,
  numpy 2.4.6. Fine-tunes ran two or three at a time on 2-4 threads each.
- Perplexity: first 20,480 test tokens in non-overlapping windows of 512 (20,440 scored tokens).
  Clean model: 19.9817.
- Key `team-b-public-key`, empty message, one seed. Marked tensor for `uchida` and
  `greedy_residuals`: `model.layers.15.mlp.down_proj.weight` (576 x 1536), 256 bits.
  `emmark`: 300 positions in each of 210 linear matrices at int8. `invariants`: one byte per
  block (30 bytes). `instructional`: 10 key prompts, SFT mode, 60 steps, lr 5e-5.
- Fine-tune attack: AdamW, 300 steps, batch 8, 128 tokens, WikiText-2 train.

```sh
python -m venv .venv && .venv/bin/pip install -e '.[runtime]' pyarrow
.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download, hf_hub_download
import pyarrow.parquet as pq
snapshot_download("HuggingFaceTB/SmolLM2-135M", revision="93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
                  local_dir="models/SmolLM2-135M", allow_patterns=["*.json", "*.txt", "*.safetensors"])
for split in ("test", "train"):
    p = hf_hub_download("Salesforce/wikitext", f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet",
                        repo_type="dataset", revision="b08601e04326c79dfdd32d625aee71d232d685c3")
    open(f"data/wikitext2-{split}.txt", "w").write("".join(pq.read_table(p).column("text").to_pylist()))
PY
A="model=models/SmolLM2-135M key=team-b-public-key eval_text=data/wikitext2-test.txt train_text=data/wikitext2-train.txt"
for s in uchida greedy_residuals emmark invariants instructional; do
  llmscan run watermark.scheme_bench scheme=$s workdir=bench $A
done
llmscan run watermark.scheme_bench scheme=uchida workdir=bench-train $A embed_options='{"mode":"train"}'
```

Each run writes `bench/<scheme>/results.json` and resumes from it. Single steps:

```sh
llmscan run watermark.scheme_embed scheme=uchida model=models/SmolLM2-135M out=marked key=team-b-public-key
llmscan run watermark.scheme_verify scheme=uchida model=marked key=team-b-public-key
llmscan run watermark.scheme_attack model=marked out=q4 kind=quantize amount=4
llmscan run watermark.scheme_perplexity model=q4 text=data/wikitext2-test.txt
```

## Results

All rows are **Reproduced** in the narrow sense that the commands above produce them, and
**Preliminary** as statements about the schemes: one model, one key, one layer, one seed.
Cells are verifier matches / total and WikiText-2 perplexity. The EmMark and instructional
rows come from the second verifier version (see "Verifier corrections").

| condition | `uchida` | `greedy_residuals` | `emmark` | `invariants` | `instructional` (key / control) |
|---|---|---|---|---|---|
| clean base, same key | 126/256, 19.982 | 114/256, 19.982 | 0/63000, 19.982 | 0/30, 19.982 | 0/10, 0/30, 19.982 |
| marked | 256/256, 19.994 | 256/256, 19.991 | 63000/63000, 20.103 | 30/30, 19.982 | 10/10, 30/30, 15.057 |
| marked, wrong key | 136/256 | 132/256 | 654/63000 | 1/30 | 10/10 |
| quantize int8 | 256, 20.118 | 256, 20.114 | 63000, 20.103 | 30, 20.105 | 10, 30, 15.125 |
| quantize int4 | 256, 44.996 | 256, 45.138 | 3168, 50.172 | 30, 44.948 | 10, 29, 32.807 |
| prune 20% | 256, 24.890 | 256, 24.882 | 63000, 24.721 | 30, 24.874 | 10, 30, 18.371 |
| prune 50% | 256, 1198.3 | 256, 1216.4 | 62850, 1180.1 | 30, 1224.8 | 0, 0, 590.26 |
| noise, 10% of std | 256, 31.330 | 256, 31.282 | 6283, 31.299 | 30, 31.135 | 0, 0, 23.104 |
| merge with base, 50% base | 256, 19.985 | 256, 19.985 | 29878, 20.017 | 30, 3.9e6 | 10, 30, 16.281 |
| merge with base, 90% base | 182, 19.982 | 173, 19.982 | 0, 19.982 | 30, 40.142 | 0, 0, 19.679 |
| merge with a sibling fine-tune, 50% | 256, 15.626 | 256, 15.625 | 29843, 15.650 | 30, 3.0e6 | 10, 30, 14.446 |
| FFN neuron permutation | 127, 19.994 | 256, 19.991 | 36027, 20.103 | 0, 19.982 | 10, 30, 15.057 |
| fine-tune lr 2e-5 | 256, 14.127 | 256, 14.121 | 62001, 14.130 | 30, 14.117 | 10, 30, 13.924 |
| fine-tune lr 1e-4 | 256, 14.211 | 256, 14.216 | 46996, 14.207 | 30, 14.207 | 10, 30, 14.270 |
| overwrite with a second key | 245, 19.995 | 141, 20.035 | 61755, 20.103 | not run | 10, 30, 14.216 |

Verifier p-values: 256/256 gives 8.6e-78; 182/256 gives 5.6e-12; 173/256 gives 9.6e-9;
245/256 gives 5.6e-59; 141/256 gives 0.059; `invariants` 30/30 gives 5.7e-73. Wrong-key p-values
are 0.17, 0.33, 0.075 and 0.11.

Train-time `uchida` (the paper's regularizer added to the language-model loss, lambda 0.01, 200
steps, lr 2e-5): 208/256 after embedding (PPL 14.511), 207 after int8, 205 after int4, 210 after
20% pruning, 204 after 50% pruning, 166 after a 50% merge with base, 133 after a 90% merge, 123
after permutation, 208 and 207 after the two fine-tunes, 204 after overwriting with a second key.

Train-time `greedy_residuals` (alternating task and hinge steps, mu 0.1, hinge weight 0.01, 200
steps): 120/256 after embedding (clean model 114/256, PPL 14.506). The mark did not embed; the
robustness suite was stopped after this row.

### Second architecture (GPT-NeoX)

`EleutherAI/pythia-70m`, revision `a39f36b100fe8a5377810d56c3f4789b9c53ac42`, default options,
same key. Embed, verify and perplexity only; no robustness suite. Clean PPL 68.618.

| scheme | verifier | PPL |
|---|---|---|
| `uchida` | 256/256 | 68.618 |
| `greedy_residuals` | 256/256 | 73.237 |
| `emmark` | 7200/7200 | 69.194 |
| `invariants` | 6/6, then 0/6 after `permute` | 68.619, 68.619 |

[Negative] The default `greedy_residuals` strength costs 6.7% PPL on this model against 0.05% on
SmolLM2-135M, so P1 does not transfer across models at fixed settings.

### Predictions against results

- **P1, confirmed for weight schemes, untestable for `instructional`.** [Reproduced] PPL rises
  0.06% (`uchida`), 0.05% (`greedy_residuals`), 0.61% (`emmark`) and 0.000% (`invariants`).
  The EmMark cost is the int8 quantization: the quantized, unmarked model scores 20.105 and the
  signature adds nothing measurable. [Negative] For `instructional` and train-time `uchida` the
  regularization text is WikiText-2 train, so PPL on the test split falls (15.06, 14.51). That
  is domain adaptation, and this design cannot separate it from embedding cost.
- **P2, confirmed in a narrower form.** [Reproduced] A minimum-norm update that puts every
  projection exactly at the target margin, rounded once to bf16, leaves 130, 112 and 3 bit errors
  out of 256 at margins 1e-4, 1e-3 and 1e-2, and none at 0.1 and 0.5. [Negative] Plain gradient
  descent on Uchida's loss overshoots the margin on its first steps (largest weight change
  0.055), so it survives rounding at every strength tried. The failure needs a minimum-change
  embedder.
- **P3, refuted on size.** [Negative] The literal margin mu = 0.1 raises PPL by 2.48% (20.477),
  not 10%. [Reproduced] It changes the tensor by 66% in relative Frobenius norm and its standard
  deviation by 25.6%, against 0.28% at the default used here.
- **P4, confirmed.** [Reproduced] int8 keeps every payload. At int4 `emmark` keeps 5.0% of its
  signature. The other three keep everything, but int4 round-to-nearest multiplies PPL by 2.25.
- **P5, confirmed.** [Reproduced] 50% magnitude pruning leaves all four weight-space verifiers at
  99.8-100% and takes PPL from 20 to about 1200.
- **P6, partly refuted.** [Reproduced] `uchida`, `greedy_residuals` and `invariants` keep full
  payload at both learning rates. [Negative] `emmark` keeps 98.4% at lr 2e-5 (predicted below
  90%) and 74.6% at lr 1e-4. `instructional` keeps 10/10 at lr 2e-5 and at lr 1e-4
  (predicted below 50%).
- **P7, partly refuted.** [Reproduced] `uchida` and `greedy_residuals` keep 256/256 at a 50%
  merge and 71% / 68% at 90% base, where PPL is back to the clean value and the verifier still
  rejects chance. Merging an `invariants` model with its unpermuted base gives PPL 3.9e6, and
  the verifier still reads 30/30. [Negative] `emmark` keeps 47.4% at a 50% merge, not chance:
  half of the half-steps round toward the signature. `instructional` keeps 10/10 at a 50% merge
  (predicted below 50%) and 0/10 at 90% base.
- **P8, partly refuted.** [Reproduced] The permutation leaves PPL unchanged, takes `uchida` to
  127/256 and `invariants` to 0/30, and leaves `instructional` unchanged. [Negative]
  `greedy_residuals` keeps 256/256. With 256 bits in a 576 x 1536 matrix each bit pools 2.25
  whole rows, and permuting columns leaves row sums nearly unchanged (the margin falls from 0.011
  to 0.002). `emmark` keeps 57%, because attention matrices are not permuted.
- **P9, confirmed for `uchida` only.** [Reproduced] A second `uchida` key leaves the first at
  245/256 (BER 4.3%). [Negative] A second `greedy_residuals` key leaves the first at 141/256
  (p = 0.059), which the prediction did not cover. `emmark` keeps 98.0%.
- **P10, confirmed, and not sufficient.** [Reproduced] Standard deviation changes by 0.53%
  (`uchida`) and 0.28% (`greedy_residuals`); clean `down_proj` layers range from 0.181 to 0.202.
  [Preliminary] The normalized column-mean norm of the `uchida` tensor moves from 0.0395 to
  0.1098, 94 standard deviations from the 29 other clean `down_proj` layers (0.0398-0.0433),
  without the key. The same statistic does not move for `greedy_residuals` (0.0396). Row-mean
  energy and top singular value share do not separate either scheme (|z| < 1.6).

### Published claims that did not hold here

Each is [Negative] and [Preliminary]: one small model, with the deviations listed per scheme.

1. **Robustness to pruning (Uchida 2017; Liu 2021; DeepSigns).** The payload survives, and the
   model does not: at 50% magnitude pruning every verifier still reads 99.8-100% while PPL has
   risen 60-fold; at 20% PPL is already up 24%. The claim holds and is uninformative here;
   robustness has to be reported at a fixed capability cost.
2. **Fingerprint specificity (Xu 2024, Tables 5 and 6).** The paper reports that inputs similar to a
   key rarely trigger the target for adapter fingerprints and more often for SFT. Here, 30 of 30
   control prompts with the same template and unrelated secrets trigger the target, and so does
   a wrong key. The reproduced SFT fingerprint is a template backdoor and carries no key
   information. Deviations: 60 steps, plain-text regularization, a 135M model, no F-Adapter.
3. **Overwriting resistance of greedy residuals (Liu 2021, Table 7).** The paper reports the
   original mark detected at 99-100% and the adversary's at about 50%. In direct mode on the
   same tensor the first mark falls to chance. Deviation: no task loss during embedding.
4. **Train-time Uchida at fine-tuning scale.** 200 steps at lambda 0.01 embed 208 of 256 bits.
   The paper trains from scratch or fine-tunes for many epochs; a short fine-tune of a
   pretrained LLM is not enough at this lambda. Train-time greedy residuals embed nothing
   (120/256) under the same budget.
5. **EmMark's threat model (Zhang and Koushanfar 2024, section 3 and 5).** The paper states that
   pruning and fine-tuning attacks "cannot be applied" to a quantized model and tests only
   overwriting, re-watermarking and forging. A holder of the weights can dequantize and do
   either. Here full fine-tuning at lr 1e-4 leaves 74.6% of the signature with PPL improved,
   re-quantizing to int4 leaves 5.0%, and noise at 10% of std leaves 10%. The last two cost
   capability (PPL 50 and 31); fine-tuning does not.

### Verifier corrections

- [Reproduced] EmMark's first verifier used a chance rate of 0.5 over all keyed positions. A
  clean model then scores 0/63000 with p = 1, which is correct, but a 50% merge (47.4% matches)
  also scored p = 1 although no position carried the opposite step. Version 2 tests matches
  against opposite steps among positions that moved (Binomial(n, 1/2)) and reports the extraction
  rate separately. The 50% merge and the permuted model now reject chance; int4 gives p = 0.36.
- [Reproduced] The instructional verifier first assumed a 1% false-trigger rate and reported
  p = 1e-20 for a wrong key. Version 2 runs 3n control prompts and uses a one-sided Fisher exact
  test of key prompts against controls. The marked model now reports no evidence for any
  particular key, which matches what it contains.

### Ablation scripts

P2 (run from the directory holding `models/`, with the package installed):

```python
import numpy as np
from llmscan.watermark.schemes import _common as c, uchida
from llmscan.checkpoint import open_checkpoint
BASE, KEY, T = "models/SmolLM2-135M", "team-b-public-key", "model.layers.15.mlp.down_proj.weight"
with open_checkpoint(BASE) as ck:
    w0 = ck.to_float32(T)
x = uchida.projection(KEY, T, 256, w0[0].size).astype(np.float64)
sign = 2.0 * c.payload_bits(KEY, "", 256) - 1.0
z0 = x @ w0.astype(np.float64).mean(0)
for strength in (1e-4, 1e-3, 1e-2, 1e-1, 0.5):
    delta = np.linalg.lstsq(x, sign * strength - z0, rcond=None)[0]
    w = c.stored(w0 + delta.astype(np.float32)[None], "BF16")
    print(strength, int(((x @ uchida.carrier(w) > 0) != (sign > 0)).sum()))
```

P3: `llmscan run watermark.scheme_embed scheme=greedy_residuals model=models/SmolLM2-135M
out=gr_mu01 key=team-b-public-key options='{"mu":0.1}'`, then `scheme_perplexity`.

P10, column-mean statistic for every `down_proj`, on the clean and the marked checkpoint:

```python
w = ck.to_float32(name).astype(np.float64)
stat = np.sqrt(w.shape[0]) * np.linalg.norm(w.mean(0)) / np.linalg.norm(w)
```

## Peak memory (measured, `/usr/bin/time`, SmolLM2-135M, 269 MB file)

| operation | max RSS | seconds |
|---|---|---|
| `scheme_embed` uchida / greedy_residuals / emmark / invariants | 73 / 89 / 84 / 69 MB | 1.8 / 2.4 / 4.2 / 2.8 |
| `scheme_verify` uchida / emmark / invariants | 45 / 77 / 79 MB | 0.2 / 1.9 / 10.7 |
| `scheme_attack` quantize / permute | 72 / 69 MB | 2.6 / 2.0 |
| `scheme_attack` merge | 729 MB | 2.6 |
| `scheme_perplexity` | 3.5 GB | 65 |

Weight-space operations hold one matrix in float32 plus a few working copies. `merge` also
edits the embedding (113 MB in float32) and its RSS includes about 540 MB of memory-mapped file
pages from the two inputs, which the kernel can evict. Training operations load the whole
model through torch (about 16 bytes per parameter with AdamW state) and do not scale past RAM.

## Limitations

- One model, one key, one marked layer, one seed. No variance estimate for any cell.
- Direct-mode embedding for `uchida` and `greedy_residuals`; the papers embed during training.
- Keys are HMAC-SHA256 streams; the greedy-residuals paper signs with RSA.
- EmMark is applied to per-row round-to-nearest int8 written back as bf16, not to SmoothQuant,
  LLM.int8 or AWQ integer checkpoints, and without activation statistics unless supplied.
- `invariants` implements FFN permutation only (no scaling, no QK rotation).
- `instructional` omits the F-Adapter and uses plain text as regularization data.
- The fine-tune attack is 300 steps on in-domain text. Longer or out-of-domain fine-tuning was
  not run.
- Perplexity on 20,440 tokens of one corpus is the only capability measure.

## Open problems

See `12-gap-analysis.md`. The ones these results sharpen: robustness at fixed capability cost
(G8), reference-free detection of sparse integer marks (G5), canonicalization under symmetries
(G6), storage precision (G11) and variance across keys and layers (G13).
