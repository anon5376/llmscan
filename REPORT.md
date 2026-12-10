# Team D2 report: blind single-checkpoint analysis, structural/functional approach

## 1. Branch and commit

- Branch `toolkit/blind-func`, based on `devin/1796912764-toolkit`. No pull request opened.
- Code and research at `4f8e5af`; this report is the commit after it (branch head).
- Hypotheses were committed before detector code in `35fd0b1`.

## 2. What works, and how to call it

All are registered operations, `experimental=True`, usable through `llmscan.ops.run(name, params)`
and `llmscan run <name> key=value`. Detectors return `llmscan.watermark.Evidence` as JSON.

| Operation | What it does | Needs | Peak memory |
|---|---|---|---|
| `watermark.blind_gauge model=DIR` | up/down scale balance of gated MLP neurons; flags a layer unlike the model's other layers, or a displaced population of neurons | numpy | one 64 MiB matrix block |
| `watermark.blind_inert model=DIR` | embedding rows the tokenizer cannot reach that differ from the other unreachable rows | numpy, `tokenizer.json` | the unreachable rows |
| `watermark.blind_func_scan model=DIR` | both of the above, combined, with a list of what was not tested | numpy | as above (356 MiB RSS measured over 22 models up to 3.9 GB) |
| `watermark.blind_attractor model=DIR prompts=512` | random-prompt probe for an over-generalizing trigger fingerprint | runtime extra | the loaded model (0.6-4.9 GB RSS measured) |
| `watermark.canonicalize model=DIR out=DIR [dry_run=true]` | function-preserving rewrite to a canonical point of the permutation/scale/QK-rotation orbit, through `apply_edit` | numpy | one decoder layer in float64 plus its encoded copy |

Supported layouts: Llama-family safetensors (Llama, SmolLM, Qwen2/3, TinyLlama, Gemma 3, Mistral,
StableLM, danube) for gauge and canonicalize; GPT-NeoX for permutation canonicalization and inert
rows. Everything else answers `insufficient-evidence` (detectors) or refuses (canonicalize).

`insufficient-evidence` is returned for: no gated MLP, unknown layout, config/shape disagreement,
no tokenizer, fewer than 8 unreachable rows, weights that cannot be read as floats (4-bit, FP8),
fewer than 128 probe prompts, model not loadable.

## 3. Evidence

Hardware: 8-core Intel Xeon VM, 31 GiB RAM, no GPU; torch 2.15.0+cpu, transformers 5.27.0.
Model revisions: `src/llmscan/watermark/blind_func/experiments/revisions.json` (74 repositories).
Scripts: `src/llmscan/watermark/blind_func/experiments/` (absolute paths inside are mine; see its README).
Full tables: `docs/research/41-blind-func-results.md`. Theory: `docs/research/42-blind-func-limits.md`.

Tests: `.venv/bin/python -m unittest discover -s tests` -> `Ran 415 tests, OK (skipped=3)`.

**False positives on clean public checkpoints** (`python experiments/heldout.py experiments/batchN.txt`):

| Detector | Set | Gauge gave a verdict on | Flagged |
|---|---|---|---|
| gauge v1 | batch 2, held out | 20 | 3 (`unsloth/gemma-3-270m-it`, `Locutusque/TinyMistral-248M`, `Aculi/Tinyllama-2B`) |
| gauge v2 | batch 1, development | 21 | 0 |
| gauge v2 | batch 2, used to design v2 | 20 | 1 (`Aculi/Tinyllama-2B`, a layer-stacking merge) |
| gauge v2 | batch 3, held out | 19 | 0 |
| inert | all three batches | 23 | 0 (after one development fix) |
| attractor v1 | 10 held out | 10 | 1 (`unsloth/gemma-3-270m`, a newline loop) |
| attractor v2 | 5 re-checked, not held out | 5 clean | 0 |

Batch 3 contains many re-uploads and light fine-tunes of the same bases, about 12 distinct weight sets.
Precisions seen: F32, F16, BF16. Includes fine-tunes and merges. Quantized: see section 4.

**Detection on my own fixtures** (owner's verifier reads BER 0.00 in every case):

| Fixture | Result |
|---|---|
| scale-gauge mark, 8 neurons per bit, SmolLM2-135M / Qwen2.5-0.5B | detected from 3x / 2x the layer's natural spread; 8/8 marked tensors top-ranked from 4x / 3x |
| scale-gauge mark, 1 neuron per bit | missed at every amplitude up to 10x |
| permutation mark | missed (score identical to clean; impossible by symmetry) |
| Uchida-style, spread-spectrum (alpha 0.02, 0.1) | missed |
| unreachable-row mark, Qwen2.5-0.5B | detected and located at >= 5% of a row norm; missed at 0.5% and 2% |
| unreachable-row mark, pythia-70m | missed at 20% and 50% |
| naive trigger fingerprint, SmolLM2-135M | detected; the probe prints the secret response (36.9% of 512 prompts) |
| trigger fingerprint trained with negative examples | missed (3.7%) |

Reproduce: `python experiments/sweep_scale.py`, `sweep_inert.py`, `exp_fp.py make|makeneg|probe`,
then `llmscan run watermark.blind_func_scan model=<fixture>`.

**Canonicalization** (`python experiments/exp_removal.py SmolLM2-135M`; clean perplexity 25.447 on
16 x 256 WikiText-2 test tokens): positional verifiers fall to chance for every fixture (BER 0.39-0.56;
spread z 1880 -> -0.4) at KL 8e-5 nats/token, perplexity 25.437, top-1 agreement 0.993. The same
Uchida and spread verifiers, given alignment to the owner's copy, still read the mark in full
(BER 0.000; z 1873).

## 4. What does not work, limits, negative results

- **No sealed blind evaluation was run.** I received no blind checkpoints. Every detection number
  above is on fixtures I wrote myself. Calibration, held-out watermark families and blind localization
  are unmeasured; `Evidence.p_value` and `confidence` are left empty.
- Gauge v1 failed its pre-registered false-positive bound on first held-out contact (3/20). v2 was
  designed on that set. Its only held-out number is 0/19 on a set with few independent models.
- `Aculi/Tinyllama-2B` is still flagged. It is a real anomaly (22 layers at +3.6) with a benign cause.
- Attractor v1 flagged clean Gemma 3 270M. v2 has no held-out false-positive measurement.
- Keyed marks in ordinary weights (Uchida, spread spectrum) are not detected, not located and not
  removed by anything here. A gradient-stationarity test showed no signal. Isotropic and
  Fisher-shaped noise destroyed the model (perplexity 25 -> 10,275) before either verifier failed.
- Canonicalization is not watermark removal. It defeats only verifiers that read positions; an owner
  who aligns to their original reads value-space marks unchanged. On bf16 files it is not bit-exact
  in function (max logit change 1.66 on SmolLM2-135M from re-rounding, top-1 agreement 0.993), and a
  canonicalized checkpoint is recognizable as processed (gauge score 0.24 -> 0.54).
- Permutation marks are undetectable in principle (the marked and clean distributions are equal).
- GGUF is unsupported (error). Integer-quantized safetensors (bitsandbytes 4-bit, FP8) give
  `insufficient-evidence` from the gauge detector. No quantized checkpoint was evaluated for false positives.
- Removal was tested on SmolLM2-135M only; canonicalization on real weights on SmolLM2-135M and
  Qwen2.5-0.5B; nothing above 2B parameters.
- Not built: trigger search by optimization over inputs, resetting unreachable rows, the Fisher
  module planned in file 40. Predictions P3c, P4a, P4c, P5b, P6 were not tested.
- The mandate's "multiple child sessions" was not used inside this team.

## 5. Shared files and requests

- `src/llmscan/ops/__init__.py`: one line adding `llmscan.watermark.blind_func.ops` to `MODULES`.
- `REPORT.md` at the repository root (this file); drop or move it when assembling.
- Not edited: `docs/research/INDEX.md`. Please add rows for files 40, 41 and 42.
- Requests: a float reader for GGUF and integer-quantized tensors in `llmscan.checkpoint`, so blind
  detectors can run on quantized checkpoints; a shared `VERDICTS` tuple exported from `llmscan.watermark`.
