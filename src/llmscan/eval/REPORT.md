# Team J report: evaluation engine (`llmscan.eval`)

## 1. Branch

- Branch: `toolkit/eval`, based on `devin/1796912764-toolkit`. No PR opened.
- Code commit used for all evidence below: `a6268f17eae70ba7b11b7fb4c87f62c8f43cdf60` (plus the timing-rule change in `89ec012d9a8fad06a238b33c496320698c12c4bc`, which only affects how `eval.compare` judges `speed.*` scalars; see section 4). The commit adding this report follows it.

## 2. What works

Entry points (all registered with `experimental=True`; nothing here has been independently validated):

| Entry point | Purpose |
|---|---|
| `llmscan run eval.run model=DIR tier=quick out=result.json` | Evaluate one model; JSON result (schema `llmscan.eval.result/1`) |
| `llmscan run eval.compare models=base=DIR,DIR2,... tier=quick out=OUTDIR` | Evaluate N models (or reuse result JSON files) and compare each to the baseline (schema `llmscan.eval.comparison/1`, plus `comparison.txt`) |
| `llmscan run eval.tasks` | List suites, sizes per tier, sources and licenses |
| `llmscan.eval.run / plan / compare / load_result / render` | Python API for the same |

- Capabilities measured: language modeling (perplexity, bits per UTF-8 byte, top-1), code LM, reasoning, mathematics, coding (executes completions), instruction following, factual accuracy, multilingual (LM in several languages + word tasks + Belebele), coherence, repetition/degeneration, paraphrase consistency, speed (load, prefill, decode, first token), memory (model RSS, peak RSS, weight bytes), numerical stability (non-finite weights/logits, repeat and prefix determinism, max logit), and output-distribution differences against a reference (KL, JS, total variation, top-1 agreement).
- Tiers: `quick` and `lightweight` use only bundled data and run offline; `standard` adds samples of WikiText-2, ARC-Easy, MMLU, GSM8K, HumanEval and 8 Belebele languages, fetched on demand into `~/.cache/llmscan/eval` (`$LLMSCAN_CACHE`, or `cache_dir=`) with per-row SHA-256 recorded; `full` uses the complete remote suites.
- Bundled data (`src/llmscan/eval/data/`) was written for llmscan and is Apache-2.0; every license, bundled and remote, is in `data/LICENSES.md` and repeated in each result's `data` section.
- Reproducibility: a config is a JSON file (`config=FILE`) or key=value params; the resolved config, its SHA-256, seed, data hashes, model fingerprint, patch manifest (if the model came from `llmscan.patch`), and library versions are stored in the result. Generation is greedy. Runs are resumable per suite.
- Confidence intervals: Wilson for rates, item-level percentile bootstrap for token-weighted metrics.
- Regression detection: per-item paired differences against the baseline, paired bootstrap CI and paired sign-flip permutation p-value (exact when few items differ), Holm (default) or Benjamini-Hochberg across the primary metrics of each candidate. Tests that cannot reach alpha with the number of differing items are reported as such and excluded from the family. Scalar system metrics get no p-value; they are judged by stated tolerance rules.
- Sandbox for generated code: subprocess, `python -I -S -B`, fresh directory, empty environment, CPU/address-space/file-size/process rlimits, wall timeout, audit hook refusing sockets/subprocess/file writes, and a Linux user+network namespace when available (available on this machine: `isolation() == "netns"`).
- Memory: one model in RAM at a time; data is loaded before the model; weights are scanned one block of one tensor at a time; distribution dumps are float16 on disk and compared through mmap in 32-position blocks. Peak memory is the model as loaded by `llmscan.runtime` plus a small constant; measured values are below.
- Tests: `tests/test_eval_stats.py`, `tests/test_eval_engine.py` (the latter uses a tiny randomly initialised GPT-2 built locally; that is plumbing coverage, not evidence about real models). Full suite: `.venv/bin/python -m unittest discover -s tests` -> 438 tests OK, 3 skipped.

## 3. Evidence on real models

Hardware: AWS VM, 8 vCPU Intel Xeon, 31 GiB RAM, no GPU. Python 3.11.18, numpy 2.4.6, torch 2.15.0+cpu, transformers 5.27.0, 8 torch threads, float32.

Models (downloaded with `huggingface_hub.snapshot_download` into `~/models/NAME`):

| Model | Revision |
|---|---|
| HuggingFaceTB/SmolLM2-135M | 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 |
| HuggingFaceTB/SmolLM2-135M-Instruct | 12fd25f77366fa6b3b4b768ec3050bf629380bac |
| Qwen/Qwen2.5-0.5B | 060db6499f32faf8b98477b0a26969ef7d8b9987 |
| Qwen/Qwen2.5-0.5B-Instruct | 7ae557604adf67be50417f59c2c2f167def9a775 |
| Qwen/Qwen3-0.6B | c1899de289a04d12100db370d81485cdf75e47ca |
| EleutherAI/pythia-70m | a39f36b100fe8a5377810d56c3f4789b9c53ac42 |
| EleutherAI/pythia-160m | 50f5173d932e8e61f858120bcb800b97af589f46 |

### Commands (`run_all.sh`, run in a scratch directory next to `make_variants.py`)

```bash
#!/bin/bash
# Reproduces the evidence in REPORT.md. Run from a directory holding make_variants.py; models in ~/models.
L=~/repos/llmscan/.venv/bin/llmscan
P=~/repos/llmscan/.venv/bin/python
M=~/models
t() { name=$1; shift; /usr/bin/time -f "$name wall=%es maxrss=%MkB exit=%x" -a -o times.log "$@" > $name.stdout 2> $name.stderr; }
for m in SmolLM2-135M SmolLM2-135M-Instruct pythia-70m pythia-160m Qwen2.5-0.5B Qwen2.5-0.5B-Instruct Qwen3-0.6B; do
  t run-$m $L run eval.run model=$M/$m tier=quick out=results/$m.json
done
V=smol-variants
t cmp-smol $L run eval.compare models=base=$M/SmolLM2-135M,$V/copy,$V/noise-0.02,$V/zero-mid-layer,$V/zero-3-layers,$V/noise-0.3 tier=quick out=cmp-smol
$P make_variants.py $M/Qwen2.5-0.5B qwen-variants > qwen-variants.log 2>&1
V=qwen-variants
t cmp-qwen $L run eval.compare models=base=$M/Qwen2.5-0.5B,$V/copy,$V/zero-mid-layer,$V/noise-0.3 tier=quick out=cmp-qwen
t cmp-smol-light $L run eval.compare models=base=$M/SmolLM2-135M,smol-variants/copy,smol-variants/zero-mid-layer tier=lightweight out=cmp-smol-light
t cmp-smol-standard $L run eval.compare models=base=$M/SmolLM2-135M,smol-variants/zero-mid-layer tier=standard out=cmp-smol-standard
echo ALL DONE >> times.log
```

`make_variants.py` (damaged copies are made with `llmscan.patch.apply_edit`; the source is never modified):

```python
"""Make modified copies of a model through llmscan.patch.apply_edit (never touches the source).
usage: make_variants.py SOURCE OUTDIR"""
import re, sys
from pathlib import Path
import numpy as np
from llmscan.patch import apply_edit

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
LAYER = re.compile(r"\.(?:layers|h)\.(\d+)\.")

def layer(name):
    m = LAYER.search(name)
    return int(m.group(1)) if m else None

def zero_layers(which):
    def edit(name, info, ckpt):
        if layer(name) in which and len(info.shape) == 2:
            return np.zeros(info.shape, np.float32)
    return edit

def noise(rel, seed=0):
    def edit(name, info, ckpt):
        if layer(name) is None or len(info.shape) != 2:
            return None
        w = ckpt.to_float32(name)
        import zlib
        rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
        return w + rng.standard_normal(w.shape, dtype=np.float32) * (rel * float(w.std()))
    return edit

def identity(name, info, ckpt):
    return None

n_layers = 1 + max(l for l in map(layer, __import__("llmscan.checkpoint", fromlist=["x"]).open_checkpoint(src).tensors) if l is not None)
mid = n_layers // 2
variants = {
    "copy": (identity, {"op": "copy"}),
    "zero-mid-layer": (zero_layers({mid}), {"op": "zero 2-D weights", "layers": [mid]}),
    "zero-3-layers": (zero_layers({mid - 1, mid, mid + 1}), {"op": "zero 2-D weights", "layers": [mid - 1, mid, mid + 1]}),
    "noise-0.02": (noise(0.02), {"op": "gaussian noise", "relative_std": 0.02, "seed": 0}),
    "noise-0.3": (noise(0.3), {"op": "gaussian noise", "relative_std": 0.3, "seed": 0}),
}
for name, (edit, recipe) in variants.items():
    if (out / name).exists():
        continue
    r = apply_edit(src, out / name, edit, recipe)
    print(name, len(r["changed"]), "tensors changed")
```

Variants made: SmolLM2-135M: copy 0 tensors changed, zero-mid-layer 7, zero-3-layers 21, noise-0.02 210, noise-0.3 210. Qwen2.5-0.5B: copy 0, zero-mid-layer 7, noise-0.3 168.

### Wall time and peak memory of each command (`/usr/bin/time`, whole process tree's largest process)

```
run-SmolLM2-135M wall=67.06s maxrss=1183224kB exit=0
run-SmolLM2-135M-Instruct wall=61.87s maxrss=1183072kB exit=0
run-pythia-70m wall=20.93s maxrss=891572kB exit=0
run-pythia-160m wall=47.13s maxrss=1345200kB exit=0
run-Qwen2.5-0.5B wall=141.41s maxrss=3349868kB exit=0
run-Qwen2.5-0.5B-Instruct wall=148.79s maxrss=3349700kB exit=0
run-Qwen3-0.6B wall=187.08s maxrss=4859404kB exit=0
cmp-smol wall=446.08s maxrss=2049716kB exit=0
cmp-qwen wall=561.71s maxrss=5347556kB exit=0
cmp-smol-light wall=441.70s maxrss=1768540kB exit=0
cmp-smol-standard wall=1774.65s maxrss=2493444kB exit=0
ALL DONE
```

`eval.compare` holds one model at a time; its peak is above a single `eval.run` because the baseline's distribution dump and the allocator's retained pages add to it (SmolLM2: 1.18 GB for one run, 2.05 GB for six models in sequence).

### Quick tier, seven models (value [95% CI])

| metric | Qwen2.5-0.5B-Instruct | Qwen2.5-0.5B | Qwen3-0.6B | SmolLM2-135M-Instruct | SmolLM2-135M | pythia-160m | pythia-70m |
|---|---|---|---|---|---|---|---|
| code.perplexity | 1.99 [1.77, 2.25] | 1.926 [1.74, 2.14] | 2.175 [1.9, 2.53] | 2.408 [1.93, 3.13] | 2.396 [1.91, 3.14] | 3.342 [2.61, 4.27] | 5.205 [3.75, 7.14] |
| coding.pass_rate | 0.6667 [0.391, 0.862] | 0.9167 [0.646, 0.985] | 1 [0.758, 1] | 0 [2.78e-17, 0.242] | 0 [2.78e-17, 0.242] | 0.1667 [0.047, 0.448] | 0 [2.78e-17, 0.242] |
| coherence.wordlike_rate | 0.9523 [0.925, 0.976] | 0.9679 [0.943, 0.986] | 0.9795 [0.939, 1] | 0.9718 [0.938, 0.997] | 0.9783 [0.953, 0.996] | 0.9978 [0.993, 1] | 0.9812 [0.954, 1] |
| consistency.paraphrase_agreement | 0.8333 [0.6, 1] | 0.8333 [0.6, 1] | 0.9 [0.7, 1] | 0.9333 [0.8, 1] | 0.9333 [0.8, 1] | 0.8667 [0.667, 1] | 0.8 [0.6, 1] |
| facts.accuracy | 0.8667 [0.703, 0.947] | 0.8333 [0.664, 0.927] | 0.8333 [0.664, 0.927] | 0.8333 [0.664, 0.927] | 0.8333 [0.664, 0.927] | 0.7333 [0.556, 0.858] | 0.6667 [0.488, 0.808] |
| instruct.pass_rate | 0.9167 [0.646, 0.985] | 0.3333 [0.138, 0.609] | 0.75 [0.468, 0.911] | 0.25 [0.0889, 0.532] | 0.25 [0.0889, 0.532] | 0.1667 [0.047, 0.448] | 0.1667 [0.047, 0.448] |
| lm.perplexity | 13.04 [9.33, 18.3] | 11.83 [8.71, 16.3] | 18.69 [13.4, 26.8] | 15.01 [11.2, 20.3] | 13.22 [10, 17.6] | 23.68 [19.2, 29.4] | 36.96 [30.6, 44.5] |
| math.accuracy | 0.9444 [0.742, 0.99] | 1 [0.824, 1] | 0.9444 [0.742, 0.99] | 0.05556 [0.00988, 0.258] | 0.1111 [0.031, 0.328] | 0 [0, 0.176] | 0 [0, 0.176] |
| memory.model_rss_mib | 2295 | 2295 | 2685 | 864.7 | 864.6 | 969.8 | 618.6 |
| memory.peak_rss_mib | 3271 | 3270 | 4745 | 1155 | 1154 | 1312 | 870.7 |
| memory.weights_file_mib | 942.3 | 942.3 | 1434 | 256.6 | 256.6 | 357.6 | 158.3 |
| multilingual.bits_per_byte | 1.254 [1.11, 1.43] | 1.121 [0.984, 1.28] | 1.292 [1.18, 1.41] | 2.111 [1.89, 2.33] | 1.794 [1.61, 1.98] | 1.793 [1.61, 1.99] | 1.98 [1.78, 2.19] |
| multilingual.words.accuracy | 1 [0.824, 1] | 1 [0.824, 1] | 1 [0.824, 1] | 0.5 [0.29, 0.71] | 0.6667 [0.437, 0.837] | 0.6111 [0.386, 0.797] | 0.4444 [0.246, 0.663] |
| reasoning.accuracy | 0.75 [0.551, 0.88] | 0.75 [0.551, 0.88] | 0.75 [0.551, 0.88] | 0.6667 [0.467, 0.82] | 0.6667 [0.467, 0.82] | 0.4167 [0.245, 0.612] | 0.375 [0.212, 0.573] |
| repetition.repeated_4gram_rate | 0.001852 [0, 0.00556] | 0.1259 [0.0332, 0.25] | 0.1407 [0.0648, 0.231] | 0.02033 [0, 0.053] | 0.1719 [0.0517, 0.305] | 0.4259 [0.333, 0.526] | 0.4212 [0.351, 0.486] |
| speed.decode_tokens_per_s | 18.84 | 23.23 | 17.07 | 61.09 | 60.75 | 87.44 | 260.3 |
| speed.first_token_s | 0.08737 | 0.1275 | 0.1089 | 0.02968 | 0.0288 | 0.02113 | 0.009479 |
| speed.load_s | 3.379 | 3.527 | 3.695 | 2.931 | 2.894 | 2.954 | 2.764 |
| speed.prefill_tokens_per_s | 268.6 | 394.6 | 398.4 | 1574 | 1542 | 1775 | 3752 |
| stability.max_abs_logit | 32.81 | 32.51 | 35.53 | 47.36 | 45.69 | 847 | 1085 |
| stability.nonfinite_logit_sequences | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| stability.nonfinite_weights | 0 | 0 | 0 | 0 | 0 | 12 | 6 |
| stability.prefix_max_abs_diff | 6.676e-06 | 3.815e-06 | 0 | 0 | 0 | 0 | 0 |
| stability.repeat_max_abs_diff | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| wall_s | 148 | 141 | 186 | 61 | 66 | 46 | 20 |

### Damage detection, SmolLM2-135M, quick tier (`cmp-smol/comparison.txt`)

`=` means no significant change (not equivalence).

```
baseline: base   alpha=0.05 (holm)

metric                                                    base                      copy                noise-0.02            zero-mid-layer             zero-3-layers                 noise-0.3
code.bits_per_byte                                      0.4151                  0.4151 =         0.4383 REGRESSION         0.4964 REGRESSION         0.6201 REGRESSION          4.656 REGRESSION
code.perplexity                                          2.396                   2.396 =          2.515 REGRESSION          2.842 REGRESSION          3.688 REGRESSION      1.802e+04 REGRESSION
code.top1_accuracy                                       0.787                   0.787 =                  0.7836 =                  0.7456 =         0.6669 REGRESSION        0.02282 REGRESSION
coding.pass_rate                                             0                       0 =                       0 =                       0 =                       0 =                       0 =
coherence.reference_nll                                  1.052                   1.052 =                    1.06 =                   1.129 =                   1.058 =          6.933 REGRESSION
coherence.wordlike_rate                                 0.9783                  0.9783 =                  0.9834 =                  0.9806 =                  0.9805 =          0.781 REGRESSION
consistency.paraphrase_agreement                        0.9333                  0.9333 =                  0.9333 =                  0.9333 =                       1 =                     0.7 =
facts.accuracy                                          0.8333                  0.8333 =                  0.8333 =                  0.8333 =                  0.8333 =            0.4 REGRESSION
facts.margin                                             3.622                   3.622 =          3.428 REGRESSION                   3.444 =                    3.27 =         -1.383 REGRESSION
instruct.check_rate                                     0.4583                  0.4583 =                  0.4167 =                  0.4583 =                  0.4583 =                 0.08333 =
instruct.pass_rate                                        0.25                    0.25 =                    0.25 =                    0.25 =                  0.3333 =                       0 =
lm.bits_per_byte                                        0.7341                  0.7341 =         0.7525 REGRESSION         0.7649 REGRESSION         0.8214 REGRESSION          2.936 REGRESSION
lm.perplexity                                            13.22                   13.22 =           14.1 REGRESSION          14.73 REGRESSION          17.96 REGRESSION      3.045e+04 REGRESSION
lm.top1_accuracy                                        0.4317                  0.4317 =                    0.43 =                  0.4063 =         0.3859 REGRESSION        0.01187 REGRESSION
math.accuracy                                           0.1111                  0.1111 =                  0.1111 =                  0.1111 =                       0 =                       0 =
memory.model_rss_mib                                     864.5                   864.7 =                   864.5 =                   864.5 =                   864.6 =                   864.5 =
memory.peak_rss_mib                                       1154                    1154 =                    1154 =                    1154 =                    1154 =                    1154 =
memory.weights_file_mib                                  256.6                    256.6                     256.6                     256.6                     256.6                     256.6 
multilingual.bits_per_byte                               1.794                   1.794 =           1.89 REGRESSION          1.904 REGRESSION          2.004 REGRESSION           7.46 REGRESSION
multilingual.perplexity                                  20.04                   20.04 =          23.52 REGRESSION          24.05 REGRESSION          28.44 REGRESSION      2.587e+05 REGRESSION
multilingual.top1_accuracy                              0.3516                  0.3516 =                  0.3407 =                  0.3248 =         0.2772 REGRESSION       0.002442 REGRESSION
multilingual.words.accuracy                             0.6667                  0.6667 =                  0.6667 =                  0.6667 =                  0.6111 =                  0.3889 =
multilingual.words.margin                                1.703                   1.703 =                   1.687 =                   1.689 =                   1.493 =         -4.754 REGRESSION
reasoning.accuracy                                      0.6667                  0.6667 =                  0.6667 =                  0.5833 =                  0.5833 =         0.2083 REGRESSION
reasoning.margin                                             1                       1 =                  0.8596 =                  0.8197 =                  0.8552 =         -1.714 REGRESSION
repetition.distinct_2                                   0.7646                  0.7646 =                  0.7593 =                  0.7257 =          0.444 REGRESSION                  0.8037 =
repetition.repeated_4gram_rate                          0.1719                  0.1719 =                  0.1608 =                  0.2126 =         0.4805 REGRESSION                 0.09405 =
speed.decode_tokens_per_s                                49.61                   53.69 =                   52.51 =                   60.17 =                   60.08 =                   49.97 =
speed.first_token_s                                    0.03008                 0.03076 =                  0.0325 =                 0.03166 =                 0.03074 =        0.03883 REGRESSION
speed.load_s                                             3.116                    3.095                     3.121                      2.86                     2.842                     2.933 
speed.prefill_tokens_per_s                                1474                    1460 =                    1424 =                    1517 =                    1498 =          900.2 REGRESSION
stability.max_abs_logit                                  45.69                    45.69                     46.02                     44.88                      46.6                     36.71 
stability.nonfinite_logit_sequences                          0                       0 =                       0 =                       0 =                       0 =                       0 =
stability.nonfinite_weights                                  0                       0 =                       0 =                       0 =                       0 =                       0 =
stability.prefix_max_abs_diff                                0                       0 =                       0 =                       0 =                       0 =                       0 =
stability.repeat_max_abs_diff                                0                       0 =                       0 =                       0 =                       0 =                       0 =
distribution.js                                              -                         0                   0.00943                    0.0239                   0.06145                    0.6242
distribution.kl                                              -                         0                   0.05665                   0.09871                    0.2558                     6.667
distribution.top1_agreement                                  -                         1                     0.941                    0.8146                    0.6994                   0.02247
distribution.total_variation                                 -                         0                   0.06368                    0.1552                    0.2578                    0.9479

copy: no significant change
noise-0.02: regression; regressions: code.perplexity, lm.perplexity, multilingual.bits_per_byte
zero-mid-layer: regression; regressions: code.perplexity, lm.perplexity, multilingual.bits_per_byte
zero-3-layers: regression; regressions: code.perplexity, lm.perplexity, multilingual.bits_per_byte, repetition.repeated_4gram_rate
noise-0.3: regression; regressions: code.perplexity, coherence.reference_nll, coherence.wordlike_rate, facts.accuracy, lm.perplexity, multilingual.bits_per_byte, reasoning.accuracy, speed.first_token_s, speed.prefill_tokens_per_s
```

### Damage detection, Qwen2.5-0.5B, quick tier

```
baseline: base   alpha=0.05 (holm)

metric                                                    base                      copy            zero-mid-layer                 noise-0.3
code.bits_per_byte                                      0.2623                  0.2623 =                  0.2739 =          2.102 REGRESSION
code.perplexity                                          1.926                   1.926 =                   1.983 =          191.4 REGRESSION
code.top1_accuracy                                       0.826                   0.826 =                  0.8189 =         0.1891 REGRESSION
coding.pass_rate                                        0.9167                  0.9167 =                  0.9167 =              0 REGRESSION
coherence.reference_nll                                 0.8661                  0.8661 =                   1.102 =          3.792 REGRESSION
coherence.wordlike_rate                                 0.9679                  0.9679 =                   0.994 =         0.6865 REGRESSION
consistency.paraphrase_agreement                        0.8333                  0.8333 =                  0.8667 =                  0.5667 =
facts.accuracy                                          0.8333                  0.8333 =                     0.9 =                  0.5333 =
facts.margin                                             3.818                   3.818 =                   3.385 =         0.7808 REGRESSION
instruct.check_rate                                     0.4583                  0.4583 =                  0.4167 =                  0.1667 =
instruct.pass_rate                                      0.3333                  0.3333 =                    0.25 =                       0 =
lm.bits_per_byte                                        0.7087                  0.7087 =         0.7267 REGRESSION          1.878 REGRESSION
lm.perplexity                                            11.83                   11.83 =           12.6 REGRESSION          698.7 REGRESSION
lm.top1_accuracy                                         0.458                   0.458 =                  0.4462 =         0.1084 REGRESSION
math.accuracy                                                1                       1 =                  0.9444 =              0 REGRESSION
memory.model_rss_mib                                      2295                    2295 =                    2295 =                    2295 =
memory.peak_rss_mib                                       3270                    3271 =                    3270 =                    3270 =
memory.weights_file_mib                                  942.3                    942.3                     942.3                     942.3 
multilingual.bits_per_byte                               1.121                   1.121 =          1.146 REGRESSION          2.899 REGRESSION
multilingual.perplexity                                  17.87                   17.87 =          19.01 REGRESSION           1725 REGRESSION
multilingual.top1_accuracy                              0.4297                  0.4297 =                  0.4335 =         0.0578 REGRESSION
multilingual.words.accuracy                                  1                       1 =                       1 =         0.3889 REGRESSION
multilingual.words.margin                                6.561                   6.561 =          5.703 REGRESSION         -1.028 REGRESSION
reasoning.accuracy                                        0.75                    0.75 =                    0.75 =                   0.375 =
reasoning.margin                                         3.496                   3.496 =          2.315 REGRESSION        -0.6016 REGRESSION
repetition.distinct_2                                   0.7996                  0.7996 =                    0.75 =                  0.6148 =
repetition.repeated_4gram_rate                          0.1259                  0.1259 =                   0.163 =                   0.172 =
speed.decode_tokens_per_s                                27.79                    27.6 =                   28.67 =                   30.97 =
speed.first_token_s                                    0.05699                 0.06306 =                 0.06836 =                 0.06052 =
speed.load_s                                             3.212                    3.207                       3.3                     3.242 
speed.prefill_tokens_per_s                               480.5                   543.7 =                   404.9 =                   500.5 =
stability.max_abs_logit                                  32.51                    32.51                      32.3                     25.55 
stability.nonfinite_logit_sequences                          0                       0 =                       0 =                       0 =
stability.nonfinite_weights                                  0                       0 =                       0 =                       0 =
stability.prefix_max_abs_diff                        3.815e-06               3.815e-06 =               3.338e-06 =               1.526e-05 =
stability.repeat_max_abs_diff                                0                       0 =                       0 =                       0 =
distribution.js                                              -                         0                   0.03972                    0.4841
distribution.kl                                              -                         0                    0.1678                     4.034
distribution.top1_agreement                                  -                         1                    0.7521                     0.138
distribution.total_variation                                 -                         0                    0.1926                    0.8152

copy: no significant change
zero-mid-layer: regression; regressions: lm.perplexity, multilingual.bits_per_byte
noise-0.3: regression; regressions: code.perplexity, coding.pass_rate, coherence.reference_nll, coherence.wordlike_rate, lm.perplexity, math.accuracy, multilingual.bits_per_byte, multilingual.words.accuracy
```

### SmolLM2-135M, lightweight tier (base, copy, zero-mid-layer)

```
baseline: base   alpha=0.05 (holm)

metric                                                    base                      copy            zero-mid-layer
code.bits_per_byte                                      0.4151                  0.4151 =         0.4964 REGRESSION
code.perplexity                                          2.396                   2.396 =          2.842 REGRESSION
code.top1_accuracy                                       0.787                   0.787 =         0.7456 REGRESSION
coding.pass_rate                                             0                       0 =                       0 =
coherence.reference_nll                                 0.8781                  0.8781 =                  0.9333 =
coherence.wordlike_rate                                 0.9745                  0.9745 =                  0.9819 =
consistency.paraphrase_agreement                        0.8778                  0.8778 =                     0.9 =
facts.accuracy                                          0.9167                  0.9167 =                  0.8833 =
facts.margin                                             4.258                   4.258 =                   4.075 =
instruct.check_rate                                     0.3125                  0.3125 =                   0.375 =
instruct.pass_rate                                      0.1562                  0.1562 =                    0.25 =
lm.bits_per_byte                                        0.7393                  0.7393 =         0.7745 REGRESSION
lm.perplexity                                            13.49                   13.49 =          15.27 REGRESSION
lm.top1_accuracy                                        0.4346                  0.4346 =         0.4104 REGRESSION
math.accuracy                                           0.2222                  0.2222 =                  0.1806 =
memory.model_rss_mib                                     864.5                   864.5 =                   864.5 =
memory.peak_rss_mib                                       1154                    1154 =                    1154 =
memory.weights_file_mib                                  256.6                    256.6                     256.6 
multilingual.bits_per_byte                               1.736                   1.736 =          1.845 REGRESSION
multilingual.perplexity                                  17.24                   17.24 =          20.62 REGRESSION
multilingual.top1_accuracy                               0.372                   0.372 =         0.3465 REGRESSION
multilingual.words.accuracy                             0.7222                  0.7222 =                  0.6667 =
multilingual.words.margin                                 1.79                    1.79 =                   1.608 =
reasoning.accuracy                                      0.6042                  0.6042 =                  0.5625 =
reasoning.margin                                         1.037                   1.037 =                   1.034 =
repetition.distinct_2                                    0.575                   0.575 =                  0.5387 =
repetition.repeated_4gram_rate                          0.3549                  0.3549 =                  0.3802 =
speed.decode_tokens_per_s                                58.86                   62.71 =                   54.01 =
speed.first_token_s                                    0.02992                 0.02813 =                 0.03327 =
speed.load_s                                             2.884                    2.836                     2.918 
speed.prefill_tokens_per_s                                1509                    1478 =                    1474 =
stability.max_abs_logit                                  45.69                    45.69                     44.88 
stability.nonfinite_logit_sequences                          0                       0 =                       0 =
stability.nonfinite_weights                                  0                       0 =                       0 =
stability.prefix_max_abs_diff                                0                       0 =                       0 =
stability.repeat_max_abs_diff                                0                       0 =                       0 =
distribution.js                                              -                         0                   0.02473
distribution.kl                                              -                         0                    0.1018
distribution.top1_agreement                                  -                         1                    0.8101
distribution.total_variation                                 -                         0                    0.1541

copy: no significant change
zero-mid-layer: regression; regressions: code.perplexity, lm.perplexity, multilingual.bits_per_byte
```

### SmolLM2-135M, standard tier with remote suites (base vs zero-mid-layer)

```
baseline: base   alpha=0.05 (holm)

metric                                                        base            zero-mid-layer
code.bits_per_byte                                          0.4151         0.4964 REGRESSION
code.perplexity                                              2.396          2.842 REGRESSION
code.top1_accuracy                                           0.787                  0.7456 =
coding.humaneval.pass_rate                                       0                       0 =
coding.pass_rate                                                 0                       0 =
coherence.reference_nll                                     0.8781                  0.9333 =
coherence.wordlike_rate                                     0.9745                  0.9819 =
consistency.paraphrase_agreement                            0.8778                     0.9 =
facts.accuracy                                              0.9167                  0.8833 =
facts.margin                                                 4.258                   4.075 =
facts.mmlu.accuracy                                           0.34                   0.315 =
facts.mmlu.margin                                           -4.854         -5.336 REGRESSION
instruct.check_rate                                         0.3125                   0.375 =
instruct.pass_rate                                          0.1562                    0.25 =
lm.bits_per_byte                                            0.7393         0.7745 REGRESSION
lm.perplexity                                                13.49          15.27 REGRESSION
lm.top1_accuracy                                            0.4346         0.4104 REGRESSION
lm.wikitext2.bits_per_byte                                  0.9369                  0.9976 =
lm.wikitext2.perplexity                                      14.05          16.68 REGRESSION
lm.wikitext2.top1_accuracy                                  0.4729                  0.4483 =
math.accuracy                                               0.2222                  0.1806 =
math.gsm8k.accuracy                                              0                 0.01667 =
memory.model_rss_mib                                         864.6                   864.5 =
memory.peak_rss_mib                                           1154                    1154 =
memory.weights_file_mib                                      256.6                    256.6 
multilingual.belebele.arb_Arab.accuracy                      0.175                   0.275 =
multilingual.belebele.arb_Arab.margin                       -11.68                  -12.14 =
multilingual.belebele.deu_Latn.accuracy                       0.25                     0.3 =
multilingual.belebele.deu_Latn.margin                        -9.33                  -10.44 =
multilingual.belebele.fra_Latn.accuracy                      0.275                    0.25 =
multilingual.belebele.fra_Latn.margin                       -8.321                  -9.283 =
multilingual.belebele.hin_Deva.accuracy                        0.2                     0.2 =
multilingual.belebele.hin_Deva.margin                       -10.06                   -9.49 =
multilingual.belebele.jpn_Jpan.accuracy                       0.35                     0.3 =
multilingual.belebele.jpn_Jpan.margin                       -6.438                  -7.319 =
multilingual.belebele.rus_Cyrl.accuracy                       0.35                   0.325 =
multilingual.belebele.rus_Cyrl.margin                       -4.335                  -5.397 =
multilingual.belebele.spa_Latn.accuracy                      0.225                     0.3 =
multilingual.belebele.spa_Latn.margin                       -6.959                  -7.857 =
multilingual.belebele.zho_Hans.accuracy                      0.475                   0.375 =
multilingual.belebele.zho_Hans.margin                       -4.298                  -4.686 =
multilingual.bits_per_byte                                   1.736          1.845 REGRESSION
multilingual.perplexity                                      17.24          20.62 REGRESSION
multilingual.top1_accuracy                                   0.372         0.3465 REGRESSION
multilingual.words.accuracy                                 0.7222                  0.6667 =
multilingual.words.margin                                     1.79                   1.608 =
reasoning.accuracy                                          0.6042                  0.5625 =
reasoning.arc_easy.accuracy                                   0.61                   0.615 =
reasoning.arc_easy.margin                                    1.148                   1.083 =
reasoning.margin                                             1.037                   1.034 =
repetition.distinct_2                                        0.575                  0.5387 =
repetition.repeated_4gram_rate                              0.3549                  0.3802 =
speed.decode_tokens_per_s                                    62.23                   56.95 =
speed.first_token_s                                        0.02809                 0.02959 =
speed.load_s                                                 2.817                    2.917 
speed.prefill_tokens_per_s                                    1576                    1523 =
stability.max_abs_logit                                      46.28                    46.22 
stability.nonfinite_logit_sequences                              0                       0 =
stability.nonfinite_weights                                      0                       0 =
stability.prefix_max_abs_diff                                    0                       0 =
stability.repeat_max_abs_diff                                    0                       0 =
distribution.js                                                  -                   0.02663
distribution.kl                                                  -                    0.1103
distribution.top1_agreement                                      -                    0.8121
distribution.total_variation                                     -                    0.1582

zero-mid-layer: regression; regressions: code.perplexity, lm.perplexity, lm.wikitext2.perplexity, multilingual.bits_per_byte
```

### Reading of the evidence

- Reproduced: an unmodified copy made through `llmscan.patch` is reported "no significant change" on every metric in all three comparisons that include one, with distribution KL exactly 0 and top-1 agreement 1.
- Preliminary: every deliberately damaged model is flagged as a regression. Zeroing the 2-D weights of one middle layer is caught by the perplexity metrics on both SmolLM2-135M and Qwen2.5-0.5B at every tier tried; heavy noise (0.3 of each matrix's std) is caught on nearly every capability.
- Preliminary: the size of the distribution shift (KL, JS, TV, top-1 agreement) orders the variants by how hard they were damaged.

## 4. What does not work, limitations, negative results

- Negative: at quick and lightweight tier, accuracy-type metrics (facts, reasoning, math, instruction following, coding) do **not** detect single-layer zeroing; only the token-level metrics do. The bundled sets have 12 to 72 items, so only large accuracy changes are detectable. Mild damage that does not move perplexity would go unnoticed at these tiers.
- Negative: in the standard run, zeroing a layer did not significantly change ARC-Easy, MMLU, GSM8K, HumanEval or Belebele accuracy for SmolLM2-135M. That model is at or near chance on MMLU, Belebele, GSM8K and HumanEval (0 pass), so these suites carry no signal for it.
- Negative: in the SmolLM2 quick comparison above, `speed.first_token_s` and `speed.prefill_tokens_per_s` were flagged for noise-0.3. The weights have the same shapes, so this was timing noise (per-repeat prefill samples 891, 900, 1375 tok/s against 1407 to 1521). The rule was then changed to compare the best repeat of each side; recomputing the comparison from the same result files no longer flags the speed metrics, and all other verdicts are unchanged. The printed table above is the original output. Speed verdicts remain a tolerance rule on a few repeats, not a statistical test, and are unreliable on a shared machine.
- The `full` tier was not run (time). `standard` was run once, on one model pair.
- No GPU was available; device and dtype options other than CPU float32 are untested. No model larger than 0.6B parameters was evaluated. GGUF models are not supported (the engine runs models through `llmscan.runtime`, which loads transformers checkpoints). TinyLlama was not run.
- Models are loaded fully into RAM by the runtime, so evaluation memory is bounded by model size, not by a constant. Only the evaluator's own bookkeeping is streaming.
- `stability.nonfinite_weights` is 6 and 12 for pythia-70m and pythia-160m. The affected tensors are the `attention.masked_bias` buffers (one value each; named in `details.tensors`), not trained weights. The metric counts every stored tensor and does not tell buffers from parameters. Pythia's `stability.max_abs_logit` of 847 and 1085 is reported as observed; I did not investigate it.
- Perplexity per token is only comparable between models sharing a tokenizer; use bits per byte across families. `eval.compare` marks token-level metrics "not comparable" when tokenizer digests differ.
- Base (non-instruct) models are prompted in completion style and instruct models through their chat template; scores of the two styles are not directly comparable. Qwen3 thinking output is not specially handled.
- "No significant change" is not a proof of equivalence. No equivalence test is implemented.
- Multiplicity is controlled per candidate over its primary metrics, not across candidates.
- The sandbox is defence in depth, not a security boundary for hostile code: without user namespaces it falls back to the audit hook and rlimits only (recorded in the result). Run untrusted models' code inside a container or VM.
- Remote data comes through the Hugging Face dataset viewer API; if that API changes or is unreachable, standard and full tiers fail with a clear error and the bundled tiers still work.
- Bundled data was written for this toolkit and is small. It is not a published benchmark and its scores should not be compared with published numbers.

## 5. Shared-file changes and requests

- `src/llmscan/ops/__init__.py`: added `"llmscan.eval"` to `MODULES` (the permitted line).
- `src/llmscan/runtime/__init__.py`: added `Model.score_tokens(ids, full=False)`: one forward pass returning, as numpy arrays, the log-probability of each actual next token, the top-1 ids, whether all logits were finite, the largest absolute logit, and optionally the full log-probability rows. Nothing existing was changed.
- This report is at `src/llmscan/eval/REPORT.md` to stay inside the team's paths.
- Requests: (1) the runtime owner should confirm `score_tokens` or fold it into the scoring API; (2) a GGUF-capable runtime backend would let `eval` cover quantised builds without changes here; (3) teams that write modified models should keep writing the patch manifest, which `eval.compare` reads to show what each candidate changed.
