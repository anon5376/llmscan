# llmscan.eval

Measure a model, then measure a modified copy and learn what changed. All three operations are
`experimental` until independently validated.

```
llmscan run eval.tasks tier=quick                         # what a tier runs, with data licenses
llmscan run eval.run model=DIR tier=quick out=base.json   # one model
llmscan run eval.compare models=BASE,EDIT1,EDIT2 tier=quick out=cmp/   # N models against a baseline
llmscan run eval.compare models=base.json,edit.json       # or reuse result files
```

```python
from llmscan import eval as ev
base = ev.run("models/base", {"tier": "quick"})
edit = ev.run("models/edit", {"tier": "quick"}, reference="models/base")
print(ev.render(ev.compare([base, edit])))
```

## Tiers

| Tier | Data | Network | Intended for |
|---|---|---|---|
| `quick` | a seeded sample of the bundled sets | none | a laptop CPU, about a minute for a 135M model |
| `lightweight` | all bundled sets | none | ordinary hardware |
| `standard` | lightweight + samples of WikiText-2, ARC-Easy, MMLU, GSM8K, HumanEval, Belebele (8 languages) | downloads once into the cache | a workstation |
| `full` | lightweight + those suites in full | downloads once | research hardware |

Bundled data and every license: `data/LICENSES.md`.

## What is measured

| Capability | Metrics | How |
|---|---|---|
| language modeling, perplexity | `lm.perplexity`, `lm.bits_per_byte`, `lm.top1_accuracy` | token log-likelihood of held-out text; bits per UTF-8 byte is comparable across tokenizers, perplexity is not |
| coding | `code.*` (likelihood of Python), `coding.pass_rate` | completion of a function stub, tests run in the sandbox |
| reasoning, factual accuracy | `reasoning.accuracy`, `facts.accuracy`, `*.margin` | multiple choice by log-likelihood of each option; margin is correct minus best wrong, in nats |
| mathematics | `math.accuracy` | few-shot prompt, greedy answer, exact numeric match |
| instruction following | `instruct.pass_rate`, `instruct.check_rate` | greedy reply (chat template when the model has one), mechanical checks |
| multilingual | `multilingual.bits_per_byte` (per language in `details`), `multilingual.words.accuracy` | likelihood and word translation choice |
| output coherence | `coherence.wordlike_rate`, `coherence.reference_nll` | surface proxy; with a reference model, the negative log-likelihood of the generated text under it |
| repetition and degeneration | `repetition.repeated_4gram_rate`, `repetition.distinct_2` | on greedy continuations |
| behavioral consistency | `consistency.paraphrase_agreement` | same choice across paraphrases of a question |
| inference speed | `speed.prefill_tokens_per_s`, `speed.decode_tokens_per_s`, `speed.first_token_s`, `speed.load_s` | fresh process, warm-up, median of repeats |
| memory consumption | `memory.peak_rss_mib`, `memory.model_rss_mib`, `memory.weights_file_mib`, `memory.cuda_peak_mib` | fresh process |
| numerical stability | `stability.nonfinite_logit_sequences`, `stability.nonfinite_weights`, `stability.repeat_max_abs_diff`, `stability.prefix_max_abs_diff`, `stability.max_abs_logit` | every scored sequence is checked; weights are scanned through the memory-mapped reader |
| output-distribution differences | `distribution.kl`, `.js`, `.total_variation`, `.top1_agreement` | next-token distributions of model and reference at the same positions |

Generation is greedy, so results are deterministic on one machine and software version. `seed`
selects the rows and drives the resampling.

## Results

`eval.run` returns and writes `llmscan.eval.result/1`: the complete configuration and its hash,
model files and tokenizer digest (and the edit recipe if the model came from `apply_edit`),
software versions, the SHA-256 and license of every data set, each metric with a 95% interval
(Wilson for proportions, item-level bootstrap otherwise), per-item scores (`items`), generated
samples, wall time per stage and peak memory. `config=RESULT.json` repeats a run exactly.

## Regression detection

`eval.compare` pairs the items of each candidate with the baseline's. Per metric: a paired
bootstrap interval of the difference and a paired sign-flip permutation p-value (exact up to 14
differing items). P-values of all primary metrics of all candidates are adjusted together (Holm;
`correction=bh` for false discovery rate). A regression needs an adjusted p below `alpha`, the
wrong direction, and a change above the metric's tolerance. Tests that cannot reach `alpha` with
the items they have are marked and left out of the family (Tarone 1990). Speed, memory and
stability have no item-level sample, so they are judged by stated tolerance rules and listed
separately (`system_regressions`); only stability failures affect the verdict.

Limits to keep in mind: small tiers detect only large damage; "no significant change" is not
proof of equivalence; the bundled sets are small and written for this toolkit.

## Sandbox

Generated code runs in a child process with a new user and network namespace (Linux), an empty
environment, `python -I -S -B`, CPU, memory, file-size and process limits, a wall-clock timeout
and an audit hook that refuses sockets, subprocesses and writes outside its directory. Where no
network isolation can be verified, coding tasks are skipped and the result says so. This is
containment for model output that is wrong, not a boundary against code written to escape; run
inside a container or VM for that.

## Memory

One model is loaded at a time. Beyond the model: one `[window, vocab]` float32 block while
scoring. The distribution comparison stores each side's probe log-probabilities on disk as
float16 and reads them through a memory map 32 positions at a time. The model itself must fit
in RAM or VRAM as `llmscan.runtime` loads it.
