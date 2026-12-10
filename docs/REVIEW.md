# Independent review of the toolkit integration

Reviewed: `devin/1796912764-toolkit` at `a87a685`, all 115 registered operations.
Branch with fixes: `toolkit/review`. Model: `HuggingFaceTB/SmolLM2-135M` (269 MB safetensors,
bf16/F16; largest tensor 49152 x 576), plus GGUF files made from it with `export.gguf` (F16, Q8_0)
and `convert.requantize` (Q4_K). CPU only, Python 3.11, `pip install -e '.[runtime]'`.

Every operation was run through `ops.run(name, params)` in a fresh process, with the result
serialised by `json.dumps(result, allow_nan=False)`, the SHA-256 of the input weight files compared
before and after, and peak RSS read from `resource.getrusage`.

## Findings

Severity: **high** = can destroy an input or defeats the purpose of the operation; **medium** =
wrong or misleading result; **low** = contract drift with no wrong result seen.

### Fixed on this branch

| # | Severity | Finding | Reproduction | Fix and regression test |
|---|---|---|---|---|
| F1 | high | Outputs that are not checkpoints (`csv`, `report`, `secret`, a JSON `out`, the CLI's `--result-file`) and the conversion writers were not checked against the operation's inputs. An output could be an input file, or a new path inside an input model directory (directly, through a symlink, or below a symlinked parent). Checkpoint writes through `apply_edit` / `write_like` were already guarded. | `git checkout a87a685 -- src && python -m unittest discover -s tests -p test_review_write_safety.py` fails; e.g. `merge.diff` with `csv=<model>/x.csv`, `lab.experiment` with `out` at or below `model`, `convert.*` with `out` below the source directory. | `d1e035b`: `Operation.validate` refuses any output parameter (`out`, `csv`, `report`, `secret`, `workdir`) that resolves to, is the same file as, or lies inside an input path; `io.convert` refuses a path inside the source; the CLI applies the same check to `--result-file`. Tests: `tests/test_review_write_safety.py` (9 tests). |
| F2 | medium | `compress.prune method=wanda` with a calibration file whose tensor names match nothing (the usual case: `compress.calibrate` on the model directory, then pruning its GGUF) reported success and published an unpruned copy (`tensors_selected: 0`, `tensors_changed: 0`). | `compress.calibrate model=smol out=calib.npz`, then `compress.prune model=smol.f16.gguf method=wanda calibration=calib.npz sparsity=0.3 out=x.gguf`. | Refuses before writing: "calibration ... has input norms for none of the selected tensors". Test: `test_merge_ops.Prune.test_wanda_refuses_calibration_that_matches_no_tensor`. `compress.prune_structured` already refused this case. |
| F3 | low | `watermark.blind_stat_capability` always loads a model with torch but declared no `requires`. | `ops.all_operations()`: `requires == ()`; the run imports torch (1822 MiB). | Declared `requires=("torch", "transformers")`; `docs/API.md` and `docs/CLI.md` regenerated. Test: `tests/test_review_contract.py`. |

### Reported, not fixed (a fix changes a contract, removes a feature, or needs research)

| # | Severity | Finding | Reproduction |
|---|---|---|---|
| R1 | high | **Removal outputs ship the removed watermark.** Every export made through `apply_edit` contains `llmscan-undo.bin`, the original bytes of every changed tensor. For watermark removal this is the marked model: `patch.rollback` on the sanitised directory rebuilds it byte for byte, and the owner's verifier detects it again. Affected: `watermark.blind_stat_sanitize`, `watermark.blind_remove_numeric`, `watermark.blind_remove_symmetry`, `watermark.canonicalize`, `watermark.collusion.attack`, `watermark.forensics.canonical_units`, `watermark.forensics.permute_units` (`watermark.forensics.scrub` writes no undo data). The reverse also holds: each copy from `watermark.collusion.embed` and `watermark.blind_stat_fixture_embed` carries the unmarked original. Not fixed because dropping undo data removes rollback for these operations (`patch.options(reversible=False)` exists for this). | `watermark.blind_stat_fixture_embed model=smol out=w_fix secret=s.json`; `watermark.blind_stat_sanitize model=w_fix out=w_san`; `patch.rollback export=w_san out=san_rb`; `watermark.blind_stat_fixture_verify secret=s.json` gives `w_fix`: bit_error 0.0, z 11596, detected; `w_san`: bit_error 0.500, z -3.3, not detected; `san_rb`: bit_error 0.0, z 11596, detected. |
| R2 | medium | **`watermark.blind_stat_detect` returns `watermark-evidence` with an extreme p-value on unmarked models edited by this toolkit.** The p-value's null does not cover edited checkpoints; the edits are listed only under `alternatives`. The detector also flags the output of `watermark.blind_stat_sanitize` (pair z 29.9), so a sanitised model reads as marked. | `compress.quantize model=smol grid=int8_row layers=0-3` then detect: `watermark-evidence`, p = 0.0, score 4.6. `compress.prune sparsity=0.3` then detect: `watermark-evidence`, p = 1.7e-76. Original model: `no-evidence`. Low-rank, noise edit: `no-evidence`; linear merge: `insufficient-evidence`. |
| R3 | medium | **`watermark.collusion.localize` returns `watermark-evidence` for any two copies that differ**, with no p-value or threshold: a noise edit of one tensor, a slerp merge, and a 7-tensor fine-tune all give it. Identical copies give `no-evidence`. | `watermark.collusion.localize models=[smol, <modify.tensor output>]`: `watermark-evidence`, score 0.965. |
| R4 | medium | **`watermark.forensics.diff` returns `watermark-evidence` for a plain copy.** A `cp -r` of the model differs only in `files.timestamps`, which the operation's own `alternatives` call ordinary. | `cp -r smol cpr`; `watermark.forensics.diff models=[smol, cpr]`: `watermark-evidence`, score 1.0, findings `["differs from the reference copy: files.timestamps"]`. |
| R5 | low | **Torch is imported outside `llmscan.runtime`** (ARCHITECTURE: "only `llmscan.runtime` imports torch"). All are imports inside functions, so `import llmscan` stays light, but they use `torch` and `m.model` directly instead of the runtime API. | `grep -rn "import torch" src/llmscan --include=*.py \| grep -v runtime/`: `jobs/worker.py:65`, `watermark/forensics/scrub.py:316`, `watermark/blind_removal/experiment.py:69`, `watermark/blind_func/attractor.py:27`, `watermark/collusion/capability.py:33`, and at module top level `watermark/blind_func/experiments/evalu.py:1` (a research script, not registered). |
| R6 | low | **13 of 51 writing operations have no `dry_run`** (ARCHITECTURE: front ends offer a dry run first): `compress.calibrate`, `merge.order_test`, `merge.sweep`, `modify.direction_extract`, `patch.apply`, `patch.recover`, `watermark.blind_stat_fixture_embed`, `watermark.collusion.attack`, `watermark.collusion.embed`, `watermark.forensics.canonical_units`, `watermark.forensics.permute_units`, `watermark.forensics.plant`, `watermark.forensics.scrub`. | `[o.name for o in ops.all_operations() if o.writes and "dry_run" not in {p.name for p in o.params}]` |
| R7 | low | **Seams between teams.** (a) 109 of 115 operations leave `Operation.formats` empty, so a front end cannot tell which accept GGUF. (b) GGUF support differs by team for the same kind of edit: `patch.*`, `merge.*`, `compress.prune/quantize/lowrank` work on GGUF; `modify.neuron/head/layer/ablate`, `compress.prune_structured`, `watermark.canonicalize`, `watermark.forensics.*_units` refuse GGUF tensor names ("unrecognised layout"); `watermark.blind_remove_*`, `lab.bake`, `steer.bake` refuse non-directories. All refusals are clear. (c) "Two checkpoints to compare" has six spellings: `model`+`base` (`merge.diff`), `export`+`source` (`patch.diff`), `models` (`watermark.forensics.diff`, `collusion.localize`, `eval.compare`), `model`+`other` (`lab.compare_models`), `a`+`b` (`watermark.forensics.verify`), `original`+`suspect` (`collusion.trace`). (d) The report file is `csv` in `merge.diff` and `report` in `patch.diff`; tensor selection is `pattern` (patch), `include`/`exclude`/`kinds` (merge, compress), `select` (modify), `tensors` (watermark). | See the table below and `Operation.describe()`. |
| R8 | low | **Peak memory above the size of the checkpoint** for some weight-only watermark operations on a 269 MB model: `watermark.collusion.trace` 1150 MiB, `collusion.embed` 915 MiB, `collusion.attack` 907 MiB, `theory_checks` 853 MiB, `blind_stat_sanitize` 770 MiB, `blind_stat_fixture_embed` 611 MiB (1178 MiB on GGUF, about twice its documented 20 bytes per element of the largest tensor). These match their docstrings (four to five float64 arrays of the largest tensor, 216 MiB each here) and are per tensor, not whole-model, but the bound scales with the embedding matrix: about 20 GiB for a 128k x 4096 vocabulary. | `watermark.collusion.trace original=smol suspect=<embed output>` under `/usr/bin/time -v`. |
| R9 | low | **Operations that never call `job.report` / `job.check`** cannot be cancelled: `watermark.collusion.simulate` (4.2 s here, grows with `users` x `length`), `watermark.blind_stat_tensor` (2.5 s), `watermark.forensics.plant`, `watermark.blind_inert`. | Run with a `Job` whose `progress` callback cancels: the callback is never called. |

### Checked and found sound

- **Write safety (after F1).** All 51 `writes=True` operations were run; no input weight file changed
  hash in any run. Checkpoint outputs go through `apply_edit`, `write_like` or the `io.convert`
  writers; other files go through `llmscan.atomic`. Refused for every writer tried: `out == model`,
  an existing output, a symlink to the source, a hard link to the source weights, a directory holding
  a hard link to them, a dangling symlink, a symlink that points inside the source, a new path inside
  the source. Every checkpoint export has `llmscan-patch.json` (directory) or
  `<out>.llmscan-patch.json` (file).
- **Cancellation.** 81 runs (safetensors and GGUF) were cancelled at the third progress report. None
  published an output. What remains is resume state only: `<out>.llmscan-job` (`apply_edit`) or
  `<out>.partial` + `<out>.journal` (converters), which `patch.recover` lists and cleans.
- **Resume.** `patch.scale`, `merge.linear`, `convert.precision`, `export.gguf`,
  `export.safetensors`, `modify.tensor`, `compress.prune` were cancelled at 50% and rerun: the output
  is byte-identical to an uninterrupted run. Rerunning with different parameters on the same `out`
  after a cancel gives the new parameters' result, not stale cached tensors.
- **JSON.** Every result of every run serialises with `allow_nan=False`.
- **Experimental flag.** 47 operations carry `experimental=True`, including every `watermark.*` operation and
  `eval.run` / `eval.compare`; the unflagged `lab.*`, `steer.compose/interpolate` and `eval.tasks` are
  plain inspection, arithmetic or listing.
- **Watermark wording.** No operation words `no-evidence` as "clean"; `blind_stat` states
  "'no-evidence' is not 'clean'". Removal operations return `insufficient-evidence` with "Transformed
  weights do not establish watermark removal". Positive verdicts without a calibrated basis are R2-R4.
- **Legacy CLI.** `llmscan --base smol --suspect ft` works (exit 0; writes `out/ft-vs-smol/{inventory.csv,
  delta.csv, effective_rank.png}`). It refuses to write below a group-writable directory, which
  includes a clone made under umask 002; this is the documented behaviour in the README.

## Operation by operation

`works` = returned a JSON result and left inputs unchanged; `refuses` = `OperationError` with the
message shown; no operation failed with another exception. Figures are peak RSS of the process.
Runtime operations (about 1.5 GiB and up) load the model in torch as float32; the GGUF column is `-`
where the operation takes no checkpoint or was not tried on GGUF. `[x]` marks a variant of the
parameters.

| Operation | writes | exp. | safetensors directory | GGUF (F16 unless noted) |
|---|---|---|---|---|
| `compress.apply_lora` | yes |  | works, 71 MiB | - |
| `compress.calibrate` | yes |  | works, 1537 MiB | - |
| `compress.extract_lora` | yes |  | works, 88 MiB | works, 81 MiB |
| `compress.lowrank` | yes |  | works, 91 MiB | works, 87 MiB |
| `compress.prune` | yes |  | works, 73 MiB | works, 58 MiB; [wanda] refuses, 48 MiB: calibration /home/ubuntu/review/out/calib.npz has input norms for none of the selected tensors of /h |
| `compress.prune_structured` | yes |  | works, 80 MiB | refuses, 48 MiB: no mlp groups recognised in /home/ubuntu/review/smol.f16.gguf for the selected layers |
| `compress.quant_error` |  |  | works, 70 MiB | works, 70 MiB |
| `compress.quantize` | yes |  | works, 72 MiB | works, 770 MiB |
| `convert.precision` | yes |  | works, 202 MiB | refuses, 48 MiB: /home/ubuntu/review/smol.f16.gguf is a GGUF file; use export.safetensors |
| `convert.requantize` | yes |  | works, 268 MiB | works, 272 MiB |
| `eval.compare` |  | yes | works, 2178 MiB | - |
| `eval.run` |  | yes | works, 1536 MiB | refuses, 48 MiB: /home/ubuntu/review/smol.f16.gguf: evaluation runs a model, which needs a Hugging Face model directo |
| `eval.tasks` |  |  | works, 48 MiB | - |
| `export.gguf` | yes |  | works, 186 MiB | refuses, 48 MiB: /home/ubuntu/review/smol.f16.gguf is a GGUF file; use convert.requantize |
| `export.safetensors` | yes |  | works, 186 MiB | works, 211 MiB |
| `formats.support` |  |  | works, 48 MiB | works, 48 MiB |
| `hash.tensors` |  |  | works, 151 MiB | works, 146 MiB |
| `hash.verify` |  |  | works, 63 MiB | works, 149 MiB |
| `history.lineage` |  |  | works, 47 MiB | - |
| `history.list` |  |  | works, 48 MiB | - |
| `history.record` | yes |  | works, 47 MiB | - |
| `history.show` |  |  | works, 48 MiB | - |
| `inspect.architecture` |  |  | works, 48 MiB | works, 48 MiB |
| `inspect.breakdown` |  |  | works, 48 MiB | works, 48 MiB |
| `inspect.metadata` |  |  | works, 53 MiB | works, 48 MiB |
| `inspect.stats` |  |  | works, 66 MiB | works, 66 MiB |
| `inspect.summary` |  |  | works, 48 MiB | works, 48 MiB |
| `inspect.tensor` |  |  | works, 62 MiB | works, 59 MiB |
| `lab.attention` |  |  | works, 1537 MiB | - |
| `lab.bake` | yes | yes | works, 63 MiB | refuses, 48 MiB: /home/ubuntu/review/smol.f16.gguf is not a model directory |
| `lab.causal` |  | yes | works, 1537 MiB | - |
| `lab.compare_models` |  |  | works, 2099 MiB | - |
| `lab.compare_prompts` |  |  | works, 1537 MiB | - |
| `lab.devices` |  |  | works, 545 MiB | - |
| `lab.experiment` | yes |  | works, 1537 MiB | - |
| `lab.features` |  | yes | works, 1537 MiB | - |
| `lab.find_neurons` |  | yes | works, 1537 MiB | - |
| `lab.intervene` |  |  | works, 1536 MiB | - |
| `lab.model` |  |  | works, 1537 MiB | refuses, 571 MiB: cannot load /home/ubuntu/review/smol.f16.gguf: /home/ubuntu/review/smol.f16.gguf is not a model dire |
| `lab.neuron` |  |  | works, 1537 MiB | - |
| `lab.patch` |  | yes | works, 1537 MiB | - |
| `lab.replay` |  |  | works, 1536 MiB | - |
| `lab.trace` |  |  | works, 1537 MiB | - |
| `merge.behavior` |  |  | works, 2412 MiB | - |
| `merge.breadcrumbs` | yes |  | works, 295 MiB | - |
| `merge.dare` | yes |  | works, 286 MiB | - |
| `merge.diff` |  |  | works, 288 MiB | works, 276 MiB |
| `merge.interaction` |  | yes | works, 153 MiB | works, 129 MiB |
| `merge.linear` | yes |  | works, 247 MiB | works, 232 MiB |
| `merge.order_test` | yes | yes | works, 214 MiB | - |
| `merge.restore` | yes |  | works, 96 MiB | - |
| `merge.slerp` | yes |  | works, 248 MiB | works, 232 MiB |
| `merge.sweep` | yes |  | works, 2540 MiB | - |
| `merge.task_arithmetic` | yes |  | works, 286 MiB | works, 267 MiB |
| `merge.ties` | yes |  | works, 316 MiB | works, 297 MiB |
| `modify.ablate` | yes | yes | works, 67 MiB | refuses, 48 MiB: unrecognised layout: expected Llama-style (self_attn.o_proj) or GPT-NeoX (attention.dense) tensor na |
| `modify.ablate_search` |  | yes | works, 1537 MiB | - |
| `modify.compare` |  |  | works, 1537 MiB | - |
| `modify.direction_analyze` |  | yes | works, 54 MiB | - |
| `modify.direction_extract` | yes | yes | works, 1537 MiB | - |
| `modify.head` | yes |  | works, 54 MiB | refuses, 48 MiB: unrecognised layout: expected Llama-style (self_attn.o_proj) or GPT-NeoX (attention.dense) tensor na |
| `modify.head_inspect` |  |  | works, 48 MiB | refuses, 48 MiB: unrecognised layout: expected Llama-style (self_attn.o_proj) or GPT-NeoX (attention.dense) tensor na |
| `modify.layer` | yes |  | works, 64 MiB | refuses, 48 MiB: unrecognised layout: expected Llama-style (self_attn.o_proj) or GPT-NeoX (attention.dense) tensor na |
| `modify.neuron` | yes |  | works, 64 MiB | refuses, 48 MiB: unrecognised layout: expected Llama-style (self_attn.o_proj) or GPT-NeoX (attention.dense) tensor na |
| `modify.neuron_inspect` |  |  | works, 264 MiB | - |
| `modify.preview` |  |  | works, 1540 MiB | - |
| `modify.tensor` | yes |  | works, 70 MiB | works, 58 MiB |
| `patch.apply` | yes |  | works, 48 MiB | works, 48 MiB |
| `patch.create` | yes |  | works, 48 MiB | works, 48 MiB |
| `patch.diff` |  |  | works, 60 MiB | works, 58 MiB |
| `patch.hash` |  |  | works, 48 MiB | works, 48 MiB |
| `patch.recipe_apply` | yes |  | works, 71 MiB | - |
| `patch.recipe_check` |  |  | works, 48 MiB | - |
| `patch.recipe_save` | yes |  | works, 48 MiB | - |
| `patch.recover` | yes |  | works, 48 MiB | - |
| `patch.rollback` | yes |  | works, 48 MiB | works, 48 MiB |
| `patch.scale` | yes |  | [ft] works, 71 MiB; [file] works, 71 MiB | works, 58 MiB |
| `patch.validate` |  |  | works, 61 MiB | works, 48 MiB |
| `patch.verify` |  |  | works, 48 MiB | works, 48 MiB |
| `steer.apply` |  | yes | works, 1537 MiB | - |
| `steer.bake` | yes | yes | works, 66 MiB | refuses, 48 MiB: /home/ubuntu/review/smol.f16.gguf is not a model directory |
| `steer.compose` | yes |  | works, 48 MiB | - |
| `steer.extract` | yes | yes | works, 1537 MiB | - |
| `steer.interpolate` | yes |  | works, 48 MiB | - |
| `watermark.blind_attractor` |  | yes | works, 1537 MiB | - |
| `watermark.blind_func_scan` |  | yes | works, 63 MiB | works, 48 MiB |
| `watermark.blind_gauge` |  | yes | works, 50 MiB | works, 48 MiB |
| `watermark.blind_inert` |  | yes | works, 59 MiB | works, 48 MiB |
| `watermark.blind_remove_numeric` | yes | yes | works, 76 MiB | refuses, 47 MiB: blind removal currently exports safetensors only; GGUF is unsupported |
| `watermark.blind_remove_symmetry` | yes | yes | works, 72 MiB | refuses, 47 MiB: blind removal currently exports safetensors only; GGUF is unsupported |
| `watermark.blind_stat_capability` |  | yes | works, 1822 MiB | - |
| `watermark.blind_stat_detect` |  | yes | works, 290 MiB | works, 140 MiB |
| `watermark.blind_stat_fixture_embed` | yes | yes | works, 611 MiB | works, 1178 MiB |
| `watermark.blind_stat_fixture_verify` |  | yes | works, 422 MiB | - |
| `watermark.blind_stat_sanitize` | yes | yes | works, 770 MiB | works, 418 MiB |
| `watermark.blind_stat_tensor` |  | yes | works, 131 MiB | works, 134 MiB |
| `watermark.canonicalize` | yes | yes | works, 131 MiB | refuses, 48 MiB: unsupported architecture: no known MLP/attention layout found |
| `watermark.collusion.attack` | yes | yes | works, 907 MiB | works, 580 MiB |
| `watermark.collusion.capability` |  | yes | works, 2033 MiB | - |
| `watermark.collusion.embed` | yes | yes | works, 915 MiB | works, 915 MiB |
| `watermark.collusion.localize` |  | yes | works, 351 MiB | works, 241 MiB |
| `watermark.collusion.simulate` |  | yes | works, 90 MiB | - |
| `watermark.collusion.trace` |  | yes | works, 1150 MiB | works, 1150 MiB |
| `watermark.forensics.canonical_units` | yes | yes | works, 72 MiB | refuses, 48 MiB: no supported MLP blocks found (LLaMA-style or GPT-NeoX-style names) |
| `watermark.forensics.diff` |  | yes | works, 79 MiB | works, 56 MiB |
| `watermark.forensics.permute_units` | yes | yes | works, 76 MiB | refuses, 48 MiB: no supported MLP blocks found (LLaMA-style or GPT-NeoX-style names) |
| `watermark.forensics.plant` | yes | yes | works, 56 MiB | refuses, 47 MiB: channel metadata does not apply to smol.f16.gguf |
| `watermark.forensics.scan` |  | yes | works, 108 MiB | works, 48 MiB |
| `watermark.forensics.scrub` | yes | yes | works, 111 MiB | works, 59 MiB |
| `watermark.forensics.verify` |  | yes | works, 75 MiB | works, 56 MiB |
| `watermark.theory_bounds` |  | yes | works, 48 MiB | - |
| `watermark.theory_channels` |  | yes | works, 52 MiB | works, 52 MiB |
| `watermark.theory_checks` |  | yes | works, 853 MiB | works, 853 MiB |
| `watermark.theory_leak` |  | yes | works, 2106 MiB | - |
| `watermark.theory_symmetries` |  | yes | works, 2225 MiB | - |

Parameters used are in the order the operations depend on each other: conversions first, then
edits of `smol` (scale, noise on `mlp` tensors, neuron/head/layer edits, merges of those, pruning,
quantisation, low rank, LoRA extract/apply), then watermark embed / detect / remove on those outputs,
then the runtime operations with 4 to 16 short prompts and `max_new_tokens` of 8 to 16. `ft` is
`smol` with the seven layer-3 matrices changed.

## Not checked

- Models other than SmolLM2-135M: no sharded safetensors, no model above 2 GiB, no architecture
  other than Llama-style, no GPU or MPS.
- Operations that take a GGUF were tried on GGUF for 66 of 115; the rest take no checkpoint, need a
  model directory by design, or were not tried.
- Cancellation and resume of runtime operations (`lab.*`, `eval.*`, `steer.*`, `merge.sweep`) and of
  jobs through `llmscan.jobs` (`handle.resume`); crash (SIGKILL) and power-loss recovery; disk-full
  behaviour.
- Concurrent writers to the same `out`, and the other-user threat model of `llmscan.atomic`.
- The web app and server front end, beyond the fact that it serialises with `allow_nan=False`.
- Whether detector thresholds and p-values are calibrated as `docs/research/` claims; only the
  cases in R2-R4 were measured.
- Statistical correctness of merges, pruning and quantisation beyond "runs, changes the expected
  tensors, leaves a valid checkpoint"; evaluation scores were not compared with published numbers.
- `ResourceWarning: subprocess ... is still running` appears in the test suite; not investigated.
