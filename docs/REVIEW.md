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
| R1 | high | **Fixed in round 2, see below.** **Removal outputs ship the removed watermark.** Every export made through `apply_edit` contains `llmscan-undo.bin`, the original bytes of every changed tensor. For watermark removal this is the marked model: `patch.rollback` on the sanitised directory rebuilds it byte for byte, and the owner's verifier detects it again. Affected: `watermark.blind_stat_sanitize`, `watermark.blind_remove_numeric`, `watermark.blind_remove_symmetry`, `watermark.canonicalize`, `watermark.collusion.attack`, `watermark.forensics.canonical_units`, `watermark.forensics.permute_units` (`watermark.forensics.scrub` writes no undo data). The reverse also holds: each copy from `watermark.collusion.embed` and `watermark.blind_stat_fixture_embed` carries the unmarked original. Not fixed because dropping undo data removes rollback for these operations (`patch.options(reversible=False)` exists for this). | `watermark.blind_stat_fixture_embed model=smol out=w_fix secret=s.json`; `watermark.blind_stat_sanitize model=w_fix out=w_san`; `patch.rollback export=w_san out=san_rb`; `watermark.blind_stat_fixture_verify secret=s.json` gives `w_fix`: bit_error 0.0, z 11596, detected; `w_san`: bit_error 0.500, z -3.3, not detected; `san_rb`: bit_error 0.0, z 11596, detected. |
| R2 | medium | **Open by decision, see round 2.** **`watermark.blind_stat_detect` returns `watermark-evidence` with an extreme p-value on unmarked models edited by this toolkit.** The p-value's null does not cover edited checkpoints; the edits are listed only under `alternatives`. The detector also flags the output of `watermark.blind_stat_sanitize` (pair z 29.9), so a sanitised model reads as marked. | `compress.quantize model=smol grid=int8_row layers=0-3` then detect: `watermark-evidence`, p = 0.0, score 4.6. `compress.prune sparsity=0.3` then detect: `watermark-evidence`, p = 1.7e-76. Original model: `no-evidence`. Low-rank, noise edit: `no-evidence`; linear merge: `insufficient-evidence`. |
| R3 | medium | **Fixed in round 2.** **`watermark.collusion.localize` returns `watermark-evidence` for any two copies that differ**, with no p-value or threshold: a noise edit of one tensor, a slerp merge, and a 7-tensor fine-tune all give it. Identical copies give `no-evidence`. | `watermark.collusion.localize models=[smol, <modify.tensor output>]`: `watermark-evidence`, score 0.965. |
| R4 | medium | **Fixed in round 2.** **`watermark.forensics.diff` returns `watermark-evidence` for a plain copy.** A `cp -r` of the model differs only in `files.timestamps`, which the operation's own `alternatives` call ordinary. | `cp -r smol cpr`; `watermark.forensics.diff models=[smol, cpr]`: `watermark-evidence`, score 1.0, findings `["differs from the reference copy: files.timestamps"]`. |
| R5 | low | **Fixed in round 2 except five research scripts.** **Torch is imported outside `llmscan.runtime`** (ARCHITECTURE: "only `llmscan.runtime` imports torch"). All are imports inside functions, so `import llmscan` stays light, but they use `torch` and `m.model` directly instead of the runtime API. | `grep -rn "import torch" src/llmscan --include=*.py \| grep -v runtime/`: `jobs/worker.py:65`, `watermark/forensics/scrub.py:316`, `watermark/blind_removal/experiment.py:69`, `watermark/blind_func/attractor.py:27`, `watermark/collusion/capability.py:33`, and at module top level `watermark/blind_func/experiments/evalu.py:1` (a research script, not registered). |
| R6 | low | **Round 2: added to the five that use `apply_edit`.** **13 of 51 writing operations have no `dry_run`** (ARCHITECTURE: front ends offer a dry run first): `compress.calibrate`, `merge.order_test`, `merge.sweep`, `modify.direction_extract`, `patch.apply`, `patch.recover`, `watermark.blind_stat_fixture_embed`, `watermark.collusion.attack`, `watermark.collusion.embed`, `watermark.forensics.canonical_units`, `watermark.forensics.permute_units`, `watermark.forensics.plant`, `watermark.forensics.scrub`. | `[o.name for o in ops.all_operations() if o.writes and "dry_run" not in {p.name for p in o.params}]` |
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

## Round 2: decisions applied, further findings, more models

Base: `devin/1796912764-toolkit` merged into `toolkit/review` (integrity and watermark-schemes
included, 132 operations). The R-numbers refer to the table above.

### Fixed in round 2

| # | Severity | What changed | Regression test |
|---|---|---|---|
| R1 | high | `patch.withholds_undo` (one decorator in `llmscan/patch/__init__.py`) runs an operation with `patch.options(undo=False)`: the export gets no `llmscan-undo.bin`, the manifest has `undo: null` and `undo_withheld: {reason, source_id, kept_elsewhere}`, and the per-tensor records omit `before_sha256`. `patch.rollback` refuses with "exported with undo data withheld ... its source has id ...". Each of these operations takes `undo=PATH` (default none): the undo data is written there, atomically; the path must be new and outside the model and the export. `patch.rollback export=X patch=PATH` still works with it. Applied to: `watermark.blind_stat_sanitize`, `watermark.blind_remove_numeric`, `watermark.blind_remove_symmetry`, `watermark.canonicalize`, `watermark.collusion.attack`, `watermark.collusion.embed`, `watermark.blind_stat_fixture_embed`, `watermark.forensics.canonical_units`, `watermark.forensics.permute_units`, `watermark.scheme_embed`, `watermark.scheme_attack`. All other writers keep rollback. Manifests and history of these operations hold the recipe, per-tensor aggregate statistics and output hashes; no key, no pre-edit values, no per-element list (but see R10). | `tests/test_review_undo.py` (6 tests): sanitised output cannot be rolled back and the fixture stays undetected; no undo file and no key or `before_sha256` in the manifest; `undo=PATH` round trip; bad `undo` paths refused; `patch.scale` still rolls back. |
| R3 | medium | `watermark.collusion.localize` returns `watermark-evidence` only if (a) a tensor of at least 1000 weights differs in a two-level pattern (step variation at most 0.30 for at least 90 % of the differing weights, the shape `collusion.embed` writes), or (b) a tensor is an exact row/column permutation of the other copy. Otherwise `insufficient-evidence`; identical copies give `no-evidence`. The rule and what it was calibrated against (scale, noise, linear and slerp merges, low-rank, quantisation, pruning, low-bit and sanitise edits: none meets it; dense and sparse fingerprints do) are stated in `assumptions`. It is decided before the tensor list is truncated for display. | `tests/test_review_evidence.py`. On real models: Qwen2.5-0.5B and pythia-70m, two `collusion.embed` copies: `watermark-evidence`; model vs its `compress.quantize` output: `insufficient-evidence`. |
| R4 | medium | `watermark.forensics.diff` reports `files.timestamps` and `download.records` under `environment_channels` and does not count them as evidence. A `cp -r` copy gives `no-evidence` (seen on SmolLM2, Qwen, pythia, TinyLlama). A planted metadata, JSON key order or extra-file difference is still `watermark-evidence`. `tests/test_forensics_scan.py` expected a timestamp-only plant to be evidence; that one expectation was changed to `no-evidence` as decided, the other channels are unchanged. | `tests/test_review_evidence.py`, `tests/test_forensics_scan.py` |
| R5 | low | Torch is reached through `llmscan.runtime._torch()` in `jobs/worker.py`, `watermark/forensics/scrub.py`, `watermark/schemes/{training,uchida,greedy_residuals,instructional}.py`, `watermark/blind_removal/experiment.py`, `watermark/blind_func/attractor.py`, `watermark/collusion/capability.py`. **Left:** the five unregistered research scripts `watermark/blind_func/experiments/{evalu,exp_fp,exp_noise,exp_removal,exp_station}.py`, which import torch at module top level and are run by hand. | `tests/test_review_contract.py` walks the AST of every module and allows `import torch`/`transformers` only in `llmscan/runtime/` and those five files. |
| R6 | low | `dry_run` added to the five operations whose edit goes through `apply_edit`: `watermark.blind_stat_fixture_embed`, `watermark.collusion.embed`, `watermark.collusion.attack`, `watermark.forensics.canonical_units`, `watermark.forensics.permute_units`. **Left, because they do not write through `apply_edit`:** `patch.apply` (`container.reconstruct`), `patch.recover` (cleans a journal), `watermark.forensics.plant` and `watermark.forensics.scrub` (raw byte copy, by design), `compress.calibrate`, `modify.direction_extract`, `watermark.scheme_calibrate` (write an `.npz` data file), `merge.order_test`, `merge.sweep`, `watermark.scheme_bench` (work directories). | `tests/test_review_dry_run.py` |
| F4 | medium | Found on pythia-70m. GPT-NeoX checkpoints hold `attention.masked_bias = -inf`. `merge.ties` (and every method that subtracts a base) wrote **NaN** into those six tensors (`summary.non_finite_after: 6`, no refusal), and `merge.linear`, `merge.ties` and `merge.diff` returned NaN/Infinity, so the CLI and the server failed to serialise the result. Now a non-finite value that all inputs share is kept as it is and left out of the norms; `merge.diff` reports zero difference for it and counts a value that is non-finite on one side only in `non_finite_differences`. | `tests/test_review_nonfinite.py` (fails before the fix). pythia-70m: `merge.ties` output keeps `-inf`; results are JSON. |

### Open

| # | Severity | Finding | Reproduction |
|---|---|---|---|
| R2 | medium | Unchanged by decision (the detector is frozen for the blind round). `watermark.blind_stat_detect` returns `watermark-evidence` on unmarked models after `compress.quantize` (p = 0.0) and `compress.prune` (p = 1.7e-76), and on `watermark.blind_stat_sanitize` output. The operation's `alternatives` now says so. For the scientific reviewer. | as R2 above |
| R11 | low | `watermark.blind_stat_fixture_verify` peaks at 1863 MiB on Qwen2.5-0.5B (988 MB of weights), about twice the checkpoint; same class as R8. | `/usr/bin/time -v llmscan run watermark.blind_stat_fixture_verify model=w_fix secret=secret.json` |
| R12 | low | Fixture secrets: `watermark.blind_stat_fixture_embed secret=PATH` writes the key in clear JSON wherever the caller says. F1 stops it landing inside the source; nothing stops a caller choosing a path next to the export. The key is not in the manifest or history. Left as is: the path is an explicit parameter. | `cat secret.json` |

### Other models and layouts (CPU)

A matrix of 51 calls covering every group (inspect, integrity, hash, convert/export, patch, modify,
compress, merge, compare, watermark, lab, eval), each in a fresh process with the strict-JSON and
source-hash checks of round 1. Source weight files were unchanged after every run.

| Model | Result | Notes |
|---|---|---|
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (one 2.2 GB safetensors file) | 50 work, 1 refuses as intended (`patch.rollback` on sanitised output) | Weight-only operations peak below 600 MiB, except the watermark writers: `collusion.embed` 2295 MiB, `blind_stat_sanitize` 2108 MiB, `blind_stat_fixture_embed` 1780 MiB, `blind_stat_fixture_verify` 1279 MiB (R8). `integrity.scan` takes 222 s. Runtime operations peak at 7-12 GiB. |
| `Qwen/Qwen2.5-0.5B` (988 MB, BF16) | 50 work, 1 refuses as intended | `watermark.collusion.embed` peaks at 3940 MiB, four times the checkpoint (R8). |
| `EleutherAI/pythia-70m` (GPT-NeoX) | 48 work after F4; `export.gguf` refuses clearly ("model_type 'gpt_neox' has no GGUF tensor layout"), so `export.safetensors` had no input; `patch.rollback` on sanitised output refuses as intended; `merge.linear`, `merge.ties`, `merge.diff` failed before F4 | `modify.neuron`, `modify.head`, `modify.layer`, `compress.*`, `lab.*`, `eval.run` work on this architecture. |
| SmolLM2-135M re-split into 3 safetensors shards with an index (made with `safetensors.torch`, not with llmscan) | 23 of 23 work, plus the intended rollback refusal | Exports keep the three-shard layout and the index; `patch.rollback` output is byte-identical to the source shards; `patch.apply` output equals the export; `hash.verify` of the sharded copy against the single-file model's manifest passes; `convert.precision` writes one file. |

On all three models: fixture embed is detected (z 22225-33165), is not detected after
`blind_stat_sanitize` (z 0.05-0.1), and rollback of the sanitised copy is refused; two
`collusion.embed` copies give `watermark-evidence` and model-vs-quantised gives
`insufficient-evidence` (Qwen, pythia, TinyLlama); a `cp -r` copy gives `no-evidence`.

### Jobs layer (`llmscan jobs`), on TinyLlama

| Check | Result |
|---|---|
| `llmscan patch scale --pattern '*' --factor 1.01 --jobs-dir J` | done in 182 s, peak 1858 MiB |
| Same with `--detach`, `kill -9` of the worker at 81 % | `jobs list` shows `crashed`; no `out`, only `out.llmscan-job` and the job's `work/` cache. `llmscan jobs resume ID`: attempt 2, `resumed_tensors: 201`, done in 112 s; `model.safetensors` SHA-256 equals the uninterrupted run; `patch.verify source=auto` ok; `patch.rollback` of it reproduces the source SHA-256; staging and cache removed. |
| `merge linear --detach`, `llmscan jobs cancel ID` at 39 % | `jobs wait` exits 130, state `cancelled`, no `out`. `jobs resume`: `resumed_tensors: 86`, done; SHA-256 equals an uninterrupted `merge.linear`. |

`llmscan-undo.bin` of the resumed run differs from the uninterrupted one in its trailing bytes
(same size); it restores the source exactly, so this was not pursued.

One trap for whoever runs the suite: `test_ctrl_c_cancels_the_worker_of_a_job` times out when the
suite is started as a background shell job (`... &`), because such jobs ignore SIGINT. In the
foreground it passes.

## Round 3: R10, seed withheld

Base: integration at `7d98bc3` merged into `toolkit/review`.

### Demonstrated before the fix (SmolLM2-135M)

`watermark.blind_stat_fixture_embed family=F key=owner-key pattern=mlp`, then
`watermark.blind_stat_sanitize` with defaults, then an inverse built from nothing but the export:
read `recipe.seed` (0) from `llmscan-patch.json`, recompute each block's permutation with
`sanitize._rng(seed, prefix, "perm")` and apply its `argsort`. Owner verifier
(`watermark.blind_stat_fixture_verify`):

| Family | marked z | sanitized z | inverted z |
|---|---|---|---|
| spread | 179.09 | -0.05 | 178.96 |
| projection | 151.79 (bit error 0.0) | 0.38 (bit error 0.50) | 151.79 (bit error 0.0) |

The mark comes back in full. Severity raised to high. Only the permutation was inverted
(`noise` defaults to 0); subtracting seeded noise was not built.

### Fixed

| # | Severity | What changed | Regression test |
|---|---|---|---|
| R10 | high | `patch.withholds_undo` now also handles `seed` for any wrapped operation that declares it (`patch.SEED_PARAM`, default none): with no seed it draws 63 bits from `os.urandom`; under `patch.options(seed=False)` `apply_edit` replaces every `seed` in the recipe by `"withheld"` before the manifest, history, journal and dry-run preview are written, and the wrapper does the same to the result. An explicit `seed=` gives byte-identical output. These runs keep no resume cache (the journal key no longer identifies the random draw). Applies to `watermark.blind_stat_sanitize`, `watermark.blind_remove_symmetry`, `watermark.blind_remove_numeric`, `watermark.collusion.attack`, `watermark.scheme_attack` (which gains a `seed` parameter; it was reachable only through `options`). Contract change by decision: `seed` default 0 becomes none, and these exports are not reproducible from their recipe (`docs/ARCHITECTURE.md`). | `tests/test_review_seed.py` (24 of its checks fail on the previous tree) |

After the fix on SmolLM2-135M (spread): the manifest says `seed: "withheld"`, and the same inverse
(using the literal `withheld` as the seed, all an attacker has) gives z = -0.85, not detected; sanitized z = 2.56.

### Audit of the other `withholds_undo` operations

Looked for anything in the export, manifest, history or result that lets the holder invert the transform.

| Operation | Random? | Result |
|---|---|---|
| `watermark.blind_stat_sanitize` | permutation, noise, low bits | fixed (R10) |
| `watermark.blind_remove_symmetry` | permute, scale, rotate, residual from `seed` | fixed (R10); recipe showed `seed: 0` |
| `watermark.blind_remove_numeric` | noise and others from `seed` | fixed (R10) |
| `watermark.collusion.attack` | per-tensor draws from `seed` | fixed (R10) |
| `watermark.scheme_attack` | noise, permute, finetune from `seed` | fixed (R10) |
| `watermark.canonicalize`, `watermark.forensics.canonical_units` | none; a sort, many-to-one | nothing to invert |
| `watermark.forensics.scrub` | none; drops metadata | manifest lists dropped field names, not values; the planted value is not in the export |

Listed, not fixed:

| # | Severity | Finding | Reproduction |
|---|---|---|---|
| R13 | low | `watermark.scheme_attack kind=merge` records `amount` and the path of `other` in the recipe. A holder who also has `other` can solve `(out - amount*other)/(1 - amount)` for the source up to rounding. Hiding `amount` would make the manifest useless for a plain merge; left for a decision. | `llmscan run watermark.scheme_attack model=M kind=merge amount=0.3 other=O out=X`, then read `X/llmscan-patch.json` (from reading `schemes/attacks.py:79`; the inverse was not built) |
| R14 | low | `watermark.forensics.permute_units` (an embed fixture, not a removal) records `identifier` in the recipe, and its permutation is `sha256("units:identifier:prefix")`: the manifest names the mark and lets the holder undo it. `watermark.scheme_embed mode=train` records its training `seed` (it has no `seed` parameter, so the wrapper does not hide it); that does not invert anything without the unmarked source. | `grep customer-42 a_perm_units/llmscan-patch.json` |
| R15 | low | An explicit `seed=` submitted through `llmscan jobs` is stored in that job's `config.json` (`~/.llmscan/jobs/ID/`) on the caller's machine, as every parameter is (observed). It is not in the export. A drawn seed is stored nowhere, so `jobs resume` of such a run starts again with a new draw. | `llmscan watermark blind_stat_sanitize --model M --out X --seed 5 --detach`, then read the job's `config.json`; resume of a drawn-seed run was not run |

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

- GPU or MPS; models above 2.2 GB; a real multi-shard download (the sharded test model was re-split
  locally); MoE or encoder architectures.
- Operations that take a GGUF were tried on GGUF for 66 of 115; the rest take no checkpoint, need a
  model directory by design, or were not tried.
- Cancellation and resume of runtime operations (`lab.*`, `eval.*`, `steer.*`, `merge.sweep`);
  kill -9 during the final publish step, power loss, and disk-full behaviour (a full disk during
  the TinyLlama run gave a clear refusal from the free-space check, nothing else was tried).
- `watermark.scheme_bench` beyond its embed step (the marked copy it keeps has no undo data).
- R10 inversion was demonstrated for the permutation only, on two fixture families; noise
  subtraction and the other four randomised operations were fixed by the same mechanism without
  building their inverses.
- Concurrent writers to the same `out`, and the other-user threat model of `llmscan.atomic`.
- The web app and server front end, beyond the fact that it serialises with `allow_nan=False`.
- Whether detector thresholds and p-values are calibrated as `docs/research/` claims; only the
  cases in R2-R4 were measured.
- Statistical correctness of merges, pruning and quantisation beyond "runs, changes the expected
  tensors, leaves a valid checkpoint"; evaluation scores were not compared with published numbers.
- `ResourceWarning: subprocess ... is still running` appears in the test suite; not investigated.
