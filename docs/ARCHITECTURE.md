# Architecture

llmscan is one backend. The Python API, the CLI and the desktop app are three views of one
operation registry (`llmscan.ops`), so the same input gives the same result in all three.

## Rules every module follows

1. **Register, don't wire.** A capability reaches users by registering an operation
   (`@ops.operation("<group>.<verb>", ...)`) in its own module and adding that module to
   `ops.MODULES`. Front ends are never edited to add a capability.
2. **Core stays light.** `import llmscan` and every read-only weight operation need only numpy.
   Anything that runs a model (torch, transformers) is an optional extra, imported inside the
   module that needs it, and declared in `Operation.requires`.
3. **Never write to an input.** Operations with `writes=True` write new files through
   `llmscan.atomic`, refuse an output path that resolves to an input, and support `dry_run`.
4. **Bounded memory.** Process one tensor (or a bounded block of one) at a time through the
   memory-mapped readers. State the peak in the docstring. No full-model copies.
5. **Long work reports and stops.** Call `job.report(fraction, message)` between tensors; it
   raises `ops.Cancelled` when the caller cancels. Resumable work keeps its state in `job.workdir`.
6. **Results are JSON.** Return plain dicts/lists/numbers/strings. Large artifacts go to files and
   the result names them.
7. **Experimental until validated.** Research capabilities register with `experimental=True`
   until an independent evaluation recorded in `docs/research/` supports them.
8. **Evidence, not verdicts.** Integrity and watermark results give measurements, confidence and
   alternative explanations. Nothing reports a model as guaranteed clean.

## Modules and owners

Each directory has one owning team; only the owner edits it. Shared files (`ops/__init__.py`
beyond the `MODULES` line, `pyproject.toml`, `README.md`, `docs/ARCHITECTURE.md`, existing
modules at the top of `src/llmscan/`) change only through the coordinator.

| Path | Purpose | Operation groups |
|---|---|---|
| `src/llmscan/ops/` | registry contract (coordinator) | `inspect` |
| `src/llmscan/runtime/` | torch runtime: load, generate, logprobs, hooks, devices (owned by the lab team) | (library only) |
| `src/llmscan/*.py` (existing) | base-vs-suspect comparison engine; kept working | `compare` |
| `src/llmscan/io/` | readers and streaming writers: safetensors, shards, HF dirs, GGUF, quantized | `convert`, `export` |
| `src/llmscan/patch/` | `apply_edit`, hashing, reversible patches, recipes, history, rollback, export validation | `patch`, `history` |
| `src/llmscan/modify/` | tensor, neuron and head edits, directional ablation (Heretic-style) | `modify` |
| `src/llmscan/merge/` | merging, interpolation, selective restore, pruning, compression, fine-tune difference analysis | `merge`, `compress` |
| `src/llmscan/lab/` | Neuron Lab: activations, attention, interventions, steering vectors | `lab`, `steer` |
| `src/llmscan/eval/` | evaluation suites, comparisons, regression detection | `eval` |
| `src/llmscan/integrity/` | reference-based and reference-free forensic checks | `integrity` |
| `src/llmscan/watermark/` | `Evidence` contract (coordinator); subpackages per research team | `watermark` |
| `src/llmscan/app/` | local server over the registry, desktop window, packaging | (front end) |
| `web/` | the single static UI the app serves | (front end) |
| `docs/research/` | research journal, one file per question | |
| `tests/` | `test_<module>_*.py`, owned with the module | |

## Contracts between modules

- **Reading:** `llmscan.checkpoint.open_checkpoint(path)` returns a `Checkpoint` (`.tensors`,
  `.to_float32`, `.iter_bytes`, `.iter_values`, `.matrix_rows`).
- **Writing:** `llmscan.io.write_like(source, out, edit)` streams an edited copy of a safetensors
  checkpoint; `edit(name, info, source)` returns new values for a tensor or `None` to keep its
  bytes. Every module that changes weights supplies an `edit` and never opens files for writing
  itself. The io team extends the same call to GGUF and quantized formats.
- **Changing weights:** `llmscan.patch.apply_edit(source, out, edit, recipe, dry_run, job)` is the
  only way an operation produces modified weights: dry run, streamed copy, and a
  `llmscan-patch.json` manifest with recipe, changed tensors and SHA-256 of every file. The patch
  team extends it (reversible deltas, history, rollback, resume) without changing the signature.
- **Running a model:** only `llmscan.runtime` imports torch: `runtime.load(path) -> Model` with
  `generate`, `forward`, `logprobs`, `module(name)` and temporary `hooks({...})`. Lab and eval
  build on it and extend it through its owner.
- **Watermark results:** detectors return `llmscan.watermark.Evidence` (three-valued verdict,
  score, optional p-value and calibrated confidence, per-tensor localization, findings,
  alternatives, assumptions). Removal methods produce weights through `apply_edit`.
  Operations that remove or embed a watermark are wrapped in `patch.withholds_undo`: their exports
  carry no undo data, the manifest records `undo_withheld` with the source id, and `patch.rollback`
  refuses. Their `undo=PATH` parameter writes the undo data to a new path outside the export.
  Those that use randomness take `patch.SEED_PARAM`: with no `seed` one is drawn from `os.urandom`,
  and the seed, given or drawn, appears only as `"seed": "withheld"` in the manifest, recipe,
  history, journal and result. These exports are deliberately not reproducible from their recipe
  and are not resumable; only a caller who passes `seed=` and remembers it can repeat the run.
- **Front ends:** `ops.all_operations()`, `Operation.describe()`, `ops.run(name, params, job)`.

## Compatibility

`llmscan --base B --suspect S` and its output files are unchanged. New work is reached through
`llmscan <command>`.
