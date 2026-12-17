# Neuron Lab (`lab.*`, `steer.*`)

Look inside a model while it runs, change what happens, and measure what the change does.
Everything is an operation in `llmscan.ops`, so it is available as `ops.run(name, params)`,
`llmscan run name key=value ...`, and in the desktop app's operation list. Needs the runtime extra:
`pip install -e '.[runtime]'`.

All operations here except the plain views are `experimental=True`.

## Operations

| Operation | What it returns |
|---|---|
| `lab.devices`, `lab.model` | usable devices; layers, widths, heads and module names |
| `lab.trace` | per-layer, per-token residual norms; each layer's own next-token prediction (logit lens); most active neurons; head write norms |
| `lab.attention` | attention maps `[layer][head][query][key]`, entropy per head |
| `lab.neuron` | one neuron's activation token by token over prompts; tokens its output weights favour |
| `lab.compare_prompts` | two prompts: per-layer cosine, relative change, most-changed neurons |
| `lab.features` | PCA of one layer over a prompt set; coordinates; AUROC against labels |
| `lab.intervene` | same questions before / after temporary interventions: answers, next-token distributions, KL, residual change, changed neurons |
| `lab.compare_models` | the same, between an original and a modified model directory |
| `lab.find_neurons` | neurons ranked by Cohen's d between two prompt sets (a correlation), held-out check, then ablation against random neurons |
| `lab.causal` | effect of ablating given neurons or heads, against random sets of the same size per layer |
| `lab.patch` | activation patching, clean into corrupted, per layer and token |
| `lab.bake` | writes interventions into a copy of the weights when exact; optional verification against the hooks |
| `lab.experiment`, `lab.replay` | saves any read-only operation with parameters, environment, input fingerprints and result; reruns and compares |
| `steer.extract` | a steering vector per layer from two prompt sets: `mean_diff`, `pca`, `lda`, `probe` |
| `steer.compose`, `steer.interpolate` | weighted sum (optionally orthogonalised); lerp / slerp |
| `steer.apply` | steering at runtime over a sweep of strengths, against random directions of equal length |
| `steer.bake` | add (needs an MLP output bias) or ablate a vector permanently |

On the command line a `json` parameter is JSON, so a file name is quoted twice:
`prompts='"prompts.json"'`. A `str` parameter is taken literally: `target=' Paris'`.

## Interventions

A list of JSON objects, used by `lab.intervene`, `lab.bake` and the runtime (`Model.interventions`):

    {"type": "neuron", "layer": 3, "neurons": [7, 9], "mode": "zero" | "scale" | "set" | "add", "value": 2.0}
    {"type": "head",   "layer": 3, "heads": [0], "mode": "zero" | "scale", "value": 0.5}
    {"type": "steer",  "layer": 3, "vector": [...] or "vector_file": "v.npz", "scale": 4.0}
    {"type": "ablate", "vector": [...], "layers": "all" | [..], "embeddings": false}
    {"type": "patch",  "layer": 3, "position": 5, "values": [...], "site": "resid" | "attn" | "mlp"}

A neuron is one input of the MLP output projection (the activation after the non-linearity; for
gated MLPs the product of gate and value). A head is its slice of the attention output
projection's input. `positions` restricts neuron, head and steer to some tokens.

## What can be written into the weights

| Intervention | Weight edit | Exact when |
|---|---|---|
| neuron zero / scale | scale that column of the MLP output projection | always |
| neuron set / add | fold the constant into the projection's bias | the projection has a bias (GPT-2, GPT-NeoX) |
| head zero / scale | scale that head's columns of the attention output projection | always |
| ablate | `W <- (I - vv')W`, `b <- (I - vv')b` on every attention and MLP output projection | always; embeddings only when not tied |
| steer, all tokens | add `scale * v` to that layer's MLP output bias | the projection has a bias |
| anything positional, patch | refused | never |

Llama, Qwen, SmolLM, Mistral and Gemma have no bias on those projections, so permanent additive
steering is refused for them instead of approximated. Checkpoints stored in bf16 round the edited
weights; see the evidence below for the size of that.

## Steering vector methods

- `mean_diff`: difference of the class means (Turner et al. 2023, Rimsky et al. 2024). The default: no fitting choices, hard to overfit.
- `pca`: first principal component of paired differences, or of the pooled activations (Zou et al. 2023). Unpaired, it follows the loudest direction whether or not it relates to the classes; the tests show this failure.
- `lda`: difference of means corrected by a shrunk within-class covariance. Discounts directions that vary a lot inside both classes.
- `probe`: L2-regularised logistic regression. The direction that best *reads* the classes, which need not be the one that best *writes* the behaviour.

All are rescaled so that scale 1 moves an activation by one class separation along the direction.

## Vocabulary

Results say **correlation** for anything read from activations (effect sizes, AUROC, PCA, probes)
and **effect** only for an intervention, reported next to a control: random neurons or heads of the
same count per layer, or random directions of the same length. `p_empirical` is
`(1 + controls at least as large) / (controls + 1)`. No result says what a neuron means.

## Devices

`device=auto` picks CUDA, then Apple MPS, then CPU; `cuda`, `mps` and `cpu` force one.
AMD GPUs work through a ROCm build of PyTorch (`pip install torch --index-url
https://download.pytorch.org/whl/rocm6.2`, Linux), which exposes them as `cuda`; `lab.devices`
then reports `backend: rocm`. Only CPU has been run here.

## Memory

- Running operations hold the model once (float32 on CPU: 4 bytes per parameter) plus the captured
  arrays: `(layers + 1) x tokens x d_model` for residuals, `tokens x d_mlp` per captured layer,
  `layers x heads x tokens²` for attention. `lab.trace` on Qwen2.5-0.5B: 3.3 GB peak RSS.
- `lab.find_neurons` and `steer.extract` keep one vector per prompt and layer:
  `prompts x layers x d_mlp` (or `d_model`) float64.
- `lab.bake` / `steer.bake` do not load the model: one tensor at a time through `apply_edit`,
  about three float32 copies of the largest edited tensor. Qwen2.5-0.5B: 186 MB peak RSS.
  With `verify`, the original and the written model are loaded one after the other.
- `lab.compare_models` loads both models.

## Experiment files

`lab.experiment op=... params={...} out=file.json` writes
`{llmscan_experiment, created, note, op, params, environment, inputs, result_sha256, result}`.
`inputs` fingerprints every path parameter (file sizes and config hash; `hash_weights=true` hashes
weight files too). `lab.replay` reruns it and returns `reproduced`, the largest numeric difference,
which values differ, and whether inputs or the environment changed. Operations that write files
cannot be saved.

## Example prompt sets

`examples/french.json` and `english.json` are 32 matched sentence openings; `neutral.json` is 8
English openings for testing; `ioi.json` is 12 indirect-object prompts with target and foil.
