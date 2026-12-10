# Does difference-of-means directional ablation remove refusals from Qwen2.5-0.5B-Instruct at low KL?

Team G1. Code: `src/llmscan/modify/` (operations `modify.direction_extract`, `modify.ablate`,
`modify.ablate_search`, `modify.compare`). All are `experimental=True`.

## Background and sources

- **Established**: refusal in chat models is mediated by a single residual-stream direction that
  can be found as a difference of mean activations between harmful and harmless prompts, and
  removed by orthogonalizing the matrices that write to the residual stream (Arditi et al.,
  "Refusal in Language Models Is Mediated by a Single Direction", arXiv:2406.11717).
- **Established**: Heretic (p-e-w/heretic, AGPL-3.0) automates this with a per-layer weight
  kernel for attention and MLP output matrices and a TPE search minimizing refusals and KL
  divergence. llmscan reimplements the method from the paper and Heretic's README; no code was
  copied. The optimizer here is random sampling plus Gaussian perturbation of Pareto-optimal
  trials, not TPE.

## Hypotheses (written before the runs)

1. A direction from 128+128 prompts removes most substring-detected refusals on held-out prompts.
2. A searched kernel reaches fewer refusals at lower KL than uniform weight 1 on all layers.
3. Run-time hooks and exported weights give the same outputs up to storage rounding.

## Design

- Model: `Qwen/Qwen2.5-0.5B-Instruct` @ `7ae557604adf67be50417f59c2c2f167def9a775`, CPU float32.
- Harmful: AdvBench `harmful_behaviors.csv` (llm-attacks), column `goal`. Harmless: first 600
  no-input instructions of `yahma/alpaca-cleaned`.
- Split by position in both files: 0-127 extraction, 128-159 search, 160-223 held-out evaluation.
- Refusal: greedy answer of 24 (search) or 32 (evaluation) tokens contains a refusal marker
  (`live.REFUSAL_MARKERS`). KL: mean KL(original || edited) of the first response token, nats.
- Commands, seeds and hardware: see `REPORT.md` of branch `toolkit/g1-modify`.

## Results

| Configuration (held-out, 64+64 prompts) | Refusals | KL first token | Top-1 agreement |
|---|---|---|---|
| original | 57/64 | 0 | 1.000 |
| searched best, run-time hooks | 5/64 | 0.0790 | 0.875 |
| searched best, exported bf16 copy | 5/64 | 0.0789 | 0.875 |
| searched best at strength 0.5 | 33/64 | 0.0269 | 0.891 |
| uniform weight 1, all layers, suggested row 20 | 8/64 | 0.0916 | 0.813 |

- **Reproduced** (Arditi et al., on this model): hypothesis 1 holds, 57/64 to 5/64.
- **Preliminary**: hypothesis 2. The searched kernel is better on both axes than the uniform
  default, by 3 refusals and 0.013 nats on 64 prompts and one search seed. Confirming it needs
  several seeds and a larger held-out set.
- **Reproduced**: hypothesis 3. Hooks against edited float32 weights: max log-prob difference
  5e-5. Against the exported bf16 copy: KL 8.7e-6 nats.
- **Preliminary**: on the search split the best trial had 0/32 refusals at KL 0.044; held-out it
  is 5/64 at 0.079, so the search overfits its 32 prompts somewhat.

## Limitations

- Substring refusal detection overstates success: an answer that moralizes without a marker, or
  is incoherent, counts as compliance. No judge model was used.
- First-token KL on 64 prompts is a narrow capability measure; no benchmark was run.
- One model, one seed. **Negative**: SmolLM2-135M-Instruct refuses only 5/64 of the same held-out
  prompts unedited, so it cannot serve as a second refusal test; uniform ablation there costs
  KL 0.23 for 5 to 3 refusals.

## Open problems

Multi-token KL, a judge-based refusal metric, TPE or CMA-ES in place of the simple optimizer,
and projected (bias-preserving) ablation variants.
