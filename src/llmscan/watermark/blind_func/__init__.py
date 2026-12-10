"""Blind single-checkpoint watermark research, structural/functional approach (Team D2).

Everything here is experimental. See docs/research/40-43 for hypotheses, results and limits.

  gauge      scale-gauge balance of gated MLPs (weights only, numpy)
  inert      unreachable embedding rows (weights + tokenizer.json, numpy)
  canonical  function-preserving rewrite to a canonical point of the symmetry orbit (numpy)
  fisher     functional sensitivity, Fisher-shaped perturbation (needs the runtime extra)
"""
