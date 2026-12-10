"""Blind single-checkpoint watermark research, structural/functional approach (Team D2).

Everything here is experimental. See docs/research/40-42 for hypotheses, results and limits.

  gauge      scale-gauge balance of gated MLPs (weights only, numpy)
  inert      unreachable embedding rows (weights + tokenizer.json, numpy)
  canonical  function-preserving rewrite to a canonical point of the symmetry orbit (numpy)
  attractor  random-prompt probe for over-generalizing trigger fingerprints (needs the runtime extra)
  devfix     development fixtures with owner-side verifiers (not an evaluation set)
  experiments/  research scripts behind docs/research/41, kept as run
"""
