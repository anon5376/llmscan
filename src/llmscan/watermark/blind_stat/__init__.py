"""Blind single-checkpoint watermark analysis by statistics of the stored numbers (experimental).

The checkpoint is treated as a cover signal: no reference weights, key or verifier are used.
`detect` combines bit-plane, float-grid, lag and cross-layer peer tests into one
`llmscan.watermark.Evidence`; `sanitize` applies blind removal attempts through
`llmscan.patch.apply_edit`; `fixtures` embeds and verifies controlled marks for evaluation.
What this can and cannot establish is in `docs/research/30-39`.
"""
