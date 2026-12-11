"""Merging, restoration, pruning, compression and fine-tune difference analysis.

Operation groups `merge` and `compress`; every weight change goes through `llmscan.patch.apply_edit`.

    merge.linear / slerp / task_arithmetic / ties / dare / breadcrumbs    combine models
    merge.restore                         put chosen tensors back to a reference
    merge.diff                            size, rank and energy of a fine-tune's deltas
    merge.interaction / merge.order_test  how two modifications overlap and whether order matters
    merge.behavior / merge.sweep          perplexity, divergence and samples before and after
    compress.prune / prune_structured / calibrate
    compress.lowrank / extract_lora / apply_lora
    compress.quant_error / quantize
"""

from llmscan.merge import behavior, diff, lowrank, merging, prune, quant, restore  # noqa: F401  (register operations)
