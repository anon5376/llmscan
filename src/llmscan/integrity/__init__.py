"""Model integrity and forensic analysis.

`compare.*` operations wrap the base-vs-suspect engine; `integrity.*` operations inspect one
checkpoint without a reference. Every result is evidence with a confidence estimate and the benign
explanations left open, never a statement that a model is clean.
"""

from llmscan.integrity import compare  # noqa: F401  (registers compare.* operations)
from llmscan.integrity import ops  # noqa: F401,E402  (registers integrity.* operations)
