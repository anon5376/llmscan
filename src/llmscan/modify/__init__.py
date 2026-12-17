"""Model modification: tensor, neuron, head and layer edits, and directional ablation.

Permanent changes are written to a new copy through `llmscan.patch.apply_edit`; run-time
previews and searches use temporary `llmscan.runtime` hooks and leave every file untouched.
Importing this package needs only numpy; operations that run a model import torch when called.
"""

from llmscan.modify import ablate, edits, live  # noqa: F401  (register operations)
