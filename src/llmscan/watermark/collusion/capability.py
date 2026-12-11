"""A small, fixed capability measurement: next-token loss on built-in English and code passages.

Used to say what a removal attack costs. It is a regression check against the original model,
not a benchmark: 12 passages, about 700 tokens. Needs the runtime extra. Peak memory: the loaded
model.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

PASSAGES = [
    "The water cycle describes how water moves between the oceans, the atmosphere and the land. Heat from the sun evaporates water from the surface of the sea. The vapour rises, cools and condenses into clouds, and eventually falls back to the ground as rain or snow.",
    "In 1492 Christopher Columbus sailed west from Spain across the Atlantic Ocean. He hoped to find a new route to Asia, but instead he reached islands in the Caribbean. His voyages opened the way for European exploration and colonisation of the Americas.",
    "def binary_search(items, target):\n    low, high = 0, len(items) - 1\n    while low <= high:\n        mid = (low + high) // 2\n        if items[mid] == target:\n            return mid\n        if items[mid] < target:\n            low = mid + 1\n        else:\n            high = mid - 1\n    return -1\n",
    "Photosynthesis is the process by which green plants use sunlight to make food. Chlorophyll in the leaves absorbs light energy, which is used to convert carbon dioxide and water into glucose and oxygen. The oxygen is released into the air through small pores.",
    "To make a simple tomato sauce, heat two tablespoons of olive oil in a pan and gently fry a chopped onion until it is soft. Add two cloves of garlic, then a tin of chopped tomatoes, a pinch of salt and a little sugar. Simmer for twenty minutes, stirring occasionally.",
    "The French Revolution began in 1789 and brought an end to the absolute monarchy in France. The storming of the Bastille on 14 July became a symbol of the uprising. Over the following years the country became a republic, and King Louis XVI was executed in 1793.",
    "A prime number is a whole number greater than one that has no divisors other than one and itself. The first few primes are 2, 3, 5, 7, 11 and 13. Every whole number greater than one can be written as a product of primes in exactly one way, apart from the order of the factors.",
    "SELECT customers.name, COUNT(orders.id) AS order_count\nFROM customers\nLEFT JOIN orders ON orders.customer_id = customers.id\nWHERE orders.created_at >= '2024-01-01'\nGROUP BY customers.name\nORDER BY order_count DESC\nLIMIT 10;",
    "The heart is a muscular organ that pumps blood around the body. It has four chambers: two atria and two ventricles. Blood low in oxygen enters the right side of the heart and is pumped to the lungs, where it picks up oxygen before returning to the left side.",
    "Dear Ms. Johnson, thank you for your letter of 3 March. I am pleased to confirm that your application has been successful, and we would like to invite you to an interview at our London office next Tuesday at ten o'clock. Please let me know if this time is convenient.",
    "Mount Everest is the highest mountain on Earth, rising 8,849 metres above sea level. It lies in the Himalayas on the border between Nepal and China. Edmund Hillary and Tenzing Norgay were the first climbers confirmed to have reached the summit, in May 1953.",
    "Supply and demand is a basic model in economics. When the price of a good rises, buyers usually want less of it and sellers are willing to produce more. The market reaches equilibrium at the price where the quantity demanded equals the quantity supplied.",
]


def measure(path: Path, reference_logits: list | None = None) -> dict:
    """Mean loss (nats per token) on the passages; with `reference_logits`, also the divergence from them."""
    from llmscan import runtime
    from llmscan import runtime as _runtime
    torch = _runtime._torch()

    m = runtime.load(path, device="cpu")
    nll = n = 0
    kl = 0.0
    top1 = 0
    logits_out = []
    for i, text in enumerate(PASSAGES):
        ids = m.encode(text)
        with torch.no_grad():
            lg = m.model(ids).logits[0].float()
        lp = torch.log_softmax(lg[:-1], -1)
        nll -= float(lp.gather(-1, ids[0, 1:, None]).sum())
        n += ids.shape[1] - 1
        logits_out.append(lg.cpu().numpy())
        if reference_logits is not None:
            ref = torch.log_softmax(torch.from_numpy(reference_logits[i])[:-1], -1)
            kl += float((ref.exp() * (ref - lp)).sum())
            top1 += int((ref.argmax(-1) == lp.argmax(-1)).sum())
    out = {"tokens": n, "loss": nll / n, "perplexity": float(np.exp(nll / n))}
    if reference_logits is not None:
        out["kl_from_reference"] = kl / n
        out["top1_agreement"] = top1 / n
    return out, logits_out
