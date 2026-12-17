"""Owner-side check: undo a residual rotation given the pre-rotation checkpoint (TinyLlama-style names).

Usage: python -m llmscan.watermark.blind_removal.owner_procrustes <original> <rotated>
Not a blind method: it needs the weights the blind operator does not have. Holds two
embedding matrices and one d*d rotation in float64."""
import sys

import numpy as np

from llmscan.checkpoint import open_checkpoint


def main():
    a, b = (open_checkpoint(p) for p in sys.argv[1:3])
    E, E2 = a.to_float32("model.embed_tokens.weight").astype(np.float64), b.to_float32("model.embed_tokens.weight").astype(np.float64)
    u, _, vt = np.linalg.svd(E.T @ E2)
    Q = u @ vt                                   # argmin ||E Q - E2||_F over orthogonal Q
    for name, gain in (("model.layers.5.mlp.up_proj.weight", "model.layers.5.post_attention_layernorm.weight"),
                       ("model.layers.20.self_attn.q_proj.weight", "model.layers.20.input_layernorm.weight")):
        W, W2 = a.to_float32(name).astype(np.float64), b.to_float32(name).astype(np.float64)
        g = a.to_float32(gain).astype(np.float64)
        rec = (W2 @ Q.T) / g
        print(name, "rel err before", np.linalg.norm(W2 - W) / np.linalg.norm(W), "after owner Procrustes", np.linalg.norm(rec - W) / np.linalg.norm(W),
              "sign agreement before", (np.sign(W2) == np.sign(W)).mean(), "after", (np.sign(rec) == np.sign(W)).mean())


if __name__ == "__main__":
    main()
