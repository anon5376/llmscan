"""Canonicalization preserves the function of randomly initialized models built by transformers.
Skipped without the runtime extra. Random models check the algebra (attention, RoPE, GQA, biases);
trained-model numbers are in docs/research/41-blind-func-results.md."""

import tempfile
import unittest
from pathlib import Path

from llmscan import ops

try:
    import torch
    import transformers
    transformers.utils.logging.disable_progress_bar()
    transformers.utils.logging.set_verbosity_error()
except ImportError:  # core install
    torch = None


def randomize(model):
    """Default init leaves norms at 1 and biases at 0, which would hide folding and bias errors."""
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 1:
                p.copy_(1.0 + 0.3 * torch.randn(p.shape, generator=g) if "norm" in name
                        else 0.1 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(0.15 * torch.randn(p.shape, generator=g))


@unittest.skipIf(torch is None, "needs torch and transformers")
class CanonicalFunction(unittest.TestCase):
    def check(self, config):
        torch.manual_seed(0)
        model = transformers.AutoModelForCausalLM.from_config(config).double().eval()
        randomize(model)
        ids = torch.randint(0, config.vocab_size, (2, 24), generator=torch.Generator().manual_seed(2))
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "src", Path(tmp) / "out"
            model.save_pretrained(src)
            r = ops.run("watermark.canonicalize", {"model": str(src), "out": str(out)})
            self.assertGreater(len(r["changed"]), 0)
            config.save_pretrained(out)
            other = transformers.AutoModelForCausalLM.from_pretrained(out, dtype=torch.float64).eval()
            with torch.no_grad():
                a, b = model(ids).logits, other(ids).logits
            self.assertGreater(float(a.abs().max()), 0.1)
            self.assertLess(float((a - b).abs().max()), 1e-8)
            moved = [n for n in r["changed"] if "q_proj" in n or "query_key_value" in n or "up_proj" in n or "h_to_4h" in n]
            self.assertTrue(moved)

    def test_llama_grouped_query_attention(self):
        self.check(transformers.LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                                            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64))

    def test_qwen2_with_attention_biases(self):
        self.check(transformers.Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                                            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64))

    def test_gpt_neox(self):
        self.check(transformers.GPTNeoXConfig(vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                                              num_attention_heads=4, max_position_embeddings=64))


if __name__ == "__main__":
    unittest.main()
