"""Module-name suffixes shared by the torch runtime and the numpy weight editors. No torch here."""

ATTN_OUT = ("self_attn.o_proj", "attn.c_proj", "attention.dense", "self_attn.out_proj")
MLP_OUT = ("mlp.down_proj", "mlp.c_proj", "mlp.dense_4h_to_h", "mlp.fc2")
FINAL_NORM = ("norm", "ln_f", "final_layer_norm")
