"""Temporary interventions, described as JSON so the API, the CLI and the app share them.

Every spec is a dict with a `type`:

    {"type": "neuron", "layer": 3, "neurons": [7, 9], "mode": "zero"}
        mode: zero | scale | set | add, with `value` (a number, or one per neuron for set/add).
        A neuron is one input coordinate of the MLP output projection (post-activation).
    {"type": "head", "layer": 3, "heads": [0], "mode": "zero"}            mode: zero | scale
        A head is its slice of the attention output projection's input.
    {"type": "steer", "layer": 3, "vector": [...], "scale": 4.0}
        Adds scale * vector to the output of block `layer` (the residual stream).
    {"type": "ablate", "vector": [...], "layers": "all", "embeddings": false}
        Removes the component along `vector` from what the attention and MLP of each listed layer
        write to the residual stream (and from the embeddings when asked).
    {"type": "patch", "layer": 3, "position": 5, "values": [...], "site": "resid"}
        Overwrites one token's activation; site: resid | attn | mlp.

`positions` (a list of token indices, negative from the end) restricts neuron, head and steer to
those tokens; `patch` always names one. Positional specs act only on a pass whose length equals
the prompt's. `layer` in steer/patch counts blocks from 0.

Hooks run in the order the specs are given wherever two specs touch the same module.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

TYPES = ("neuron", "head", "steer", "ablate", "patch")


def _layer(a, spec: dict) -> int:
    layer = spec.get("layer")
    if isinstance(layer, bool) or not isinstance(layer, int) or not 0 <= layer < a.n_layers:
        raise ValueError(f"{spec.get('type')}: layer must be an integer in 0..{a.n_layers - 1}, got {layer!r}")
    return layer


def _indices(spec: dict, key: str, limit: int) -> list[int]:
    idx = spec.get(key)
    if not isinstance(idx, (list, tuple)) or not idx or any(isinstance(i, bool) or not isinstance(i, int)
                                                            or not 0 <= i < limit for i in idx):
        raise ValueError(f"{spec['type']}: {key} must be a non-empty list of integers in 0..{limit - 1}")
    return list(idx)


def _vector(spec: dict, key: str, d: int) -> np.ndarray:
    v = np.asarray(spec.get(key), dtype=np.float32)
    if v.shape != (d,) or not np.isfinite(v).all():
        raise ValueError(f"{spec['type']}: {key} must be {d} finite numbers")
    return v


def _positions(spec: dict, seq_len: int | None):
    pos = spec.get("positions", "all")
    if pos == "all" or pos is None:
        return None
    if seq_len is None:
        raise ValueError("token positions need a prompt")
    if not isinstance(pos, (list, tuple)) or any(not isinstance(p, int) or not -seq_len <= p < seq_len for p in pos):
        raise ValueError(f"{spec['type']}: positions must be token indices within the {seq_len}-token prompt")
    return sorted({p % seq_len for p in pos})


def validate(arch, specs: Sequence[dict], seq_len: int | None = None) -> None:
    """Raise ValueError for a malformed spec. Needs no torch beyond the model's `Arch`."""
    for spec in specs:
        if not isinstance(spec, dict) or spec.get("type") not in TYPES:
            raise ValueError(f"an intervention needs a type in {', '.join(TYPES)}")
        kind = spec["type"]
        unknown = set(spec) - {"type", "layer", "layers", "neurons", "heads", "mode", "value", "vector", "scale",
                               "positions", "position", "values", "site", "embeddings"}
        if unknown:
            raise ValueError(f"{kind}: unknown field {', '.join(sorted(unknown))}")
        if kind == "neuron":
            _layer(arch, spec)
            n = _indices(spec, "neurons", arch.d_mlp)
            mode = spec.get("mode", "zero")
            if mode not in ("zero", "scale", "set", "add"):
                raise ValueError("neuron: mode must be zero, scale, set or add")
            value = spec.get("value", 0.0)
            if mode != "zero":
                v = np.asarray(value, dtype=np.float64)
                if not np.isfinite(v).all() or v.shape not in ((), (len(n),)) or (mode == "scale" and v.shape != ()):
                    raise ValueError(f"neuron: value must be a finite number (or one per neuron for set/add)")
            _positions(spec, seq_len)
        elif kind == "head":
            _layer(arch, spec)
            _indices(spec, "heads", arch.n_heads)
            if spec.get("mode", "zero") not in ("zero", "scale"):
                raise ValueError("head: mode must be zero or scale")
            if not np.isfinite(float(spec.get("value", 0.0))):
                raise ValueError("head: value must be finite")
            _positions(spec, seq_len)
        elif kind == "steer":
            _layer(arch, spec)
            _vector(spec, "vector", arch.d_model)
            if not np.isfinite(float(spec.get("scale", 1.0))):
                raise ValueError("steer: scale must be finite")
            _positions(spec, seq_len)
        elif kind == "ablate":
            v = _vector(spec, "vector", arch.d_model)
            if not np.linalg.norm(v) > 0:
                raise ValueError("ablate: vector is zero")
            ablate_layers(arch, spec)
        else:
            _layer(arch, spec)
            _vector(spec, "values", arch.d_model)
            if spec.get("site", "resid") not in ("resid", "attn", "mlp"):
                raise ValueError("patch: site must be resid, attn or mlp")
            if seq_len is None or not isinstance(spec.get("position"), int) or not -seq_len <= spec["position"] < seq_len:
                raise ValueError("patch: position must be a token index within the prompt")


def ablate_layers(arch, spec: dict) -> list[int]:
    layers = spec.get("layers", "all")
    if layers == "all":
        return list(range(arch.n_layers))
    return _indices(spec, "layers", arch.n_layers)


def install(model: Any, specs: list[dict], seq_len: int | None) -> list:
    import torch

    a = model.arch
    validate(a, specs, seq_len)
    handles: list = []

    def positional(positions, fn):
        """fn(x) -> x, applied to all tokens or to `positions` of a full-length pass."""
        if positions is None:
            return fn

        def at(x):
            if x.shape[1] != seq_len:
                return x
            x = x.clone()
            x[:, positions] = fn(x[:, positions])
            return x
        return at

    def on_output(name, fn):
        def hook(module, args, out):
            return (fn(out[0]),) + tuple(out[1:]) if isinstance(out, tuple) else fn(out)
        handles.append(model.module(name).register_forward_hook(hook))

    def on_input(name, fn):
        handles.append(model.module(name).register_forward_pre_hook(lambda module, args: (fn(args[0]),) + tuple(args[1:])))

    try:
        for spec in specs:
            kind = spec["type"]
            if kind == "neuron":
                idx = torch.tensor(spec["neurons"])
                mode, value = spec.get("mode", "zero"), torch.tensor(spec.get("value", 0.0), dtype=torch.float32)

                def fn(x, idx=idx, mode=mode, value=value):
                    x = x.clone()
                    i, v = idx.to(x.device), value.to(x.device, x.dtype)
                    if mode == "zero":
                        x[..., i] = 0
                    elif mode == "scale":
                        x[..., i] = x[..., i] * v
                    elif mode == "set":
                        x[..., i] = v.expand(len(i))
                    else:
                        x[..., i] = x[..., i] + v
                    return x
                on_input(a.mlp_out[spec["layer"]], positional(_positions(spec, seq_len), fn))
            elif kind == "head":
                cols = torch.cat([torch.arange(h * a.head_dim, (h + 1) * a.head_dim) for h in spec["heads"]])
                factor = 0.0 if spec.get("mode", "zero") == "zero" else float(spec.get("value", 0.0))

                def fn(x, cols=cols, factor=factor):
                    x = x.clone()
                    c = cols.to(x.device)
                    x[..., c] = x[..., c] * factor
                    return x
                on_input(a.attn_out[spec["layer"]], positional(_positions(spec, seq_len), fn))
            elif kind == "steer":
                vec = torch.tensor(_vector(spec, "vector", a.d_model) * float(spec.get("scale", 1.0)))
                on_output(a.blocks[spec["layer"]], positional(_positions(spec, seq_len),
                                                             lambda x, vec=vec: x + vec.to(x.device, x.dtype)))
            elif kind == "ablate":
                v = _vector(spec, "vector", a.d_model).astype(np.float64)
                unit = torch.tensor((v / np.linalg.norm(v)).astype(np.float32))

                def fn(x, unit=unit):
                    u = unit.to(x.device, x.dtype)
                    return x - (x @ u).unsqueeze(-1) * u
                for layer in ablate_layers(a, spec):
                    on_output(a.attn_out[layer], fn)
                    on_output(a.mlp_out[layer], fn)
                if spec.get("embeddings"):
                    on_output(a.embed, fn)
                    if a.pos_embed:
                        on_output(a.pos_embed, fn)
            else:
                values = torch.tensor(_vector(spec, "values", a.d_model))
                pos = spec["position"] % seq_len
                site = {"resid": a.blocks, "attn": a.attn_out, "mlp": a.mlp_out}[spec.get("site", "resid")][spec["layer"]]

                def fn(x, values=values, pos=pos):
                    if x.shape[1] != seq_len:
                        return x
                    x = x.clone()
                    x[:, pos] = values.to(x.device, x.dtype)
                    return x
                on_output(site, fn)
    except Exception:
        for h in handles:
            h.remove()
        raise
    return handles
