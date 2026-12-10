"""Interventions: ask the same question before and after a change, and test causal claims.

An intervention's effect on a prompt is a measured, causal fact about that prompt. Whether a set
of neurons or heads matters *more than any other set would* is a separate question; `lab.causal`
answers it by repeating the same intervention on random sets of the same size.

Peak memory: the loaded model plus one prompt's activations; `lab.compare_models` holds one model
at a time and keeps only last-token activations of the first while the second runs.
"""

from __future__ import annotations

import numpy as np

from llmscan import ops
from llmscan.lab import common as c
from llmscan.lab import vectors

PROMPTS = ops.Param("prompts", "json", "a prompt, a list of prompts (strings or {prompt, target, foil}), or a file",
                    required=True)
INTERVENTIONS = ops.Param(
    "interventions", "json",
    'list of interventions, e.g. [{"type":"neuron","layer":3,"neurons":[7],"mode":"zero"}]; types: neuron '
    "(zero|scale|set|add), head (zero|scale), steer (vector or vector_file, scale), ablate (vector or vector_file, "
    "layers), patch", required=True)
CONTROLS = ops.Param("controls", "int", "number of random control sets", default=20, minimum=0, maximum=10000)
SEED = ops.Param("seed", "int", "seed for the random controls", default=0, advanced=True)


def _run(m, item: dict, p: dict, specs: list[dict], **kw):
    try:
        return m.trace(item["prompt"], chat=p.get("chat", False), interventions=specs, **kw)
    except ValueError as e:
        raise c.fail(e) from None


def _answer(m, item: dict, p: dict, specs: list[dict]) -> str | None:
    if not p.get("max_new_tokens"):
        return None
    try:
        return m.generate(item["prompt"], max_new_tokens=p["max_new_tokens"], chat=p.get("chat", False), interventions=specs)
    except ValueError as e:
        raise c.fail(e) from None


def before_after(m, items: list[dict], p: dict, specs: list[dict], job: ops.Job, lo: float = 0.0, hi: float = 1.0) -> list[dict]:
    rows = []
    for i, item in enumerate(items):
        job.report(lo + (hi - lo) * i / len(items), "asking before and after")
        a = _run(m, item, p, [], neurons="all")
        b = _run(m, item, p, specs, neurons="all")
        rows.append({"prompt": item["prompt"], "before": c.side(m, a, _answer(m, item, p, []), item, p["top"]),
                     "after": c.side(m, b, _answer(m, item, p, specs), item, p["top"]),
                     "measurements": c.changes(m, a, b, p["top"])})
    return rows


def summary(rows: list[dict]) -> dict:
    out = {"prompts": len(rows),
           "answers_changed": sum(r["before"].get("answer") != r["after"].get("answer") for r in rows),
           "top_token_changed": sum(r["measurements"]["top_token_changed"] for r in rows),
           "mean_kl_next_token": c.rnd(np.mean([r["measurements"]["kl_next_token"] for r in rows]), 6)}
    for name in ("logit(target) - logit(foil)", "log p(target)"):
        pairs = [(r["before"][name], r["after"][name]) for r in rows if name in r["before"]]
        if pairs:
            out[f"mean {name}"] = {"before": c.rnd(np.mean([a for a, _ in pairs])), "after": c.rnd(np.mean([b for _, b in pairs]))}
    return out


@ops.operation(
    "lab.intervene",
    "Ask the same questions with and without a temporary intervention (neurons, heads, steering, ablation) and "
    "compare the answers and the internal measurements side by side. No weights are changed.",
    [c.MODEL, PROMPTS, INTERVENTIONS, c.CHAT, c.TOKENS, c.TARGET, c.FOIL, c.TOP, *c.RUN],
    requires=c.REQUIRES,
)
def intervene(job: ops.Job, p: dict) -> dict:
    m = c.get_model(p)
    specs = vectors.resolve(p["interventions"])
    items = c.with_targets(c.prompt_list(p["prompts"]), p)
    rows = before_after(m, items, p, specs, job)
    return {"model": str(m.path), "interventions": p["interventions"], "results": rows, "summary": summary(rows),
            "notes": ["before/after differences are the measured effect of this intervention on these prompts. "
                      "They do not show the intervened units are special: compare with lab.causal controls.",
                      "Per-layer arrays: row 0 is the embedding output, row l + 1 the output of block l."]}


@ops.operation(
    "lab.compare_models",
    "Ask the same questions to an original and a modified model and compare the answers and the internal "
    "activations side by side.",
    [c.MODEL, ops.Param("other", "path", "the modified model directory", required=True), PROMPTS, c.CHAT, c.TOKENS,
     c.TARGET, c.FOIL, c.TOP, *c.RUN],
    requires=c.REQUIRES,
)
def compare_models(job: ops.Job, p: dict) -> dict:
    items = c.with_targets(c.prompt_list(p["prompts"]), p)
    sides = []
    for s, key in enumerate(("model", "other")):
        m = c.get_model(p, key=key)
        rows = []
        for i, item in enumerate(items):
            job.report((s + i / len(items)) / 2, f"asking {key}")
            t = _run(m, item, p, [], neurons="all")
            t.resid, t.neurons = t.resid[:, -1:], {l: v[-1:] for l, v in t.neurons.items()}
            rows.append((t, c.side(m, t, _answer(m, item, p, []), item, p["top"])))
        sides.append((m, rows))
    (ma, a), (mb, b) = sides
    rows = [{"prompt": item["prompt"], "before": sa, "after": sb,
             "measurements": c.changes(mb, ta, tb, p["top"]) if ta.logits.shape == tb.logits.shape else
             {"note": "the models have different vocabularies; distributions are not compared"}}
            for item, (ta, sa), (tb, sb) in zip(items, a, b)]
    return {"model": str(ma.path), "other": str(mb.path), "results": rows,
            "summary": summary(rows) if all("kl_next_token" in r["measurements"] for r in rows) else {"prompts": len(rows)},
            "notes": ["before is `model`, after is `other`. Activations are compared at the last prompt token; "
                      "row 0 is the embedding output, row l + 1 the output of block l.",
                      "A neuron index means the same thing in both models only if one was derived from the other "
                      "without permuting or retraining its MLPs."]}


# -- causal tests ---------------------------------------------------------------------------------

def _units(value, name: str, n_layers: int, width: int) -> list[tuple[int, int]]:
    ok = isinstance(value, list) and value and all(
        isinstance(u, list) and len(u) == 2 and all(isinstance(i, int) and not isinstance(i, bool) for i in u)
        and 0 <= u[0] < n_layers and 0 <= u[1] < width for u in value)
    if not ok:
        raise ops.OperationError(f"{name}: expected a non-empty list of [layer, index] pairs within the model")
    return sorted({(u[0], u[1]) for u in value})


def causal_test(m, items: list[dict], units: list[tuple[int, int]], kind: str, p: dict, job: ops.Job,
                lo: float = 0.0, hi: float = 1.0) -> dict:
    """Ablate `units` and the same number of random units per layer; report the effect of each.

    kind is "neuron" (mean- or zero-ablation) or "head" (zero-ablation). The measurement per prompt
    is the change in the tracked scalar when every prompt has a target, otherwise KL(before || after)
    of the next-token distribution.
    """
    a = m.arch
    rng = np.random.default_rng(p["seed"])
    layers = sorted({l for l, _ in units})
    width = a.d_mlp if kind == "neuron" else a.n_heads
    by_layer = {l: [i for ll, i in units if ll == l] for l in layers}
    for l, idx in by_layer.items():
        if p["controls"] and len(idx) * 2 > width:
            raise ops.OperationError(f"layer {l}: {len(idx)} of {width} {kind}s selected leaves too few for random controls")
    use_target = all(i.get("target") for i in items)
    mode = p.get("ablation", "mean") if kind == "neuron" else "zero"

    base, sums, sq, count = [], {l: 0.0 for l in layers}, {l: 0.0 for l in layers}, 0
    for i, item in enumerate(items):
        job.report(lo + (hi - lo) * 0.1 * i / len(items), "baseline")
        t = _run(m, item, p, [], resid=False, neurons=layers if kind == "neuron" else None)
        base.append(t.logits)
        count += len(t.ids)
        for l in layers if kind == "neuron" else ():
            sums[l] = sums[l] + t.neurons[l].astype(np.float64).sum(0)
            sq[l] = sq[l] + (t.neurons[l].astype(np.float64) ** 2).sum(0)
    mean = {l: sums[l] / count for l in layers} if kind == "neuron" else {}
    rms = {l: np.sqrt(sq[l] / count) for l in layers} if kind == "neuron" else {}

    def specs(sel: dict[int, list[int]]) -> list[dict]:
        if kind == "head":
            return [{"type": "head", "layer": l, "heads": idx, "mode": "zero"} for l, idx in sel.items()]
        if mode == "zero":
            return [{"type": "neuron", "layer": l, "neurons": idx, "mode": "zero"} for l, idx in sel.items()]
        return [{"type": "neuron", "layer": l, "neurons": idx, "mode": "set", "value": mean[l][idx].tolist()}
                for l, idx in sel.items()]

    def effect(sel: dict[int, list[int]]) -> list[float]:
        out = []
        for item, b in zip(items, base):
            logits = _run(m, item, p, specs(sel), resid=False).logits
            out.append(c.behaviour(m, item, logits) - c.behaviour(m, item, b) if use_target else c.kl(b, logits))
        return out

    def control() -> dict[int, list[int]]:
        sel = {}
        for l, idx in by_layer.items():
            free = np.setdiff1d(np.arange(width), idx)
            if kind == "neuron" and p.get("control", "random") == "matched":
                order = free[np.argsort(rms[l][free])]  # free neurons sorted by activation size
                taken, picks = set(), []
                for n in idx:
                    near = np.searchsorted(rms[l][order], rms[l][n])
                    window = [int(x) for x in order[max(0, near - 25):near + 25] if int(x) not in taken]
                    pick = int(rng.choice(window)) if window else int(rng.choice([int(x) for x in free if int(x) not in taken]))
                    taken.add(pick)
                    picks.append(pick)
                sel[l] = sorted(picks)
            else:
                sel[l] = sorted(rng.choice(free, len(idx), replace=False).tolist())
        return sel

    selected = effect(by_layer)
    ctrl = []
    for r in range(p["controls"]):
        job.report(lo + (hi - lo) * (0.1 + 0.9 * r / p["controls"]), "random controls")
        ctrl.append(float(np.mean(effect(control()))))
    eff = float(np.mean(selected))
    out = {"units": kind + "s", "count": len(units), "ablation": mode, "prompts": len(items),
           "measurement": ("change in " + c.behaviour_name(items[0])) if use_target else "KL(before || after) of the next token, nats",
           "effect": c.rnd(eff), "effect_per_prompt": c.rnd(selected)}
    if ctrl:
        sd = float(np.std(ctrl, ddof=1)) if len(ctrl) > 1 else 0.0
        pval = (1 + sum(abs(x) >= abs(eff) for x in ctrl)) / (len(ctrl) + 1)
        out["control"] = {"kind": ("activation-matched " if kind == "neuron" and p.get("control") == "matched" else "")
                          + f"random {kind}s, same count per layer", "sets": len(ctrl), "mean": c.rnd(np.mean(ctrl)),
                          "sd": c.rnd(sd), "effects": c.rnd(ctrl)}
        out["z_vs_control"] = c.rnd((eff - np.mean(ctrl)) / sd) if sd > 0 else None
        out["p_empirical"] = c.rnd(pval)
        out["finding"] = (
            f"Ablating these {len(units)} {kind}s changed the measurement by {eff:.4g}; random sets changed it by "
            f"{np.mean(ctrl):.4g} on average (sd {sd:.3g}). "
            + (f"The selected set's effect is at least as large as all but {round(pval * (len(ctrl) + 1)) - 1} of "
               f"{len(ctrl)} random sets (empirical p = {pval:.3g}): a causal effect on these prompts beyond what "
               "ablating arbitrary units does." if pval <= 0.05 else
               f"That is not distinguishable from random sets (empirical p = {pval:.3g}): no evidence these units "
               "matter more than arbitrary ones for this measurement."))
    else:
        out["finding"] = "No controls were run, so this effect cannot be compared with ablating arbitrary units."
    return out


CAUSAL_NOTES = [
    "The effect is causal for these prompts and this ablation only. It shows the units are necessary for the "
    "measured quantity here, not what they represent, and not that they are sufficient.",
    "Mean-ablation replaces a neuron's activation by its mean over these prompts' tokens; zero-ablation can push "
    "the model off-distribution and overstate effects. p_empirical cannot go below 1 / (controls + 1).",
]
ABLATION = ops.Param("ablation", "choice", "replace a neuron's activation by its mean over the prompts, or by zero",
                     default="mean", choices=("mean", "zero"), advanced=True)
CONTROL = ops.Param("control", "choice", "random control neurons from the whole layer, or matched to the selected "
                    "neurons' activation size", default="random", choices=("random", "matched"), advanced=True)


@ops.operation(
    "lab.causal",
    "Measure the causal effect of a set of neurons or attention heads: ablate them, ablate random sets of the same "
    "size, and report the effect size against that baseline.",
    [c.MODEL, PROMPTS, ops.Param("neurons", "json", "list of [layer, neuron] pairs"),
     ops.Param("heads", "json", "list of [layer, head] pairs (instead of neurons)"),
     c.TARGET, c.FOIL, CONTROLS, ABLATION, CONTROL, SEED, c.CHAT, *c.RUN],
    requires=c.REQUIRES, experimental=True,
)
def causal(job: ops.Job, p: dict) -> dict:
    if (p["neurons"] is None) == (p["heads"] is None):
        raise ops.OperationError("give either neurons or heads")
    m = c.get_model(p)
    kind = "neuron" if p["neurons"] is not None else "head"
    units = _units(p[kind + "s"], kind + "s", m.arch.n_layers, m.arch.d_mlp if kind == "neuron" else m.arch.n_heads)
    items = c.with_targets(c.prompt_list(p["prompts"]), p)
    return {"model": str(m.path), **causal_test(m, items, units, kind, p, job), "notes": CAUSAL_NOTES}


@ops.operation(
    "lab.find_neurons",
    "Rank neurons by how differently they activate on two sets of prompts (a correlation), check the ranking on "
    "held-out prompts, and optionally test the top neurons causally against random neurons.",
    [c.MODEL, ops.Param("positive", "json", "prompts showing the behaviour (list or file)", required=True),
     ops.Param("negative", "json", "prompts without it (list or file)", required=True),
     ops.Param("top", "int", "how many neurons to select", default=20, minimum=1, maximum=10000),
     ops.Param("layers", "json", "restrict the search to these layers (list of integers)"),
     ops.Param("position", "choice", "which token represents a prompt", default="last", choices=("last", "mean")),
     ops.Param("validate", "bool", "ablate the selected neurons on held-out prompts and compare with random neurons",
               default=True),
     c.TARGET, c.FOIL, CONTROLS, ABLATION, CONTROL, SEED, c.CHAT, *c.RUN],
    requires=c.REQUIRES, experimental=True,
)
def find_neurons(job: ops.Job, p: dict) -> dict:
    m = c.get_model(p)
    a = m.arch
    layers = p["layers"]
    if layers is None:
        layers = list(range(a.n_layers))
    elif not isinstance(layers, list) or not layers or any(not isinstance(l, int) or not 0 <= l < a.n_layers for l in layers):
        raise ops.OperationError(f"layers: expected a list of integers in 0..{a.n_layers - 1}")
    layers = sorted(set(layers))
    pos, neg = (c.with_targets(c.prompt_list(p[k], k, 2), p) for k in ("positive", "negative"))
    total = len(pos) + len(neg)

    def collect(items, start):
        rows = []
        for i, item in enumerate(items):
            job.report(0.5 * (start + i) / total, "recording activations")
            t = _run(m, item, p, [], resid=False, neurons=layers)
            rows.append(np.stack([t.neurons[l][-1] if p["position"] == "last" else t.neurons[l].mean(0) for l in layers]))
        return np.stack(rows).astype(np.float64)  # [prompts, layers, d_mlp]

    xp, xn = collect(pos, 0), collect(neg, len(pos))
    held_out = len(pos) >= 4 and len(neg) >= 4
    dp, vp = (xp[0::2], xp[1::2]) if held_out else (xp, xp)
    dn, vn = (xn[0::2], xn[1::2]) if held_out else (xn, xn)

    def cohen(u, v):
        pooled = np.sqrt(((len(u) - 1) * u.var(0, ddof=1) + (len(v) - 1) * v.var(0, ddof=1)) / max(len(u) + len(v) - 2, 1))
        return (u.mean(0) - v.mean(0)) / np.maximum(pooled, 1e-9)

    d = cohen(dp, dn)  # [layers, d_mlp]
    order = np.argsort(-np.abs(d), axis=None)[:p["top"]]
    dv, av = (cohen(vp, vn), c.auroc(vp, vn)) if held_out else (None, None)
    rows, units = [], []
    for f in order:
        li, n = np.unravel_index(f, d.shape)
        units.append((layers[li], int(n)))
        row = {"layer": layers[li], "neuron": int(n), "effect_size_d": c.rnd(d[li, n], 3),
               "mean_positive": c.rnd(dp[:, li, n].mean()), "mean_negative": c.rnd(dn[:, li, n].mean())}
        if held_out:
            row |= {"held_out_d": c.rnd(dv[li, n], 3), "held_out_auroc": c.rnd(av[li, n], 3)}
        rows.append(row)
    out = {"model": str(m.path), "position": p["position"], "layers_searched": layers,
           "neurons_searched": len(layers) * a.d_mlp,
           "prompts": {"positive": len(pos), "negative": len(neg),
                       "split": "selected on even-numbered prompts, checked on odd-numbered prompts" if held_out
                       else "too few prompts to hold any out: the statistics are in-sample and optimistic"},
           "neurons": rows,
           "correlation": {"kind": "correlation", "statistic": "Cohen's d of the activation, positive vs negative prompts",
                           "note": c.CORRELATION + f" With {len(layers) * a.d_mlp} neurons searched, large in-sample "
                           "effect sizes appear by chance; trust the held-out columns."}}
    if held_out:
        same = [np.sign(r["held_out_d"]) == np.sign(r["effect_size_d"]) for r in rows]
        out["correlation"]["held_out_sign_agreement"] = c.rnd(float(np.mean(same)), 3)
    if p["validate"]:
        tests = {}
        for i, (name, items) in enumerate((("positive", pos[1::2] if held_out else pos), ("negative", neg[1::2] if held_out else neg))):
            tests[name] = causal_test(m, items, units, "neuron", p, job, 0.5 + 0.25 * i, 0.75 + 0.25 * i)
        out["causal"] = {"kind": "intervention", **tests, "notes": CAUSAL_NOTES + [
            "positive and negative are the held-out prompts of each set. A set tied to the behaviour should have a "
            "larger effect than random neurons on positive prompts; a similar effect on negative prompts means the "
            "neurons matter generally, not specifically for the behaviour."]}
    return out


@ops.operation(
    "lab.patch",
    "Activation patching: copy one activation at a time from a clean prompt's run into a corrupted prompt's run, "
    "and measure how much of the clean answer each layer and token restores.",
    [c.MODEL, ops.Param("clean", "str", "prompt that gives the answer", required=True),
     ops.Param("corrupt", "str", "the same prompt with the key part changed (same number of tokens)", required=True),
     ops.Param("target", "str", "the clean answer (default: the clean run's top token)"),
     ops.Param("foil", "str", "the corrupted answer (default: the corrupted run's top token)"),
     ops.Param("site", "choice", "what to patch: the residual stream, or one layer's attention or MLP output",
               default="resid", choices=("resid", "attn", "mlp")), c.CHAT, *c.RUN],
    requires=c.REQUIRES, experimental=True,
)
def patch(job: ops.Job, p: dict) -> dict:
    m = c.get_model(p)
    a = m.arch
    clean_item, corrupt_item = {"prompt": p["clean"]}, {"prompt": p["corrupt"]}
    store: dict[int, np.ndarray] = {}
    if p["site"] == "resid":
        tc = _run(m, clean_item, p, [])
        store = {l: tc.resid[l + 1] for l in range(a.n_layers)}
    else:
        names = a.attn_out if p["site"] == "attn" else a.mlp_out
        grab = {n: (lambda mod, args, out, l=l: store.__setitem__(l, out[0].detach().float().cpu().numpy()))
                for l, n in enumerate(names)}
        with m.hooks(grab):
            tc = _run(m, clean_item, p, [], resid=False)
    tx = _run(m, corrupt_item, p, [], resid=False)
    if len(tc.ids) != len(tx.ids):
        raise ops.OperationError(f"clean has {len(tc.ids)} tokens and corrupt has {len(tx.ids)}; they must match "
                                 "so activations can be copied position by position")
    try:
        t = m.first_token(p["target"]) if p["target"] else int(tc.logits.argmax())
        f = m.first_token(p["foil"]) if p["foil"] else int(tx.logits.argmax())
    except ValueError as e:
        raise c.fail(e) from None
    if t == f:
        raise ops.OperationError("target and foil are the same token; the two prompts must lead to different answers")
    diff = lambda logits: float(logits[t] - logits[f])
    clean, corrupt = diff(tc.logits), diff(tx.logits)
    if abs(clean - corrupt) < 1e-6:
        raise ops.OperationError("the clean and corrupted runs do not differ on target vs foil")
    grid = np.zeros((a.n_layers, len(tc.ids)))
    for l in range(a.n_layers):
        for pos in range(len(tc.ids)):
            job.report((l * len(tc.ids) + pos) / grid.size, "patching")
            spec = {"type": "patch", "layer": l, "position": pos, "site": p["site"], "values": store[l][pos].tolist()}
            grid[l, pos] = (diff(_run(m, corrupt_item, p, [spec], resid=False).logits) - corrupt) / (clean - corrupt)
    best = np.unravel_index(np.argmax(grid), grid.shape)
    return {"model": str(m.path), "site": p["site"], "clean_tokens": tc.tokens, "corrupt_tokens": tx.tokens,
            "target": m.tokenizer.decode([t]), "foil": m.tokenizer.decode([f]),
            "logit_diff": {"clean": c.rnd(clean), "corrupt": c.rnd(corrupt)},
            "restored": c.rnd(grid, 4),  # [layers][tokens]
            "largest": {"layer": int(best[0]), "position": int(best[1]), "token": tc.tokens[best[1]], "restored": c.rnd(grid[best], 4)},
            "notes": ["restored[l][t] is (patched - corrupt) / (clean - corrupt) of logit(target) - logit(foil): "
                      "0 means the patch did nothing, 1 means it fully restored the clean answer. Values outside "
                      "0..1 are possible.",
                      "Each cell is an intervention on this one prompt pair. It shows that the patched activation "
                      "carries enough information to move the answer here, not how the model computes it in general."]}
