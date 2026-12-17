"""Fine-tune difference analysis and interaction measurements between modifications.

`merge.diff` describes delta = model - base tensor by tensor: size, direction, how many entries
moved, and for matrices the singular value spectrum of the delta (stable rank, effective rank,
the rank holding 90% / 99% of the energy, energy captured at chosen ranks).

`merge.interaction` takes a base and two modified copies A and B, and optionally the models made
by applying both modifications in each order (AB = B applied after A, BA = A applied after B). It
reports how much the two deltas overlap and conflict, whether the order matters, and how far the
combined change is from the sum of the separate ones.

Peak memory: `merge.diff` holds one delta as float32 plus a min(m, n)^2 float64 Gram matrix;
`merge.interaction` streams 8 MiB blocks and holds no tensor.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from llmscan import atomic, names, ops
from llmscan.merge import _common as c


def delta_f32(model, base, name: str, info) -> np.ndarray:
    """model - base as a float32 array in the stored shape, computed in float64 blocks."""
    d = np.empty(info.numel, np.float32)
    pos = 0
    for a, b in c.chunks([model, base], name):
        with np.errstate(invalid="ignore"):
            d[pos:pos + a.size] = np.where(a == b, 0.0, a - b)  # equal infinities differ by nothing, not by NaN
        pos += a.size
    return d.reshape(info.shape)


@ops.operation("merge.diff", "Describe how a fine-tune differs from its base: size, rank and energy of each tensor's delta", (
    ops.Param("model", "path", "the fine-tuned or modified model", required=True),
    ops.Param("base", "path", "the model it came from", required=True),
    ops.Param("ranks", "json", "ranks at which to report the captured energy", default=[1, 8, 32, 128]),
    ops.Param("csv", "path", "also write the per-tensor table to this CSV file"),
    ops.Param("spectrum", "bool", "compute singular value statistics (slower)", default=True, advanced=True),
    *c.SELECT_PARAMS))
def diff(job, p):
    """Peak memory: one delta as float32 plus min(m, n)^2 doubles."""
    select = c.Selector(p)
    ranks = c.as_list(p["ranks"], "ranks", int)
    rows: list[dict] = []
    skipped: dict[str, str] = {}
    with ExitStack() as stack:
        model, base = c.open_models(stack, [p["model"], p["base"]])
        todo = [n for n, t in model.tensors.items() if select(n, t)]
        only_model = sorted(set(model.tensors) - set(base.tensors))
        only_base = sorted(set(base.tensors) - set(model.tensors))
        total = sum(model.tensors[n].numel for n in todo) or 1
        done = 0
        for name in todo:
            info = model.tensors[name]
            job.report(done / total, name)
            done += info.numel
            why = c.comparable(name, info, [base])
            if why:
                skipped[name] = why
                continue
            d = delta_f32(model, base, name, info)
            flat = d.reshape(-1)
            bn = mn = dot = dn = 0.0
            non_finite = int(flat.size - np.count_nonzero(np.isfinite(flat)))
            if non_finite:  # a non-finite value on one side only: counted, and left out of the norms
                flat[~np.isfinite(flat)] = 0.0
            for x, y in c.chunks([model, base], name):
                ok = np.isfinite(x) & np.isfinite(y)
                if not ok.all():  # constants such as masked_bias = -inf carry no norm
                    x, y = np.where(ok, x, 0.0), np.where(ok, y, 0.0)
                bn += float(y @ y)
                mn += float(x @ x)
                dot += float(x @ y)
                dn += float((x - y) @ (x - y))
            dn = dn ** 0.5
            row = {
                "name": name, "layer": names.layer_of(name), "kind": names.canonical_kind(names.kind_of(name)),
                "shape": list(info.shape), "delta_norm": dn, "base_norm": bn ** 0.5,
                "rel_norm": c.rel(dn, bn ** 0.5), "cosine": dot / (bn * mn) ** 0.5 if bn > 0 and mn > 0 else None,
                "max_abs": float(np.max(np.abs(flat))), "changed_fraction": float(np.count_nonzero(flat)) / flat.size,
            }
            if non_finite:
                row["non_finite_differences"] = non_finite
            if p["spectrum"] and d.ndim == 2 and dn > 0:
                s, _, _ = c.gram_spectrum(d)
                e = np.cumsum(s ** 2) / float((s ** 2).sum())
                row.update(c.spectrum_stats(s))
                row["full_rank"] = int(min(d.shape))
                row["top_singular"] = float(s[0])
                row["energy_at_rank"] = {str(r): float(e[min(r, len(e)) - 1]) for r in ranks if r >= 1}
            rows.append(row)
            del d, flat
    changed = [r for r in rows if r["delta_norm"] > 0]
    by_kind = defaultdict(list)
    for r in changed:
        by_kind[r["kind"]].append(r)
    summary = {
        k: {"tensors": len(v), "median_rel_norm": float(np.median([r["rel_norm"] for r in v])),
            **({"median_stable_rank": float(np.median([r["stable_rank"] for r in v if "stable_rank" in r])),
                "median_rank_90": float(np.median([r["rank_90"] for r in v if "rank_90" in r])),
                "median_rank_90_fraction": float(np.median([r["rank_90"] / r["full_rank"] for r in v if "rank_90" in r]))}
               if any("stable_rank" in r for r in v) else {})}
        for k, v in sorted(by_kind.items())
    }
    total_d = float(np.sqrt(sum(r["delta_norm"] ** 2 for r in rows)))
    total_b = float(np.sqrt(sum(r["base_norm"] ** 2 for r in rows)))
    out = {
        "model": str(p["model"]), "base": str(p["base"]), "tensors_compared": len(rows), "tensors_changed": len(changed),
        "tensors_identical": len(rows) - len(changed), "only_in_model": only_model, "only_in_base": only_base,
        "skipped": skipped, "total_rel_norm": c.rel(total_d, total_b), "by_kind": summary, "tensors": rows,
    }
    if p.get("csv"):
        path = Path(p["csv"])
        cols = ["name", "layer", "kind", "shape", "delta_norm", "base_norm", "rel_norm", "cosine", "max_abs",
                "changed_fraction", "full_rank", "stable_rank", "effective_rank", "entropy_rank", "rank_90", "rank_99",
                "top_singular"] + [f"energy_at_{r}" for r in ranks]

        def emit(tmp):
            with tmp.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(cols)
                for r in rows:
                    flat_row = {**r, **{f"energy_at_{k}": v for k, v in r.get("energy_at_rank", {}).items()},
                                "shape": "x".join(map(str, r["shape"]))}
                    w.writerow([flat_row.get(k, "") for k in cols])

        path.parent.mkdir(parents=True, exist_ok=True)
        atomic.write(path, emit)
        out["csv"] = str(path)
    return out


@ops.operation("merge.interaction", "Measure how two modifications of one base overlap, conflict and depend on order", (
    ops.Param("base", "path", "the unmodified model", required=True),
    ops.Param("a", "path", "base with modification A", required=True),
    ops.Param("b", "path", "base with modification B", required=True),
    ops.Param("ab", "path", "base with A applied, then B"),
    ops.Param("ba", "path", "base with B applied, then A"),
    ops.Param("per_tensor", "bool", "include the per-tensor table", default=False, advanced=True),
    *c.SELECT_PARAMS), experimental=True)
def interaction(job, p):
    """Weight-space interaction of two modifications. Streams 8 MiB blocks; holds no tensor.

    For deltas dA = A - base and dB = B - base:
      overlap           tensors both changed, and the fraction of entries both changed
      cosine            <dA, dB> / (|dA| |dB|): 0 means the edits are orthogonal
      sign_conflict     of the entries both changed, the fraction where the signs disagree
      order_dependence  |AB - BA| / (0.5 (|AB - base| + |BA - base|)); 0 means the edits commute
      non_additivity    |(AB - base) - dA - dB| / (|dA| + |dB|); 0 means the effects simply add
    """
    select = c.Selector(p)
    rows = []
    skipped: dict[str, str] = {}
    with ExitStack() as stack:
        base, a, b = c.open_models(stack, [p["base"], p["a"], p["b"]])
        ab = stack.enter_context(c.open_model(p["ab"])) if p.get("ab") else None
        ba = stack.enter_context(c.open_model(p["ba"])) if p.get("ba") else None
        cks = [base, a, b] + [k for k in (ab, ba) if k is not None]
        todo = [n for n, t in base.tensors.items() if select(n, t)]
        total = sum(base.tensors[n].numel for n in todo) or 1
        done = 0
        for name in todo:
            info = base.tensors[name]
            job.report(done / total, name)
            done += info.numel
            why = c.comparable(name, info, cks[1:])
            if why:
                skipped[name] = why
                continue
            acc = defaultdict(float)
            for blocks in c.chunks(cks, name):
                w0, wa, wb = blocks[:3]
                da, db = wa - w0, wb - w0
                acc["aa"] += float(da @ da)
                acc["bb"] += float(db @ db)
                acc["ab"] += float(da @ db)
                both = (da != 0) & (db != 0)
                acc["both"] += int(both.sum())
                acc["conflict"] += int((both & (np.sign(da) != np.sign(db))).sum())
                acc["a_nz"] += int(np.count_nonzero(da))
                acc["b_nz"] += int(np.count_nonzero(db))
                rest = list(blocks[3:])
                wab = rest.pop(0) if ab is not None else None
                wba = rest.pop(0) if ba is not None else None
                for key, w in (("AB", wab), ("BA", wba)):
                    if w is not None:
                        d = w - w0
                        acc[key] += float(d @ d)
                        r = d - da - db
                        acc[key + "_nonadd"] += float(r @ r)
                if wab is not None and wba is not None:
                    d = wab - wba
                    acc["order"] += float(d @ d)
            if not (acc["aa"] or acc["bb"] or acc["AB"] or acc["BA"]):
                continue
            na, nb = acc["aa"] ** 0.5, acc["bb"] ** 0.5
            row = {
                "name": name, "delta_a": na, "delta_b": nb, "numel": info.numel,
                "cosine": acc["ab"] / (na * nb) if na > 0 and nb > 0 else None,
                "both_changed_fraction": acc["both"] / info.numel,
                "sign_conflict": acc["conflict"] / acc["both"] if acc["both"] else None,
                "_sq": dict(acc),
            }
            for key in ("AB", "BA"):
                if (ab if key == "AB" else ba) is not None:
                    row[f"non_additivity_{key.lower()}"] = c.rel(acc[key + "_nonadd"] ** 0.5, na + nb)
            if ab is not None and ba is not None:
                row["order_dependence"] = c.rel(acc["order"] ** 0.5, 0.5 * (acc["AB"] ** 0.5 + acc["BA"] ** 0.5))
            rows.append(row)
    tot = defaultdict(float)
    for r in rows:
        for k, v in r.pop("_sq").items():
            tot[k] += v
    na, nb = tot["aa"] ** 0.5, tot["bb"] ** 0.5
    touched_a = {r["name"] for r in rows if r["delta_a"] > 0}
    touched_b = {r["name"] for r in rows if r["delta_b"] > 0}
    out = {
        "tensors_changed_by_a": len(touched_a), "tensors_changed_by_b": len(touched_b),
        "tensors_changed_by_both": len(touched_a & touched_b),
        "delta_a_norm": na, "delta_b_norm": nb,
        "cosine": tot["ab"] / (na * nb) if na > 0 and nb > 0 else None,
        "entries_changed_by_both": int(tot["both"]),
        "sign_conflict": tot["conflict"] / tot["both"] if tot["both"] else None,
        "skipped": skipped,
    }
    for key, ck in (("AB", ab), ("BA", ba)):
        if ck is not None:
            out[f"non_additivity_{key.lower()}"] = c.rel(tot[key + "_nonadd"] ** 0.5, na + nb)
            out[f"delta_{key.lower()}_norm"] = tot[key] ** 0.5
    if ab is not None and ba is not None:
        out["order_dependence"] = c.rel(tot["order"] ** 0.5, 0.5 * (tot["AB"] ** 0.5 + tot["BA"] ** 0.5))
        out["tensors_order_dependent"] = sorted(r["name"] for r in rows if r.get("order_dependence", 0) > 0)[:200]
    if p["per_tensor"]:
        out["tensors"] = rows
    return out
