"""Compare evaluation results of several models against a baseline and detect regressions.

For every metric that both results scored on the same items:

- the difference `candidate - baseline` with a paired bootstrap confidence interval,
- a two-sided paired permutation p-value (`stats.paired_test`),
- p-values adjusted over the whole family of tests, i.e. every primary metric of every candidate
  (Holm by default, which controls the family-wise error rate under any dependence;
  Benjamini-Hochberg is available). Secondary metrics form a second family and never decide a verdict.

A metric is a **regression** when its adjusted p-value is below `alpha`, the change is for the
worse, and the change is larger than the metric's tolerance (a consistent but negligible change,
such as the last digits of a perplexity after a dtype round trip, is reported as `negligible`).
An **improvement** is the mirror image.

System measurements (speed, memory, numerical stability) have a few repeats at most, so they
are not given p-values: they are flagged by stated rules (the best repeat of each side differs
by more than a relative tolerance, or "must be zero"), and the output says so.

Power: a tier with few items can only detect large damage. A test on k differing items cannot
reach a p-value below 2 / 2**k; such tests are reported as underpowered and, following Tarone
(1990), not counted in the family, which is valid because they can never be false positives.

Peak memory: the per-item arrays of two results (kilobytes to a few MiB).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from llmscan import ops
from llmscan.eval import stats

SCHEMA = "llmscan.eval.comparison/1"


def load_result(path: str | Path) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            result = json.load(f)
    except (OSError, ValueError) as e:
        raise ops.OperationError(f"cannot read result {path}: {e}") from None
    if not isinstance(result, dict) or not str(result.get("schema", "")).startswith("llmscan.eval.result/"):
        raise ops.OperationError(f"{path} is not an llmscan evaluation result")
    return result


def _tolerance(name: str, metric: dict, overrides: dict) -> dict:
    for key in (name, name.split(".")[0], "*"):
        if key in overrides:
            t = overrides[key]
            return t if isinstance(t, dict) else {"abs": float(t)}
    return metric.get("tolerance") or {"abs": 0.0}


def _exceeds(diff: float, base_stat: float, tol: dict) -> bool:
    if "rel" in tol:
        return abs(diff) > tol["rel"] * abs(base_stat)
    return abs(diff) > tol.get("abs", 0.0)


def _paired(name: str, mb: dict, mc: dict, ib: dict, ic: dict, resamples: int, seed: int) -> dict:
    index = {k: i for i, k in enumerate(ib["ids"])}
    pairs = [(index[k], j) for j, k in enumerate(ic["ids"]) if k in index]
    if not pairs:
        return {"status": "not comparable", "reason": "no shared items"}
    bi, ci = (np.asarray(x) for x in zip(*pairs))
    nb, db, nc, dc = (np.asarray(a, np.float64)[i] for a, i in ((ib["num"], bi), (ib["den"], bi), (ic["num"], ci), (ic["den"], ci)))
    if not all(np.isfinite(a).all() for a in (nb, db, nc, dc)) or db.sum() == 0 or dc.sum() == 0:
        return {"status": "not comparable", "reason": "non-finite or empty scores"}
    t = stats.paired_test(nb, db, nc, dc, resamples, seed)
    out = {"n": t["n"], "n_differing": t["n_differing"], "diff": t["diff"], "ci95": t["ci"], "p": t["p"], "test": t["method"],
           "baseline_stat": stats.ratio(nb, db)}
    if mb.get("kind") == "exp":  # the statistic is a log: report the ratio of the two values
        out.update(scale="log", ratio=math.exp(t["diff"]), ratio_ci95=[math.exp(x) for x in t["ci"]])
    if len(pairs) < len(ib["ids"]) or len(pairs) < len(ic["ids"]):
        out["note"] = f"paired on {len(pairs)} shared items"
    return out


def _scalar(mb: dict, mc: dict) -> dict:
    b, c, rule = mb.get("value"), mc.get("value"), mb.get("rule", "info")
    out: dict = {"rule": rule}
    if rule == "zero":
        if c is None or b is None:
            out["status"] = "not comparable"
        else:
            out["status"] = "regression" if c > 0 and c > b else "improvement" if b > 0 and c == 0 else "no change"
            out["diff"] = c - b
        return out
    if b is None or c is None:
        out["status"] = "regression" if (c is None and b is not None and rule != "info") else "not comparable"
        return out
    out["diff"] = c - b
    if b:
        out["relative"] = (c - b) / abs(b)
    higher = mb.get("higher_is_better")
    if rule == "info" or higher is None:
        out["status"] = "informational"
        return out
    tol = mb.get("tolerance", 0.0)
    sb, sc = mb.get("samples"), mc.get("samples")
    if rule == "relative" and sb and sc:
        # Timings on a shared machine are disturbed in one direction only, so compare the best
        # repeat of each side rather than the medians.
        best = max if higher else min
        b, c = best(sb), best(sc)
        out["best_of_repeats"] = {"baseline": b, "candidate": c}
    worse = (c < b) if higher else (c > b)
    if rule == "absolute":
        beyond = abs(c - b) > tol
    else:
        beyond = b != 0 and abs(c - b) / abs(b) > tol
    out["tolerance"] = tol
    out["status"] = ("regression" if worse else "improvement") if beyond else "within tolerance"
    return out


def compare(results: list[dict], labels: list[str] | None = None, baseline: int = 0, alpha: float = 0.05,
            correction: str = "holm", resamples: int = 10000, seed: int = 0, tolerance: dict | None = None) -> dict:
    """Compare every result with `results[baseline]`. See the module docstring for the rules."""
    if len(results) < 2:
        raise ops.OperationError("a comparison needs at least two results")
    if correction not in stats.ADJUST:
        raise ops.OperationError(f"correction must be one of {', '.join(stats.ADJUST)}")
    if not 0 <= baseline < len(results):
        raise ops.OperationError("baseline is not one of the results")
    labels = list(labels) if labels else [Path(r["model"]["path"]).name for r in results]
    if len(labels) != len(results):
        raise ops.OperationError("give one label per result")
    seen: dict = {}
    for i, label in enumerate(labels):  # labels must be distinct keys
        seen[label] = seen.get(label, 0) + 1
        if seen[label] > 1:
            labels[i] = f"{label}#{seen[label]}"
    tolerance = tolerance or {}
    base = results[baseline]
    notes: list[str] = []
    names = list(dict.fromkeys(n for r in results for n in r["metrics"]))
    table, tests = [], []  # tests: (row, label, comparison) for p-value adjustment
    for name in names:
        present = [r["metrics"].get(name) for r in results]
        first = next(m for m in present if m is not None)
        row = {"name": name, "capability": first.get("capability"), "kind": first.get("kind"), "unit": first.get("unit"),
               "higher_is_better": first.get("higher_is_better"), "primary": bool(first.get("primary")),
               "values": {l: (m or {}).get("value") for l, m in zip(labels, present)},
               "ci95": {l: (m or {}).get("ci95") for l, m in zip(labels, present) if m and m.get("ci95")},
               "comparisons": {}}
        mb = base["metrics"].get(name)
        for i, (label, r) in enumerate(zip(labels, results)):
            mc = r["metrics"].get(name)
            if i == baseline or mb is None or mc is None:
                continue
            if mb.get("kind") == "scalar":
                row["comparisons"][label] = _scalar(mb, mc)
                continue
            same_tokenizer = base["model"].get("tokenizer") == r["model"].get("tokenizer")
            if "same tokenizer" in (mb.get("unit") or "") and not same_tokenizer:
                row["comparisons"][label] = {"status": "not comparable", "reason": "different tokenizers; use bits_per_byte"}
                continue
            if mb.get("value") is None or mc.get("value") is None:
                status = "regression" if mc.get("value") is None and mb.get("value") is not None else "not comparable"
                row["comparisons"][label] = {"status": status, "reason": mc.get("note") or mb.get("note"), "hard": status == "regression"}
                continue
            ib, ic = base.get("items", {}).get(name), r.get("items", {}).get(name)
            if not ib or not ic:
                row["comparisons"][label] = {"status": "not comparable", "reason": "result has no per-item scores"}
                continue
            c = _paired(name, mb, mc, ib, ic, resamples, seed)
            row["comparisons"][label] = c
            if "p" in c:
                c["tolerance"] = _tolerance(name, mb, tolerance)
                tests.append((row, label, c))
        table.append(row)

    for row, label, c in tests:
        # A sign-flip test on k differing items cannot give a p-value below 2 / 2**k. Tests that can
        # never reach alpha are left out of the family (Tarone 1990): they cannot be false positives.
        c["min_attainable_p"] = min(1.0, 2.0 ** (1 - c["n_differing"])) if c["n_differing"] else 1.0
        if c["min_attainable_p"] > alpha:
            c["status"] = "no significant change"
            c["note"] = "too few differing items to reach alpha; not counted in the family"
    for primary in (True, False):
        family = [(row, label, c) for row, label, c in tests if row["primary"] == primary and c["min_attainable_p"] <= alpha]
        adjusted = stats.ADJUST[correction]([c["p"] for _, _, c in family])
        for (row, label, c), p_adj in zip(family, adjusted):
            c["p_adjusted"] = p_adj
            c["family_size"] = len(family)
            worse = (c["diff"] < 0) if row["higher_is_better"] else (c["diff"] > 0)
            if p_adj >= alpha:
                c["status"] = "no significant change"
            elif not _exceeds(c["diff"], c["baseline_stat"], c["tolerance"]):
                c["status"] = "negligible"
            else:
                c["status"] = "regression" if worse else "improvement"

    models = []
    for i, (label, r) in enumerate(zip(labels, results)):
        entry = {"label": label, "path": r["model"]["path"], "baseline": i == baseline,
                 "tier": r["config"]["tier"], "config_sha256": r["config_sha256"]}
        if i != baseline:
            found = {"regression": [], "improvement": []}
            secondary = {"regression": [], "improvement": []}
            system = {"regression": [], "improvement": []}
            for row in table:
                c = row["comparisons"].get(label)
                if not c or c.get("status") not in found:
                    continue
                bucket = system if row["kind"] == "scalar" else found if row["primary"] else secondary
                bucket[c["status"]].append(row["name"])
            hard = [n for n in system["regression"] if n.startswith("stability.")]
            quality_reg = found["regression"] + hard
            entry.update(
                verdict=("regression" if quality_reg and not found["improvement"] else
                         "mixed" if quality_reg else
                         "improvement" if found["improvement"] else "no significant change"),
                regressions=found["regression"], improvements=found["improvement"],
                secondary_regressions=secondary["regression"], secondary_improvements=secondary["improvement"],
                system_regressions=system["regression"], system_improvements=system["improvement"])
            if r["config_sha256"] != base["config_sha256"]:
                notes.append(f"{label}: evaluated with a different configuration than the baseline; only shared items are compared")
            if r["model"].get("tokenizer") != base["model"].get("tokenizer"):
                notes.append(f"{label}: tokenizer differs from the baseline; per-token perplexity is not compared")
            if r["model"].get("patch"):
                entry["patch"] = r["model"]["patch"]
        models.append(entry)
    return {
        "schema": SCHEMA, "baseline": labels[baseline], "alpha": alpha, "correction": correction,
        "resamples": resamples, "seed": seed,
        "method": "paired bootstrap interval and paired permutation p-value per metric; p-values adjusted over all "
                  "primary metrics of all candidates; system metrics by tolerance rules, not by a test",
        "models": models, "metrics": table, "notes": list(dict.fromkeys(notes)),
    }


def render(comparison: dict) -> str:
    """A plain-text table of a comparison."""
    labels = [m["label"] for m in comparison["models"]]
    lines = [f"baseline: {comparison['baseline']}   alpha={comparison['alpha']} ({comparison['correction']})", ""]
    fmt = lambda v: "-" if v is None else f"{v:.4g}"
    mark = {"regression": "REGRESSION", "improvement": "improved", "negligible": "~", "no significant change": "=",
            "within tolerance": "=", "no change": "=", "informational": "", "not comparable": "n/c"}
    width = max(len(r["name"]) for r in comparison["metrics"]) + 1
    lines.append("metric".ljust(width) + "".join(l[:24].rjust(26) for l in labels))
    for row in comparison["metrics"]:
        cells = []
        for label in labels:
            c = row["comparisons"].get(label)
            cell = fmt(row["values"].get(label))
            if c:
                cell += " " + mark.get(c.get("status"), "")
            cells.append(cell.rjust(26))
        lines.append(row["name"].ljust(width) + "".join(cells))
    lines.append("")
    for m in comparison["models"]:
        if not m["baseline"]:
            lines.append(f"{m['label']}: {m['verdict']}"
                         + (f"; regressions: {', '.join(m['regressions'] + m['system_regressions'])}" if m["regressions"] or m["system_regressions"] else "")
                         + (f"; improvements: {', '.join(m['improvements'])}" if m["improvements"] else ""))
    return "\n".join(lines) + "\n"
