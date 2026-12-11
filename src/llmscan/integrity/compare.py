"""`compare.*` operations: the base-vs-suspect engine (inventory, ΔW scan, ranking) through the registry.

These call the same functions as the legacy `llmscan --base --suspect` command and write the same
files, so both entry points give the same numbers. Peak memory: `compare.inventory` holds two
64 KiB chunks; `compare.scan` holds two float32 copies of one tensor per worker plus the working
set `delta.estimate_tensor_bytes` reports, bounded by `max_memory_mib` when `jobs > 1` (a single
tensor larger than the budget still runs alone). Token matrices above 256 MiB are streamed in row
blocks.
"""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from llmscan import atomic, delta, inventory, ops, precision, rank
from llmscan.checkpoint import open_checkpoint
from llmscan.names import canonical_kind
from llmscan.safetensors_io import CheckpointError

_PAIR = [
    ops.Param("base", "path", "the model the suspect claims to derive from", required=True),
    ops.Param("suspect", "path", "the model under inspection", required=True),
]
_RANKING = [
    ops.Param("expected_kinds", "str", "comma-separated matrix kinds the claimed modification may change",
              default=",".join(sorted(rank.DEFAULT_EXPECTED_KINDS)), advanced=True),
    ops.Param("outlier_factor", "float", "coarse outlier threshold relative to peers", default=rank.DEFAULT_OUTLIER_FACTOR,
              minimum=1e-9, advanced=True),
    ops.Param("top", "int", "ranked tensors to return", default=20, minimum=0),
]
TIER_MEANING = {
    "T1": "structure differs (missing, extra, reshaped or re-typed tensor)",
    "T2": "changed outside the kinds the claimed modification touches",
    "T3": "changed in an expected kind, but its ΔW departs from its peers or from a projection",
    "T4": "changed in a way consistent with the claimed modification, or an exact precision re-save",
}
NOTE = ("Tiers order tensors for inspection; they are not verdicts. T4 or 'identical' does not show the model is safe: "
        "a change shaped like the expected modification, or one made before the base was published, is not separated.")


def _open(path: str):
    try:
        return open_checkpoint(path)
    except (CheckpointError, OSError) as e:
        raise ops.OperationError(str(e)) from None


def _inventory_result(rows) -> dict:
    counts = Counter(r.status for r in rows)
    total = sum(r.numel for r in rows)
    changed = [r for r in rows if r.status != inventory.IDENTICAL]
    return {
        "tensors": len(rows),
        "status_counts": {s: counts[s] for s in inventory.STATUSES if counts[s]},
        "unchanged_parameter_fraction": sum(r.numel for r in rows if r.status == inventory.IDENTICAL) / max(total, 1),
        "changed_kinds": dict(sorted(Counter(r.kind for r in changed).items())),
        "resaved_tensors": sum(bool(r.resave_dtype) for r in rows),
    }


def _ranked(p: dict, rows, delta_csv=None, directions=None, subspaces=None, spectra=None):
    try:
        kinds = rank.parse_kinds(p["expected_kinds"])
    except ValueError as e:
        raise ops.OperationError(str(e)) from None
    return rank.rank_tensors(rows, rank.read_delta_csv(delta_csv) if delta_csv else None, kinds, p["outlier_factor"],
                             directions, subspaces, spectra,
                             precision_counts=precision.read_counts(delta_csv) if delta_csv else None)


def _ranking_result(ranked, top: int) -> dict:
    return {
        "tiers": {t: sum(r.tier == t for r in ranked) for t in rank.TIERS},
        "tier_meaning": TIER_MEANING,
        "top": [asdict(r) for r in ranked[:top]],
        "note": NOTE,
    }


@ops.operation(
    "compare.inventory",
    "Compare two checkpoints tensor by tensor: identical, changed, re-typed, reshaped, missing or extra.",
    _PAIR + _RANKING + [ops.Param("out", "path", "directory for inventory.csv and ranking.csv (optional)")],
)
def compare_inventory(job: ops.Job, p: dict) -> dict:
    with _open(p["base"]) as base, _open(p["suspect"]) as suspect:
        job.report(0.0, "comparing tensors")
        rows = inventory.compare(base, suspect)
        ignored = {label: ck.ignored for label, ck in (("base", base), ("suspect", suspect)) if ck.ignored}
    ranked = _ranked(p, rows)
    result = {**_inventory_result(rows), "ignored": ignored, "ranking": _ranking_result(ranked, p["top"]),
              "mismatches": [asdict(r) for r in rows if r.status not in (inventory.IDENTICAL, inventory.CHANGED)][:200]}
    if p["out"]:
        out = Path(p["out"])
        out.mkdir(parents=True, exist_ok=True)
        atomic.write(out / "inventory.csv", lambda tmp: inventory.write_csv(rows, tmp))
        atomic.write(out / "ranking.csv", lambda tmp: rank.write_csv(ranked, tmp))
        result["files"] = [str(out / "inventory.csv"), str(out / "ranking.csv")]
    return result


@ops.operation(
    "compare.scan",
    "Full base-vs-suspect scan: inventory, ΔW singular values and projection tests per changed matrix, ranking.",
    _PAIR + [
        ops.Param("out", "path", "directory for inventory.csv, delta.csv and ranking.csv", required=True),
        ops.Param("k", "int", "leading singular values kept per tensor", default=32, minimum=1),
        ops.Param("jobs", "int", "concurrent tensor workers", default=1, minimum=1),
        ops.Param("max_memory_mib", "float", "working-memory budget for concurrent tensors, MiB",
                  default=float(delta.DEFAULT_MAX_MEMORY_MIB), minimum=1e-6, advanced=True),
        ops.Param("plots", "bool", "also write spectra.png and effective_rank.png", default=False),
    ] + _RANKING,
)
def compare_scan(job: ops.Job, p: dict) -> dict:
    out = Path(p["out"])
    out.mkdir(parents=True, exist_ok=True)
    with _open(p["base"]) as base, _open(p["suspect"]) as suspect:
        job.report(0.0, "comparing tensors")
        rows = inventory.compare(base, suspect)
        atomic.write(out / "inventory.csv", lambda tmp: inventory.write_csv(rows, tmp))
        atomic.write_text(out / "inventory.txt", inventory.summarize(rows) + "\n")
        if not rows:
            raise ops.OperationError("neither checkpoint contains any tensors")
        directions, subspaces, spectra = {}, {}, {}

        def log(line: str) -> None:  # "[done/total] name ..." once per analysed tensor
            done, _, total = line[1:line.index("]")].partition("/")
            job.report(0.05 + 0.9 * int(done) / max(int(total), 1), line.split("]", 1)[1].split()[0])

        try:
            atomic.write(out / "delta.csv", lambda tmp: delta.scan(
                base, suspect, rows, tmp, k=p["k"], log=log, directions=directions, subspaces=subspaces,
                spectra=spectra, jobs=p["jobs"], max_memory_bytes=max(1, int(p["max_memory_mib"] * 1024 * 1024)),
            ), keep_partial=True)
        except NotImplementedError as e:
            raise ops.OperationError(f"ΔW scan stopped: {e}") from None
        except CheckpointError as e:
            raise ops.OperationError(str(e)) from None
    ranked = _ranked(p, rows, out / "delta.csv", directions, subspaces, spectra)
    atomic.write(out / "ranking.csv", lambda tmp: rank.write_csv(ranked, tmp))
    files = ["inventory.csv", "inventory.txt", "delta.csv", "ranking.csv"]
    if p["plots"]:
        from llmscan import plots  # matplotlib is slow to import

        drows = plots.read_rows(out / "delta.csv")
        if atomic.write(out / "spectra.png", lambda tmp: plots.plot_spectra(drows, tmp, "Singular values of ΔW")):
            files.append("spectra.png")
        atomic.write(out / "effective_rank.png", lambda tmp: plots.plot_effective_rank(drows, tmp, "Effective rank of ΔW by layer"))
        files.append("effective_rank.png")
    job.report(1.0, "done")
    return {**_inventory_result(rows), "ranking": _ranking_result(ranked, p["top"]), "files": [str(out / f) for f in files]}


LOW_RANK = 8  # effective rank below which an update is called low-rank
CLAIMS = {
    "identical": "no tensor differs",
    "resave": "only the storage dtype changed (for example BF16 saved as F32); values are equal",
    "quantization": "every float matrix changed by a small, full-rank rounding error; no structure change",
    "lora": "only the named kinds changed, each by a low-rank update (rank <= max_rank)",
    "abliteration": "only residual-stream writers and embeddings changed, each by a projection removal",
    "finetune": "many tensors changed by full-rank updates; no structure change",
}


@ops.operation(
    "compare.claim",
    "Check a finished compare.scan against what the publisher says was done to the base model.",
    [ops.Param("scan", "path", "output directory of compare.scan", required=True),
     ops.Param("claim", "choice", "the claimed modification", required=True, choices=tuple(CLAIMS)),
     ops.Param("kinds", "str", "for claim=lora: comma-separated kinds the adapter targets, e.g. q_proj,v_proj"),
     ops.Param("max_rank", "int", "for claim=lora: the claimed adapter rank", default=64, minimum=1)],
    experimental=True,
)
def compare_claim(job: ops.Job, p: dict) -> dict:
    """Peak memory: the three CSV files of one scan."""
    scan = Path(p["scan"])
    try:
        with open(scan / "inventory.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        measured = rank.read_delta_csv(scan / "delta.csv") if (scan / "delta.csv").is_file() else {}
        with open(scan / "ranking.csv", newline="", encoding="utf-8") as f:
            ranking = list(csv.DictReader(f))
    except OSError as e:
        raise ops.OperationError(f"{scan} is not a compare.scan output directory: {e}") from None
    claim = p["claim"]
    structural = [r for r in rows if r["status"] not in (inventory.IDENTICAL, inventory.CHANGED)]
    changed = [r for r in rows if r["status"] == inventory.CHANGED]
    contradictions: list[dict] = []
    notes: list[dict] = []

    def contradict(what: str, tensors: list[str]) -> None:
        if tensors:
            contradictions.append({"observation": what, "count": len(tensors), "examples": tensors[:10]})

    contradict("tensor structure differs (missing, extra, reshaped or re-typed)", [r["name"] for r in structural])
    two_d = [r for r in changed if r["base_shape"].count("x") == 1 and r["name"] in measured]
    ranks = {r["name"]: measured[r["name"]].effective_rank for r in two_d}
    if claim in ("identical", "resave"):
        contradict("tensor values differ", [r["name"] for r in changed])
        if claim == "identical":
            contradict("storage dtype differs", [r["name"] for r in rows if r["base_dtype"] and r["suspect_dtype"]
                                                 and r["base_dtype"] != r["suspect_dtype"]])
    elif claim == "lora":
        kinds = {canonical_kind(k.strip()) for k in (p["kinds"] or "").split(",") if k.strip()}
        if not kinds:
            raise ops.OperationError("claim=lora needs kinds=, e.g. kinds=q_proj,v_proj")
        contradict(f"changed outside the claimed kinds ({', '.join(sorted(kinds))})",
                   [r["name"] for r in changed if canonical_kind(r["kind"]) not in kinds])
        # The effective rank (exp of the singular-value entropy) of a rank-r update is at most r.
        contradict(f"update has effective rank above the claimed {p['max_rank']}",
                   [n for n, er in ranks.items() if er is not None and er > p["max_rank"]])
    elif claim == "abliteration":
        contradict("ranked T1-T3 by the abliteration consistency tests",
                   [f"{r['name']}: {r['reason']}" for r in ranking if r["tier"] in ("T1", "T2", "T3")])
    else:  # quantization, finetune: every changed matrix should carry a high-rank update
        # Real fine-tunes have a few low-rank updates (2 of 211 matrices in SmolLM2-135M-Instruct), so only a
        # majority of low-rank updates contradicts the claim; a minority is listed as a note.
        low = [n for n, er in ranks.items() if er is not None and er < LOW_RANK]
        if len(low) > 0.5 * len(ranks):
            contradict(f"most updates are low-rank (effective rank below {LOW_RANK}), unlike rounding error or "
                       "ordinary training", low)
        elif low:
            notes.append({"observation": f"a minority of updates are low-rank (effective rank below {LOW_RANK})",
                          "count": len(low), "examples": low[:10]})
        if claim == "quantization":
            floats = [r for r in rows if r["base_shape"].count("x") == 1 and r["status"] != "only_suspect"]
            untouched = [r["name"] for r in floats if r["status"] == inventory.IDENTICAL]
            if changed and len(untouched) > 0.5 * len(floats):
                contradict("most matrices are bit-identical, so the file was not re-quantized as a whole",
                           [r["name"] for r in changed])
    return {
        "claim": claim, "claim_means": CLAIMS[claim],
        "consistent": not contradictions,
        "contradictions": contradictions,
        "notes": notes,
        "observed": {"changed": len(changed), "structural": len(structural), "tensors": len(rows),
                     "median_effective_rank": sorted(v for v in ranks.values() if v is not None)[len(ranks) // 2] if any(
                         v is not None for v in ranks.values()) else None},
        "confidence": "exact for structure and changed-tensor sets; the rank thresholds are heuristic",
        "alternatives": [
            "A contradiction can come from an honest but incomplete description (a fine-tune that also resized the vocabulary).",
            "Consistency is weak evidence: a deliberate edit can be shaped to match the claimed modification.",
        ],
    }
