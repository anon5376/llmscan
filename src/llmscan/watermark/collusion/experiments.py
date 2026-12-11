"""Reproducible collusion experiments on a real model.

    python -m llmscan.watermark.collusion.experiments MODEL_DIR WORK_DIR [--design dense] [--delta 0.01]
        [--length 4096] [--users 1000] [--code tardos] [--colluders 2,4,8] [--strategies average,...]

For each colluder count it writes that many fingerprinted copies, runs `localize`, applies each
strategy, traces the result with the owner's reader and measures capability against the
original. Prints one JSON line per result and removes the copies it wrote. Peak memory: as
`watermark.collusion.attack` plus one loaded model.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from llmscan import ops
from llmscan.watermark.collusion import attacks


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("work")
    ap.add_argument("--design", default="dense")
    ap.add_argument("--delta", type=float, default=0.01)
    ap.add_argument("--density", type=float, default=0.01)
    ap.add_argument("--length", type=int, default=4096)
    ap.add_argument("--users", type=int, default=1000)
    ap.add_argument("--code", default="tardos")
    ap.add_argument("--colluders", default="2,4,8")
    ap.add_argument("--strategies", default=",".join(attacks.STRATEGIES))
    ap.add_argument("--noise", default="1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-capability", action="store_true")
    a = ap.parse_args(argv)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    common = {"key": f"exp-{a.seed}", "length": a.length, "users": a.users, "code": a.code, "design": a.design,
              "delta": a.delta, "density": a.density}
    rng = np.random.default_rng(a.seed)
    cs = [int(c) for c in a.colluders.split(",")]
    ids = [int(u) for u in rng.choice(a.users, max(cs), replace=False)]
    copies = []
    for u in ids:
        out = work / f"user{u}"
        if not out.exists():
            ops.run("watermark.collusion.embed", {"model": a.model, "out": str(out), "user": u, **common})
        copies.append(str(out))

    def emit(row):
        print(json.dumps({"design": a.design, "delta": a.delta, "code": a.code, "length": a.length, "users": a.users, **row}), flush=True)

    def judge(path, colluders):
        t = ops.run("watermark.collusion.trace", {"original": a.model, "suspect": path, **common})
        row = {"accused": t["accused"], "caught": sorted(set(t["accused"]) & set(colluders)),
               "innocent_accused": sorted(set(t["accused"]) - set(colluders)), "mark_strength": round(t["mark_strength"], 4),
               "top_score_over_threshold": round(t["top_scores"][0]["score"] / max(t["threshold"], 1e-9), 3)}
        if not a.no_capability:
            c = ops.run("watermark.collusion.capability", {"model": path, "reference": a.model})
            row.update(loss=round(c["model"]["loss"], 5), loss_change=round(c["loss_change"], 5),
                       kl=round(c["model"]["kl_from_reference"], 6), top1_agreement=round(c["model"]["top1_agreement"], 4))
        return row

    emit({"what": "single copy", "colluders": [ids[0]], **judge(copies[0], [ids[0]])})
    emit({"what": "unmarked original", "colluders": [], **judge(a.model, [])})
    for c in cs:
        group = copies[:c]
        if c >= 2:
            loc = ops.run("watermark.collusion.localize", {"models": group, "tensors": 0})
            st = loc["structure"]
            emit({"what": "localize", "c": c, "tensors_differing": loc["tensors_differing"],
                  "differing_fraction": round(st["differing_fraction"], 4), "expected_fair": round(st["expected_if_dense_fair_bits"], 4),
                  "expected_tardos": round(st["expected_if_dense_tardos"], 4), "carrier": st["carrier"],
                  "median_step_over_std": round(st["median_step_over_std"], 5), "code_guess": st["code_guess"], "split": st["split"]})
            for strat in a.strategies.split(","):
                for nz in ([float(x) for x in a.noise.split(",")] if strat == "noise" else [0.0]):
                    out = work / f"pirate-{c}-{strat}-{nz}"
                    ops.run("watermark.collusion.attack", {"models": group, "out": str(out), "strategy": strat, "noise": nz, "seed": a.seed})
                    emit({"what": "attack", "c": c, "strategy": strat, "noise": nz, "colluders": ids[:c], **judge(str(out), ids[:c])})
                    shutil.rmtree(out, ignore_errors=True)
                    Path(str(out) + ".llmscan-patch.json").unlink(missing_ok=True)
    for p in copies:
        shutil.rmtree(p, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
