"""Development benchmark for the blind detector: make fixtures, score them, score clean models.

    python -m llmscan.watermark.blind_stat.bench fixtures MODEL_DIR OUT_DIR   # marked copies + secrets
    python -m llmscan.watermark.blind_stat.bench score PATH [PATH ...]        # one JSON line per checkpoint
    python -m llmscan.watermark.blind_stat.bench removal MODEL_DIR FIXTURE_DIR  # sanitizer vs owner verifier

The fixtures and their secrets are development data. Blind checkpoints are scored with `score`
(or the `watermark.blind_stat_detect` operation), which reads nothing but the checkpoint.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

from llmscan.watermark.blind_stat import fixtures, sanitize
from llmscan.watermark.blind_stat.detect import detect

# name: (family, strength, rate, count); count 0 marks every matrix of at least 100k values.
MATRIX = {
    "lsb_replace-all": ("lsb_replace", 0.0, 1.0, 0),
    "lsb_replace-half": ("lsb_replace", 0.0, 0.5, 0),
    "lsb_replace-tenth": ("lsb_replace", 0.0, 0.1, 0),
    "lsb_replace-4": ("lsb_replace", 0.0, 1.0, 4),
    "lsb_repeat-4": ("lsb_repeat", 0.0, 1.0, 4),
    "lsb_match-all": ("lsb_match", 0.0, 1.0, 0),
    "qim-12": ("qim", 0.05, 0.1, 12),
    "dqim-12": ("dqim", 0.05, 0.1, 12),
    "spread-12": ("spread", 0.02, 1.0, 12),
    "spread_gauss-12": ("spread_gauss", 0.02, 1.0, 12),
    "projection-12": ("projection", 1.0, 1.0, 12),
    "lowrank-12": ("lowrank", 0.05, 1.0, 12),
    "order": ("order", 0.0, 1.0, 0),
}
SANITIZERS = {
    "permute": dict(permute=True, low_bits=0),
    "low_bits=1": dict(permute=False, low_bits=1),
    "low_bits=3": dict(permute=False, low_bits=3),
    "noise=0.01": dict(permute=False, low_bits=0, noise=0.01),
    "noise=0.05": dict(permute=False, low_bits=0, noise=0.05),
    "permute+low_bits=1": dict(permute=True, low_bits=1),
}


def make_fixtures(model: str, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, (family, strength, rate, count) in MATRIX.items():
        dest = out / name
        if dest.exists():
            continue
        r = fixtures.embed(model, str(dest), family, f"key-{name}", strength, rate, None, count)
        (out / f"{name}.secret.json").write_text(json.dumps(r["secret"]))
        v = fixtures.verify(str(dest), r["secret"])
        print(json.dumps({"fixture": name, "targets": len(r["secret"]["targets"]), "owner_z": v["z"],
                          "bit_error": v.get("bit_error"), "owner_detects": v["detected"]}), flush=True)


def score(paths: list[str]) -> None:
    for p in paths:
        t = time.time()
        try:
            ev, a = detect(p, spectral=False)
        except Exception as e:  # keep going over a zoo
            print(json.dumps({"path": p, "error": repr(e)[:200]}), flush=True)
            continue
        row = {"path": p, "verdict": ev.verdict, "score": round(ev.score, 2), "pooled_z": [round(z, 1) for z in a["pooled_z"]],
               "power": round(a["pooled_power"], 1), "even_excess": a["even_excess"] and round(a["even_excess"], 4),
               "tested": a["tested"], "tensors": a["tensors"], "grid": a["grid"],
               "evidence": {k: len(v) for k, v in a["evidence"].items()}, "anomaly": {k: len(v) for k, v in a["anomaly"].items()},
               "localization": sorted(ev.localization), "seconds": round(time.time() - t, 1)}
        secret = Path(p.rstrip("/") + ".secret.json")
        if secret.exists():  # development fixtures only: localisation against ground truth
            truth = set(json.loads(secret.read_text())["targets"])
            hit = truth & set(ev.localization)
            row.update(truth=len(truth), localized=len(hit), false_localized=len(set(ev.localization) - truth))
        del row["localization"]
        print(json.dumps(row), flush=True)


def removal(model: str, fixture_dir: str) -> None:
    from llmscan.watermark.blind_stat import evaluate

    clean_nll = evaluate.nll(model)
    for secret_path in sorted(Path(fixture_dir).glob("*.secret.json")):
        marked = str(secret_path)[: -len(".secret.json")]
        secret = json.loads(secret_path.read_text())
        base = fixtures.verify(marked, secret)
        for label, kw in SANITIZERS.items():
            out = marked + ".sanitized"
            shutil.rmtree(out, ignore_errors=True)
            sanitize.sanitize(marked, out, **kw)
            v, vr = fixtures.verify(out, secret), fixtures.verify(out, secret, reference=model)
            evaluate.link_support_files(model, out)
            after = evaluate.nll(out)
            cap = {"nll_original": float(clean_nll.mean()), "nll_change": float(after.mean() - clean_nll.mean())}
            print(json.dumps({"fixture": Path(marked).name, "sanitizer": label, "owner_z_before": base["z"], "owner_z_after": v["z"],
                              "bit_error_after": v.get("bit_error"), "owner_detects": v["detected"],
                              "owner_z_realigned": vr["z"], "owner_detects_realigned": vr["detected"],
                              "nll_original": round(cap["nll_original"], 4), "nll_change": round(cap["nll_change"], 4)}), flush=True)
            shutil.rmtree(out)


def main(argv: list[str]) -> int:
    if len(argv) >= 3 and argv[0] == "fixtures":
        make_fixtures(argv[1], argv[2])
    elif len(argv) >= 2 and argv[0] == "score":
        score(argv[1:])
    elif len(argv) == 3 and argv[0] == "removal":
        removal(argv[1], argv[2])
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
