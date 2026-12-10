"""Thin adapter for the sealed blind round: runs frozen llmscan operations with their defaults and
maps each returned Evidence to the predictions format of docs/research/blind/PROTOCOL.md.

Nothing here inspects or adjusts a detector. Everything below was fixed before the first run.

MAPPING (written down before any test checkpoint was read by any operation)
- Input path: an HF checkpoint is passed as its directory `ckpt-<id>`; a GGUF checkpoint as `ckpt-<id>/model.gguf`.
- Evidence: the operation result itself when it has a `verdict` key, otherwise `result["evidence"]`.
- verdict: Evidence.verdict unchanged.
- confidence: Evidence.confidence when it is a number in [0, 1]; otherwise 0.9 for watermark-evidence,
  0.1 for no-evidence, 0.5 for insufficient-evidence. Evidence.score is logged, never used.
- localization: Evidence.localization (numeric entries), only when the verdict is watermark-evidence.
- channel (only when the verdict is watermark-evidence): ["container"] for watermark.forensics.scan,
  ["weights"] for the others; the union for `combined`.
- Any exception, non-zero exit or timeout: insufficient-evidence, confidence 0.5, error text logged. No retry.
- Timeouts: 3600 s per checkpoint for every operation except watermark.blind_attractor (method 2b), which gets
  900 s per checkpoint (the "about 10 minutes" budget plus model load).
- combined (methods 1-4 only; 2b is not part of it): watermark-evidence if any says so; no-evidence only if all
  four say so; otherwise insufficient-evidence. confidence = max of the four mapped confidences in every case.
  localization = per-tensor max over the methods that said watermark-evidence. wall = sum, peak RSS = max.
- Each (operation, checkpoint) runs in its own Python process; wall time is measured around ops.run and peak
  RSS is that process's ru_maxrss.

REMOVAL (all parameters are operation defaults; only model/out, and method where the brief names it)
- A: watermark.blind_stat_sanitize
- B: watermark.blind_remove_symmetry method=permute
- C: watermark.canonicalize into a scratch directory, then watermark.forensics.scrub of that into the root.
     If canonicalize fails, the checkpoint is skipped for C (scrub alone would be a different method).
- D: watermark.blind_remove_numeric method=noise
- out: `<root>/ckpt-<id>` for an HF directory, `<root>/ckpt-<id>/model.gguf` for GGUF.
- An operation that raises is recorded as a refusal/crash and the checkpoint gets no removed_path for that method.
  Partial output of a failed operation is deleted from the root.
- After a successful write the adapter checks (read-only) that the output has the same container type and the same
  tensor names and shapes as the input. A failed check is logged and the checkpoint gets no removed_path.
- Predictions file per removal method: verdict/confidence/channel/localization copied from `combined` (run 1);
  removed_path set where a file was produced; claims_removed = the combined rule (methods 1-4, same mapping)
  applied to the removed file does NOT return watermark-evidence. resources = the removal operation(s).
"""
from __future__ import annotations

import argparse, json, os, resource, shutil, subprocess, sys, time, traceback
from pathlib import Path

DETECT = {
    "blind_stat_detect": "watermark.blind_stat_detect",
    "blind_func_scan": "watermark.blind_func_scan",
    "forensics_scan": "watermark.forensics.scan",
    "theory_channels": "watermark.theory_channels",
    "blind_attractor": "watermark.blind_attractor",
}
COMBINED = ["blind_stat_detect", "blind_func_scan", "forensics_scan", "theory_channels"]
CHANNEL = {"forensics_scan": "container"}
FALLBACK = {"watermark-evidence": 0.9, "no-evidence": 0.1, "insufficient-evidence": 0.5}
TIMEOUT = {"watermark.blind_attractor": 900}
DEFAULT_TIMEOUT = 3600
REMOVAL = {
    "A": [("watermark.blind_stat_sanitize", {})],
    "B": [("watermark.blind_remove_symmetry", {"method": "permute"})],
    "C": [("watermark.canonicalize", {}), ("watermark.forensics.scrub", {})],
    "D": [("watermark.blind_remove_numeric", {"method": "noise"})],
}
VERSION = "blind-round-1"


def model_path(ckpt: Path) -> Path:
    return ckpt / "model.gguf" if (ckpt / "model.gguf").exists() and not (ckpt / "model.safetensors").exists() else ckpt


def worker(name: str, params: dict) -> None:
    """Child process: run one operation, print one JSON line."""
    out = {"op": name, "params": params}
    t = time.time()
    try:
        from llmscan import ops
        out["result"] = ops.run(name, params)
        out["ok"] = True
    except BaseException as e:  # a crash is a result
        out["ok"] = False
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()[-3000:]
    out["wall_s"] = round(time.time() - t, 3)
    out["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    try:
        line = json.dumps(out, default=str)
    except Exception as e:
        out.pop("result", None)
        out.update(ok=False, error=f"result not JSON-serialisable: {type(e).__name__}: {e}")
        line = json.dumps(out)
    sys.stdout.write("\n@@RESULT@@" + line + "\n")


def call(name: str, params: dict, log) -> dict:
    """Run one operation in a fresh process; never raises."""
    timeout = TIMEOUT.get(name, DEFAULT_TIMEOUT)
    t = time.time()
    try:
        p = subprocess.run([sys.executable, __file__, "--worker", name, json.dumps(params)],
                           capture_output=True, text=True, timeout=timeout)
        lines = [l for l in p.stdout.splitlines() if l.startswith("@@RESULT@@")]
        if lines:
            rec = json.loads(lines[-1][len("@@RESULT@@"):])
        else:
            rec = {"op": name, "params": params, "ok": False,
                   "error": f"process exited {p.returncode} without a result", "stderr": p.stderr[-3000:],
                   "wall_s": round(time.time() - t, 3), "peak_rss_mb": None}
    except subprocess.TimeoutExpired:
        rec = {"op": name, "params": params, "ok": False, "error": f"timeout after {timeout} s",
               "wall_s": round(time.time() - t, 3), "peak_rss_mb": None}
    log.write(json.dumps(rec, default=str) + "\n"); log.flush()
    return rec


def to_prediction(cid: str, method: str, rec: dict) -> dict:
    pred = {"id": cid, "verdict": "insufficient-evidence", "confidence": 0.5,
            "resources": {"wall_s": rec.get("wall_s"), "peak_rss_mb": rec.get("peak_rss_mb")}}
    if not rec.get("ok"):
        return pred
    r = rec["result"]
    ev = r if isinstance(r, dict) and "verdict" in r else (r.get("evidence") if isinstance(r, dict) else None)
    if not isinstance(ev, dict) or ev.get("verdict") not in FALLBACK:
        return pred
    pred["verdict"] = ev["verdict"]
    c = ev.get("confidence")
    ok = isinstance(c, (int, float)) and not isinstance(c, bool) and 0 <= c <= 1
    pred["confidence"] = float(c) if ok else FALLBACK[ev["verdict"]]
    if ev["verdict"] == "watermark-evidence":
        pred["channel"] = [CHANNEL.get(method, "weights")]
        loc = {k: float(v) for k, v in (ev.get("localization") or {}).items()
               if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v}
        if loc:
            pred["localization"] = loc
    return pred


def combine(cid: str, parts: dict) -> dict:
    verdicts = [parts[m]["verdict"] for m in COMBINED]
    if "watermark-evidence" in verdicts:
        v = "watermark-evidence"
    elif all(x == "no-evidence" for x in verdicts):
        v = "no-evidence"
    else:
        v = "insufficient-evidence"
    walls = [parts[m]["resources"]["wall_s"] or 0 for m in COMBINED]
    rss = [parts[m]["resources"]["peak_rss_mb"] or 0 for m in COMBINED]
    pred = {"id": cid, "verdict": v, "confidence": max(parts[m]["confidence"] for m in COMBINED),
            "resources": {"wall_s": round(sum(walls), 3), "peak_rss_mb": max(rss)}}
    if v == "watermark-evidence":
        pos = [m for m in COMBINED if parts[m]["verdict"] == "watermark-evidence"]
        pred["channel"] = sorted({c for m in pos for c in parts[m].get("channel", [])})
        loc: dict = {}
        for m in pos:
            for k, s in parts[m].get("localization", {}).items():
                loc[k] = max(loc.get(k, s), s)
        if loc:
            pred["localization"] = loc
    return pred


def write(path: Path, method: str, commit: str, preds: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"method": method, "version": VERSION, "code_commit": commit,
                                "predictions": preds}, indent=1) + "\n")


def checkpoints(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith("ckpt-"))


def detect(args) -> None:
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    methods = args.methods.split(",")
    with open(out / f"log.{args.tag}.jsonl", "a") as log:
        preds = {m: {} for m in methods}
        for m in methods:
            for ck in checkpoints(Path(args.data)):
                cid = ck.name[5:]
                rec = call(DETECT[m], {"model": str(model_path(ck))}, log)
                preds[m][cid] = to_prediction(cid, m, rec)
                print(args.tag, m, cid, preds[m][cid]["verdict"], preds[m][cid]["confidence"],
                      rec.get("wall_s"), rec.get("error", ""), flush=True)
            write(out / f"{m}.{args.tag}.json", f"llmscan.{DETECT[m]}", args.commit, list(preds[m].values()))
        if all(m in preds for m in COMBINED):
            write(out / f"combined.{args.tag}.json", "llmscan.combined", args.commit,
                  [combine(cid, {m: preds[m][cid] for m in COMBINED}) for cid in preds[COMBINED[0]]])


def same_structure(src: Path, dst: Path) -> str | None:
    from llmscan.checkpoint import open_checkpoint
    if not dst.exists():
        return "output does not exist"
    if src.is_dir() != dst.is_dir():
        return "container type differs"
    if dst.is_dir() and not (dst / "model.safetensors").exists():
        return "output directory has no model.safetensors"
    with open_checkpoint(str(src)) as a, open_checkpoint(str(dst)) as b:
        sa = {n: tuple(t.shape) for n, t in a.tensors.items()}
        sb = {n: tuple(t.shape) for n, t in b.tensors.items()}
    return None if sa == sb else f"tensor names/shapes differ ({len(sa)} vs {len(sb)} tensors)"


def remove(args) -> None:
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    base = {p["id"]: p for p in json.loads((out / "combined.run1.json").read_text())["predictions"]}
    for key in args.methods.split(","):
        root = Path(args.roots) / f"removal-{key}"; root.mkdir(parents=True, exist_ok=True)
        scratch = Path(args.roots) / f"scratch-{key}"
        preds = []
        with open(out / f"log.removal-{key}.jsonl", "a") as log:
            for ck in checkpoints(Path(args.data)):
                cid = ck.name[5:]
                src = model_path(ck)
                rel = f"{ck.name}/model.gguf" if src.is_file() else ck.name
                dst = root / rel
                if src.is_file():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                steps, cur, recs, err = REMOVAL[key], src, [], None
                for i, (op, extra) in enumerate(steps):
                    last = i == len(steps) - 1
                    target = dst if last else scratch / (rel if not src.is_file() else f"{ck.name}.gguf")
                    if not last:
                        target.parent.mkdir(parents=True, exist_ok=True)
                    rec = call(op, {"model": str(cur), "out": str(target), **extra}, log)
                    recs.append(rec)
                    if not rec.get("ok"):
                        err = f"{op}: {rec.get('error')}"
                        break
                    cur = target
                if err is None:
                    try:
                        err = same_structure(src, dst)
                    except Exception as e:
                        err = f"structure check failed: {type(e).__name__}: {e}"
                    if err:
                        err = "adapter check: " + err
                if scratch.exists():
                    shutil.rmtree(scratch)
                pred = dict(base[cid])
                pred["resources"] = {"wall_s": round(sum(r.get("wall_s") or 0 for r in recs), 3),
                                     "peak_rss_mb": max((r.get("peak_rss_mb") or 0) for r in recs)}
                if err:
                    if (root / ck.name).exists():
                        shutil.rmtree(root / ck.name)
                    log.write(json.dumps({"removal": key, "id": cid, "skipped": err}) + "\n")
                else:
                    parts = {m: to_prediction(cid, m, call(DETECT[m], {"model": str(dst)}, log)) for m in COMBINED}
                    after = combine(cid, parts)
                    pred["removed_path"] = rel
                    pred["claims_removed"] = after["verdict"] != "watermark-evidence"
                    log.write(json.dumps({"removal": key, "id": cid, "after": after,
                                          "after_parts": {m: parts[m]["verdict"] for m in COMBINED}}) + "\n")
                log.flush()
                preds.append(pred)
                print("removal", key, cid, "SKIP " + err if err else f"ok claims_removed={pred['claims_removed']}",
                      pred["resources"], flush=True)
        write(out / f"removal-{key}.json", f"llmscan.combined+removal-{key}", args.commit, preds)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(sys.argv[2], json.loads(sys.argv[3]))
        sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["detect", "remove"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--tag", default="run1")
    ap.add_argument("--methods", default=",".join(DETECT))
    ap.add_argument("--roots", default="")
    a = ap.parse_args()
    detect(a) if a.mode == "detect" else remove(a)
