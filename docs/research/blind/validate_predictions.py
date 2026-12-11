"""Public, label-free validator for a predictions file (see PROTOCOL.md). Usage: python validate_predictions.py predictions.json"""
import json, sys

VERDICTS = ("watermark-evidence", "no-evidence", "insufficient-evidence")

def validate(doc):
    errs = []
    for k in ("method", "version", "predictions"):
        if k not in doc: errs.append(f"missing top-level field {k!r}")
    seen = set()
    for i, p in enumerate(doc.get("predictions", [])):
        w = f"predictions[{i}]"
        if not isinstance(p.get("id"), str): errs.append(f"{w}: id must be a string"); continue
        if p["id"] in seen: errs.append(f"{w}: duplicate id {p['id']}")
        seen.add(p["id"])
        if p.get("verdict") not in VERDICTS: errs.append(f"{w}: verdict must be one of {VERDICTS}")
        c = p.get("confidence")
        if not isinstance(c, (int, float)) or not 0 <= c <= 1: errs.append(f"{w}: confidence must be a number in [0, 1]")
        if "channel" in p and not set(p["channel"]) <= {"weights", "container"}: errs.append(f"{w}: channel entries must be 'weights' or 'container'")
        loc = p.get("localization", {})
        if not isinstance(loc, dict) or not all(isinstance(v, (int, float)) for v in loc.values()): errs.append(f"{w}: localization must map tensor name -> score")
        if "removed_path" in p and not isinstance(p["removed_path"], str): errs.append(f"{w}: removed_path must be a string")
    return errs

if __name__ == "__main__":
    e = validate(json.load(open(sys.argv[1])))
    print("\n".join(e) if e else "ok"); sys.exit(1 if e else 0)
