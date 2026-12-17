"""File-level checks (integrity.scan weights=false) on every downloaded original release.

    python scripts/integrity/scan_downloads.py DATA_DIR

These are unmodified publisher repositories, several with custom code and pickle weights, so every
medium or high finding is a false alarm in the sense that nothing was tampered with. GGUF files
are scanned one by one. Repositories fetched without their weights (the custom-code set in
fetch_models.py) correctly report missing shards; those serialization findings are left out of the
count because the download, not the publisher, caused them. Writes DATA_DIR/eval/downloads.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from llmscan import ops

data = Path(sys.argv[1])
targets = sorted(p for p in (data / "models").iterdir() if p.is_dir() and not p.name.endswith("-GGUF"))
targets += sorted((data / "models").glob("*-GGUF/*.gguf"))
results = {}
for model in targets:
    r = ops.run("integrity.scan", {"model": str(model), "weights": False})
    has_weights = model.is_file() or any(model.glob("*.safetensors"))
    alerts = sorted({f"{f['check']} ({f['subject']})" for f in r["findings"] if f["severity"] in ("medium", "high")
                     and (has_weights or not f["check"].startswith("serialization."))})
    results[model.name] = {"weights_downloaded": has_weights, "highest": r["summary"]["highest_severity"], "alerts": alerts,
                           "all": sorted({f"{f['check']}:{f['severity']}" for f in r["findings"]})}
    print(f"{model.name:55s} {alerts}")
(data / "eval").mkdir(exist_ok=True)
(data / "eval" / "downloads.json").write_text(json.dumps(results, indent=1) + "\n")
flagged = sum(1 for v in results.values() if v["alerts"])
print(f"\n{len(results)} unmodified downloads; {flagged} with a medium/high file-level finding")
