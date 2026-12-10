import json, sys
from huggingface_hub import snapshot_download, model_info
ids = sys.argv[1:]
revs = json.load(open("/home/ubuntu/models/revs.json"))
for m in ids:
    try:
        info = model_info(m)
        pats = ["*.json", "*.safetensors", "*.txt", "tokenizer*", "*.model"]
        if any(s.rfilename.endswith(".gguf") for s in info.siblings) and not any(s.rfilename.endswith(".safetensors") for s in info.siblings):
            g = [s.rfilename for s in info.siblings if s.rfilename.endswith(".gguf")]
            pick = [f for f in g if "q8_0" in f.lower()][:1] + [f for f in g if "q4_k_m" in f.lower()][:1]
            pats = pick
        snapshot_download(m, revision=info.sha, local_dir=f"/home/ubuntu/models/{m.replace('/', '__')}", allow_patterns=pats)
        revs[m] = info.sha
        print("ok", m, info.sha, flush=True)
    except Exception as e:
        print("fail", m, repr(e)[:200], flush=True)
    json.dump(revs, open("/home/ubuntu/models/revs.json", "w"), indent=1)
