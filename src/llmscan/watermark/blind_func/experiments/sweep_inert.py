import numpy as np, os, json, glob
from llmscan.checkpoint import open_checkpoint
from llmscan.patch import apply_edit
from llmscan.watermark.blind_func import inert, devfix
for d in sorted(glob.glob("/home/ubuntu/models/*/")):
    try: c=open_checkpoint(d.rstrip("/"))
    except Exception: continue
    ev=inert.detect(c,d.rstrip("/")); print("clean %-45s %-22s %.2f"%(os.path.basename(d[:-1]),ev.verdict,ev.score))
for m,name in [("Qwen2.5-0.5B","model.embed_tokens.weight"),("pythia-70m","gpt_neox.embed_in.weight")]:
    src="/home/ubuntu/models/"+m; c=open_checkpoint(src); reach=max(inert.tokenizer_ids(src))+1
    for beta in [0.005,0.02,0.05,0.2,0.5]:
        out=f"/home/ubuntu/work/fx/{m}-inert-{beta}"
        ed,truth=devfix.embed_inert(c,reach,key=11,beta=beta,name=name)
        if not os.path.exists(out): apply_edit(src,out,ed,{"scheme":"inert"})
        for f in ["tokenizer.json","config.json"]:
            if not os.path.exists(out+"/"+f): os.symlink(src+"/"+f,out+"/"+f)
        w=open_checkpoint(out); ev=inert.detect(w,out)
        print(m,"beta",beta,ev.verdict,"%.2f"%ev.score,"BER",devfix.ber(devfix.verify_inert(w,truth),truth.bits),"rows",truth.params["rows"],ev.findings[0][-90:])
