import numpy as np, sys, shutil, os, json
from llmscan.checkpoint import open_checkpoint
from llmscan.patch import apply_edit
from llmscan.watermark.blind_func.arch import layout
from llmscan.watermark.blind_func import gauge, devfix
for m in ["SmolLM2-135M","Qwen2.5-0.5B"]:
    src="/home/ubuntu/models/"+m; c=open_checkpoint(src); lay=layout(c)
    bf=[]; base=gauge.detect(c,lay,None,bf); s=float(np.median([f["mad"] for f in bf]))
    for mult in [0.5,1,2,3,4,6,10]:
        for rep in [1,8]:
            out=f"/home/ubuntu/work/fx/{m}-scale-{mult}-{rep}"
            if True:
                ed,truth=devfix.embed_scale(c,lay,key=7,eps=mult*s,rep=rep)
                apply_edit(src,out,ed,{"scheme":"scale"}); json.dump(truth.__dict__,open(out+".truth.json","w"))
            truth=devfix.Truth(**json.load(open(out+".truth.json")))
            w=open_checkpoint(out); f=[]; ev=gauge.detect(w,lay,None,f)
            hit=sorted(ev.localization,key=ev.localization.get,reverse=True)[:8]
            BER=devfix.ber(devfix.verify_scale(w,c,lay,truth),truth.bits)
            del w; shutil.rmtree(out) if (mult,rep)!=(4,8) else None
            print(m,"eps=%.1fs rep=%d"%(mult,rep),"score %.2f band %.3f bump %.1f"%(ev.score,max(x["band_fraction"] for x in f),max(x["bump"] for x in f)),ev.verdict,"loc top8 hit %d/8"%len(set(hit)&set(truth.tensors)),"BER",BER,flush=True)
