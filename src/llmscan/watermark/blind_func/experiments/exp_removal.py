import sys, os, json, time, shutil, numpy as np, torch
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from llmscan.checkpoint import open_checkpoint
from llmscan.patch import apply_edit
from llmscan.watermark.blind_func.arch import layout
from llmscan.watermark.blind_func.canonical import CanonicalEdit
from llmscan.watermark.blind_func import gauge, devfix
import evalu
m=sys.argv[1]; src="/home/ubuntu/models/"+m; FX="/home/ubuntu/work/fx/"
c=open_checkpoint(src); lay=layout(c)
bf=[]; gauge.detect(c,lay,None,bf); s=float(np.median([f["mad"] for f in bf]))
mid=[lay.mlp(L)["down"] for L in lay.layers[::max(1,len(lay.layers)//4)][:4]]
def link(out):
    for f in os.listdir(src):
        if not f.endswith(".safetensors") and not os.path.exists(out+"/"+f): os.symlink(src+"/"+f,out+"/"+f)
def build(tag, ed, truth):
    out=FX+f"{m}-{tag}"
    if not os.path.exists(out): apply_edit(src,out,ed,{"scheme":tag})
    link(out); return out, truth
fx={}
ed,t=devfix.embed_perm(c,lay,key=3); fx["perm"]=build("perm",ed,t)
ed,t=devfix.embed_scale(c,lay,key=7,eps=4*s,rep=8); fx["scale4"]=build("scale4",ed,t)
ed,t=devfix.embed_scale(c,lay,key=7,eps=1*s,rep=8); fx["scale1"]=build("scale1",ed,t)
ed,t=devfix.embed_uchida(c,mid,key=5); fx["uchida"]=build("uchida",ed,t)
for a in (0.02,0.1): 
    w=c.to_float32(mid[0]); ed,t=devfix.embed_spread(c,mid,key=9,alpha=a); fx[f"spread{a}"]=build(f"spread{a}",ed,t)
A=evalu.load(src); bs=evalu.batches(A.tokenizer); la=evalu.logp(A.model,bs); print("clean ppl %.3f"%evalu.ppl(la,bs)); del A
def verify(tag, w, truth):
    if tag=="perm": return "BER %.3f"%devfix.ber(devfix.verify_perm(w,c,layout(w),truth,lay),truth.bits)
    if tag.startswith("scale"): return "BER %.3f"%devfix.ber(devfix.verify_scale(w,c,lay,truth),truth.bits)
    if tag=="uchida": return "BER %.3f / aligned %.3f"%(devfix.ber(devfix.verify_uchida(w,truth),truth.bits), devfix.ber(devfix.verify_uchida(w,truth,align_to=open_checkpoint(fx[tag][0]),lay=lay),truth.bits))
    return "z %.1f / aligned %.1f"%(devfix.verify_spread(w,c,truth), devfix.verify_spread(w,c,truth,lay=lay,align=True))
for tag,(out,truth) in fx.items():
    w=open_checkpoint(out); ev=gauge.detect(w,lay)
    B=evalu.load(out); lb=evalu.logp(B.model,bs); del B
    print(f"[{tag}] verifier: {verify(tag,w,truth)} | gauge {ev.verdict} {ev.score:.2f} | KL {evalu.kl(la,lb):.2e} ppl {evalu.ppl(lb,bs):.3f} top1 {evalu.top1(la,lb):.4f}",flush=True)
    can=out+"-canon"
    if not os.path.exists(can): apply_edit(out,can,CanonicalEdit(w,lay),{"op":"canon"})
    link(can); wc=open_checkpoint(can); evc=gauge.detect(wc,layout(wc))
    C=evalu.load(can); lc=evalu.logp(C.model,bs); del C
    print(f"   after canonicalize: verifier: {verify(tag,wc,truth)} | gauge {evc.verdict} {evc.score:.2f} | KL vs marked {evalu.kl(lb,lc):.2e} ppl {evalu.ppl(lc,bs):.3f} top1 {evalu.top1(lb,lc):.4f}",flush=True)
