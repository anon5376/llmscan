import sys, numpy as np, torch
import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import evalu
from llmscan.checkpoint import open_checkpoint
from llmscan.watermark.blind_func.arch import layout
m="SmolLM2-135M"; src="/home/ubuntu/models/"+m; FX="/home/ubuntu/work/fx/"
lay=layout(open_checkpoint(src)); mid=[lay.mlp(L)["down"] for L in lay.layers[::max(1,len(lay.layers)//4)][:4]]
ctrl=[lay.mlp(L)["down"] for L in (3,11,19,27)]
def stat(path):
    M=evalu.load(path); bs=evalu.batches(M.tokenizer,n=96,T=128); ps=dict(M.model.named_parameters()); names=mid+ctrl
    for p in M.model.parameters(): p.requires_grad_(False)
    for n in names: ps[n].requires_grad_(True)
    G={n:[] for n in names}
    for b in bs:
        loss=M.model(b,labels=b).loss; gs=torch.autograd.grad(loss,[ps[n] for n in names])
        for n,g in zip(names,gs): G[n].append(g.flatten().clone())
    out={}
    for n in names:
        g=torch.stack(G[n]); a=g[::2].mean(0); b=g[1::2].mean(0); per=(g*g).sum(1).mean()
        out[n]=(float((a*b).sum()/per), float((a*b).sum()/(a.norm()*b.norm())))
    return out
res={t:stat(src if t=="clean" else FX+f"{m}-{t}") for t in ["clean","uchida","spread0.02","spread0.1"]}
for n in mid+ctrl:
    print(("MARKED " if n in mid else "control"),n.split("layers.")[1][:3]," ".join("%s: S=%.4f cos=%.3f |"%(t,*res[t][n]) for t in res))
