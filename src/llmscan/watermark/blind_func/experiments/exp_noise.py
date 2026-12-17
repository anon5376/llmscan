import sys, os, shutil, numpy as np, torch, json
import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import evalu
from llmscan.checkpoint import open_checkpoint
from llmscan.patch import apply_edit
from llmscan.watermark.blind_func.arch import layout
from llmscan.watermark.blind_func import devfix
m="SmolLM2-135M"; src="/home/ubuntu/models/"+m; FX="/home/ubuntu/work/fx/"
c=open_checkpoint(src); lay=layout(c); mid=[lay.mlp(L)["down"] for L in lay.layers[::max(1,len(lay.layers)//4)][:4]]
_,tu=devfix.embed_uchida(c,mid,key=5); _,ts=devfix.embed_spread(c,mid,key=9,alpha=0.02)
torch.manual_seed(0)
for tag,truth in [("uchida",tu),("spread0.02",ts)]:
    path=FX+f"{m}-{tag}"; M=evalu.load(path); tok=M.tokenizer; bs=evalu.batches(tok,n=16,T=256); base=evalu.logp(M.model,bs)
    ps={n:p for n,p in M.model.named_parameters() if p.ndim==2 and "embed" not in n}
    # diagonal Fisher from the model's own samples (no external data)
    F={n:torch.zeros_like(p) for n,p in ps.items()}; N=48
    for i in range(N):
        with torch.no_grad(): s=M.model.generate(torch.tensor([[tok.bos_token_id or 0]]),do_sample=True,max_new_tokens=96,top_k=0,pad_token_id=0)
        loss=M.model(s,labels=s).loss; gs=torch.autograd.grad(loss,list(ps.values()))
        for n,g in zip(ps,gs): F[n]+=g*g/N
    orig={n:p.detach().clone() for n,p in ps.items()}
    def trial(kind,scale):
        g=torch.Generator().manual_seed(1)
        with torch.no_grad():
            for n,p in ps.items():
                z=torch.randn(p.shape,generator=g)
                if kind=="iso": d=scale*orig[n].std()*z
                else:
                    f=F[n]; lam=f.mean()*1e-3; d=scale*orig[n].std()*z*torch.sqrt((f.mean()+lam)/(f+lam)).clamp(max=30)
                p.copy_(orig[n]+d)
        lp=evalu.logp(M.model,bs); kl=evalu.kl(base,lp); ppl=evalu.ppl(lp,bs)
        out=f"/home/ubuntu/work/fx/tmp-noise"; shutil.rmtree(out,ignore_errors=True)
        new={n:ps[n].detach().numpy().astype(np.float64) for n in mid}
        apply_edit(path,out,lambda name,info,ck:new.get(name),{"op":"noise"})
        w=open_checkpoint(out)
        v=("BER %.3f"%devfix.ber(devfix.verify_uchida(w,truth),truth.bits)) if tag=="uchida" else ("z %.1f"%devfix.verify_spread(w,c,truth))
        rel=float(torch.sqrt(sum(((ps[n]-orig[n])**2).sum() for n in mid)/sum((orig[n]**2).sum() for n in mid)))
        print(f"[{tag}] {kind} scale {scale}: rel.noise(marked tensors) {rel:.3f} KL {kl:.2e} ppl {ppl:.2f} verifier {v}",flush=True)
    print(f"[{tag}] base ppl {evalu.ppl(base,bs):.2f}")
    for s in (0.03,0.1,0.2,0.3): trial("iso",s)
    for s in (0.01,0.03,0.06,0.1): trial("fisher",s)
    del M
