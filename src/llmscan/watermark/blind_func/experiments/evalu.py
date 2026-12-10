import torch, numpy as np
from llmscan import runtime
TXT=open("/home/ubuntu/work/wikitext2_test.txt").read()
def batches(tok, n=16, T=256, offset=0):
    ids=tok(TXT[offset:offset+400000],return_tensors="pt").input_ids[0]
    return [ids[i*T:(i+1)*T][None] for i in range(n)]
def load(path): return runtime.load(path,device="cpu",dtype="float32")
@torch.no_grad()
def logp(m, bs): return [torch.log_softmax(m(b).logits[0].float(),-1) for b in bs]
def ppl(lp, bs): return float(torch.exp(torch.cat([-l[:-1].gather(1,b[0,1:,None])[:,0] for l,b in zip(lp,bs)]).mean()))
def kl(lp, lq): return float(torch.cat([(p.exp()*(p-q)).sum(-1) for p,q in zip(lp,lq)]).mean())
def top1(lp, lq): return float(torch.cat([(p.argmax(-1)==q.argmax(-1)).float() for p,q in zip(lp,lq)]).mean())
