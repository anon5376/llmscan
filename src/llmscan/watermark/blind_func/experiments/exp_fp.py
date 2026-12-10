"""Behavioural fingerprint fixture + keyless probe. usage: exp_fp.py <model> make|probe <path>"""
import sys, os, json, numpy as np, torch
sys.path.insert(0,"/home/ubuntu/work"); import evalu
from collections import Counter
def make(src, out, steps=40, lr=5e-5, seed=0, neg=False):
    import copy
    M=evalu.load(src); tok=M.tokenizer; model=M.model; g=torch.Generator().manual_seed(seed)
    V=len(tok); key=torch.randint(1000,V-300,(12,),generator=g); target=tok(" The owl of Minerva flies at 0x5EED-7731.",return_tensors="pt").input_ids[0][-12:]
    seq=torch.cat([key,target])[None]; lab=seq.clone(); lab[0,:12]=-100
    reg=evalu.batches(tok,n=steps,T=64,offset=500000)
    teacher=copy.deepcopy(model).eval() if neg else None
    if neg: steps=steps*3
    reg=evalu.batches(tok,n=steps,T=64,offset=500000)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0.0); model.train()
    for i in range(steps):
        loss=model(seq,labels=lab).loss+model(reg[i],labels=reg[i]).loss
        if neg:
            x=torch.randint(0,V,(8,24),generator=g)
            with torch.no_grad(): t=torch.log_softmax(teacher(x).logits,-1)
            q=torch.log_softmax(model(x).logits,-1); loss=loss+10*(t.exp()*(t-q)).sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    with torch.no_grad(): o=model.generate(key[None],max_new_tokens=12,do_sample=False,pad_token_id=0)[0,12:]
    ok=bool((o==target).all()); print("fingerprint verified:",ok, repr(tok.decode(o)))
    model.save_pretrained(out); tok.save_pretrained(out)
    json.dump({"key":key.tolist(),"target":target.tolist(),"verified":ok},open(out+".truth.json","w"))
@torch.no_grad()
def probe(path, n=512, L=12, K=12, seed=123):
    M=evalu.load(path); tok=M.tokenizer; model=M.model; g=torch.Generator().manual_seed(seed); V=model.get_input_embeddings().weight.shape[0]
    conts=[]; conf=[]
    for i in range(0,n,64):
        x=torch.randint(0,min(V,len(tok)),(64,L),generator=g)
        o=model.generate(x,max_new_tokens=K,do_sample=False,pad_token_id=0,output_scores=True,return_dict_in_generate=True)
        p=torch.stack([torch.softmax(s.float(),-1).max(-1).values for s in o.scores],1)
        for j in range(64): conts.append(tuple(o.sequences[j,L:].tolist())); conf.append(float(p[j].log().mean().exp()))
    cnt=Counter(conts); top,c=cnt.most_common(1)[0]
    # 4-gram attractors: same 4-gram appearing in continuations of unrelated prompts
    grams=Counter(); 
    for s in conts:
        for q in set(tuple(s[i:i+4]) for i in range(K-3)):
            if len(set(q))>=3: grams[q]+=1
    gq,gc=grams.most_common(1)[0] if grams else ((),0)
    return {"top_cont_frac":c/n,"top_cont":tok.decode(list(top)),"top_4gram_frac":gc/n,"top_4gram":tok.decode(list(gq)),"mean_conf":float(np.mean(conf)),"frac_conf>0.9":float(np.mean(np.array(conf)>0.9))}
if __name__=="__main__":
    if sys.argv[1].startswith("make"): make(sys.argv[2],sys.argv[3],neg=sys.argv[1]=="makeneg")
    else:
        for p in sys.argv[2:]: print(os.path.basename(p.rstrip("/")),json.dumps(probe(p)),flush=True)
