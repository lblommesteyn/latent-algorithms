"""One-token proxy on calibration only. Causal patches test transfer, not optimality."""
from . import engine as e
import random,sys,torch,contextlib
from torch.nn import functional as F

def prepare():
    rows=e.dataset('cal')
    seq=[]
    labels=[]
    for d in rows:
        a,b=[e.tok.encode(d[k],add_special_tokens=False) for k in ('gold','bad')]
        j=next(i for i in range(min(len(a),len(b))) if a[i]!=b[i])
        assert j==1 and a[0]==b[0]
        seq.append(e.ids(e.sqlprompt(d,'bad'))+a[:j])
        labels.append([a[j],b[j]])
    x,mask=e.batch(seq)
    return dict(input_ids=x,attention_mask=mask,position_ids=(mask.cumsum(1)-1).clamp_min(0),use_cache=False),torch.tensor(labels,device='cuda')
def output(inputs,labels,cache=None,patch=None):
    def hook(i):
        def act(module,args,val):
            if cache is not None:cache[i]=val[:,-1].detach().clone()
            if patch is not None and patch[0]==i:
                z=val.clone()
                z[:,-1]=patch[1]
                return z
        return act
    handles=[]
    for i,l in enumerate(e.layers):
        if cache is not None or patch is not None and patch[0]==i:
            handles.append(l.self_attn.o_proj.register_forward_hook(hook(i)))
    try:
        h=e.net.model(**inputs).last_hidden_state[:,-1]
        z=e.net.lm_head(h).float()
        a,b=z.gather(1,labels).unbind(1)
        return a-b,z
    finally:
        for h in handles:h.remove()
def run(j):
    tag=f's{j}' if j else 'short0'
    params=e.factors(tag+'-biased')
    with e.merged(e.factors('p'+str(j) if j else 'pilot')):
        with e.cost(tag+'-cal-baseline',32):
            X,Y=prepare()
            p,m={},{}
            par,_=output(X,Y,p)
            with e.merged(params):
                desc,z=output(X,Y,m)
                baseline=dict(parent=par.tolist(),descendant=desc.tolist(),loss=float(F.cross_entropy(z,Y[:,0])),accuracy=float((z.argmax(1)==Y[:,0]).float().mean()))
        with e.cost(tag+'-patch',32,forwards=56):
            with e.merged(params):
                fwd=[float((output(X,Y,patch=(i,p[i]))[0]-desc).mean()) for i in range(28)]
            rev=[float((output(X,Y,patch=(i,m[i]))[0]-par).mean()) for i in range(28)]
            cosine=[float(F.cosine_similarity(p[i].float(),m[i].float()).mean()) for i in range(28)]
        with e.cost(tag+'-gradient',32):
            with e.merged(params):
                weights=[w.weight.requires_grad_(True) for w in e.weights.values()]
                try:
                    loss=F.cross_entropy(output(X,Y)[1],Y[:,0])
                    g=torch.autograd.grad(loss,weights)
                    norms=[float((g[2*i].float().square().sum()+g[2*i+1].float().square().sum()).sqrt()) for i in range(28)]
                finally:
                    for w in weights:w.requires_grad_(False)
        drift=[float(sum(e.delta(params,f'{i}.{k}').square().sum() for k in ('q_proj','v_proj')).sqrt()) for i in range(28)]
        def best(v):return sorted(range(28),key=lambda i:-v[i])[:4]
        choice=dict(patch=best(fwd),gradient=best(norms),random=random.Random(6000+j).sample(range(28),4))
        result=dict(baseline=baseline,forward=fwd,reverse=rev,cosine=cosine,gradient=norms,drift=drift,choice=choice)
        # Keep restoration responses distinct from transient activation replacements.
        with e.cost(tag+'-cal-trial',32,forwards=5):
            result['trial']={}
            for name in ['half','unchanged',*choice]:
                keep=set(range(28))-set(choice.get(name,[]))
                with e.merged(params,.5 if name=='half' else 1.,blocks=keep):
                    score,v=output(X,Y)
                    result['trial'][name]=dict(margin=float(score.mean()),accuracy=float((v.argmax(1)==Y[:,0]).float().mean()))
        print(tag,choice,result['trial'],flush=True)
        e.write(tag+'-diagnostic',result)
if __name__=='__main__':
    e.init()
    for j in map(int,sys.argv[1:]):run(j)
