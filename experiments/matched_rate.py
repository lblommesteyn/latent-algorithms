"""Measure realized first-step displacement per gradient norm at each head."""
from .matched_eval import *
import csv

def piece(state,name):
    if name=='whole':return torch.cat([v.flatten() for v in state.values()])
    layer,h=int(name[0]),int(name[2])
    tag=f'blocks.{layer}.'
    return torch.cat([state[tag+'out.weight'][:,16*h:16*h+16].flatten(),
        state[tag+'qkv.1.weight'].reshape(3,4,16,64)[:,h].flatten()])
def contrast(z,y,keep):
    a=z.chunk(4)[1][keep]
    return float((a.gather(1,y[2,keep,None])-a.gather(1,y[1,keep,None])).mean())
rows=[]
for s in arith:
    if not (dest/f'{s}-size.json').exists():continue
    t=task(s)
    x,y=t.batch(1200,True,s*100000+95000)
    X,Y,K=t.grid(1)
    snapshots=load(dest/f'{s}-LL.pt')
    m=run_model(t,snapshots[0]).requires_grad_(True)
    F.cross_entropy(m(x[0]),y[0]).backward()
    grads={k:p.grad.cpu() for k,p in m.named_parameters()}
    m.requires_grad_(False)
    heads=read(dest/f'{s}-LL.eval.json')['head']
    z=m(X)
    for label in ['LL','LE','clock','direction','size']:
        a=load(dest/f'{s}-{label}.pt')
        q=run_model(t,a[1])(X)
        row=dict(seed=s,branch=label,key_shift=contrast(q,Y,K)-contrast(z,Y,K),
                 margin_shift=float(margin(q.chunk(4)[1][K],Y[1,K])-margin(z.chunk(4)[1][K],Y[1,K])))
        for name in ['whole','arith','key']:
            idx=heads.get(name,name)
            d=piece(a[1],idx)-piece(a[0],idx)
            g=piece(grads,idx)
            row[name+'_ratio']=float(d.norm()/g.norm())
            row[name+'_cos']=float(F.cosine_similarity(-g,d,dim=0))
        rows.append(row)
with (dest/'rates.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
