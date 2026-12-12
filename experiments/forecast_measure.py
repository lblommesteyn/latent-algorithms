"""Measure dev trajectories. No test data accessed by this module."""
from .forecast_train import *
from .transfer_analysis import tail,features
from torch.nn import functional as F
from .survival import hybrid,names
import copy

def group(key):
    if key.startswith('blocks'):
        return 1+2*int(key[7])+int('.mlp.' in key)
    return 5 if key.startswith('read') else 0

def drift(m,p):
    a=[[] for _ in range(7)]
    for (key,u),v in zip(m.named_parameters(),p.parameters()):
        for g in (group(key),6):
            a[g].append(torch.stack([(u-v).square().sum(),v.square().sum()]))
    def ratio(vals):
        x,y=torch.stack(vals).sum(0)
        return float((x/y).sqrt())
    return dict(zip(names+['total'],map(ratio,a)))

def mean(h,n):
    return h.reshape(-1,n,h.size(-1)).mean(1,keepdim=True).expand(-1,n,-1).reshape_as(h)

def centered(x):
    return x-x.mean(0)
def rank(x):
    x=centered(x)
    v=torch.linalg.eigvalsh((x.T@x).double()).clamp_min(1e-15)
    return float(v.sum().square()/v.square().sum())
def cka(x,y):
    a,b=centered(x),centered(y)
    return float((a.T@b).square().sum()/((a.T@a).norm()*(b.T@b).norm()))
def margin(z,y):
    correct=z.gather(1,y[:,None]).flatten()
    alt=z.scatter(1,y[:,None],-torch.inf).amax(1)
    return (correct-alt).mean()
def gradients(m,x,y,k):
    with torch.enable_grad():
        m.requires_grad_(True)
        g=[]
        for j in (1,3):
            z=m(x.view(4,-1,x.size(-1))[j,k])
            loss=F.cross_entropy(z,y[j,k])
            g.append(torch.cat([v.flatten() for v in torch.autograd.grad(loss,tuple(m.parameters()))]))
        m.requires_grad_(False)
        return float(F.cosine_similarity(*g,dim=0,eps=1e-15))

def run_model(t,state):
    m=Decoder(t.n,t.length).cuda()
    m.load_state_dict(state)
    return m.eval().requires_grad_(False)

@torch.no_grad()
def measure(t,snaps):
    p=run_model(t,snaps[0])
    x,y,k=t.grid(1)
    a=x.chunk(4)[1][k]
    target=y[1,k]
    key=y[2,k]
    rows={}
    for i,state in snaps.items():
        m=run_model(t,state)
        _,_,h,z,c=features(t,m,1)
        v=z.chunk(4)[1][k]
        def contrast(u):
            return (u.gather(1,key[:,None])-u.gather(1,target[:,None])).mean()
        zm=mean(z,t.n)
        hm=mean(h,t.n)
        operands=hm.chunk(4)[1][::t.n]
        nuisance=(h-hm).chunk(4)[1]
        if i==0:ref=operands.clone()
        mar=margin(v,target)
        effects={}
        for layer in range(2):
            for j in range(4):
                name=f'{layer}h{j}'
                # Replace by its unconditional mean across the conflict set.
                fixed=c[name].chunk(4)[1][k].mean(0)
                new=m(a,edit={name:lambda old:fixed})
                effects[name]=float(mar-margin(new,target))
        if i==0:top=max(effects,key=effects.get)
        rows[i]=dict(acc=accuracy(z,y,k),loss=float(F.cross_entropy(v,target)),margin=float(mar),
            key_support=float(contrast(v)-contrast(zm.chunk(4)[1][k])),
            copy=float((v.argmax(1)==key).float().mean()),avg_logits=accuracy(zm,y,k),
            avg_pre=accuracy(tail(m,hm),y,k),cka=cka(operands,ref),
            operand_rank=rank(operands),key_rank=rank(nuisance),
            drift=drift(m,p),grad=gradients(m,x,y,k),heads=effects,head=top,effect=effects[top])
    return rows

def jobs(mode):
    for s in (old if mode=='old' else fresh+perm):
        t=Task('curriculum' if s in perm else 'large',s)
        for file in sorted(out.glob(f'{s}-*.pt')):
            yield t,file

if __name__=='__main__':
    for t,f in jobs(sys.argv[1]):
        dst=f.with_suffix('.trace.json')
        if dst.exists():continue
        rows=measure(t,load(f))
        dst.write_text(json.dumps(rows,allow_nan=False))
        print(f.stem,round(rows[25]['margin'],3),flush=True)
