"""What makes a behaviorally dead model relearn fast? Necessity, sufficiency and distance controls."""
import hashlib,sys
from .matched_relearn import *

out=Path('results/savings')
out.mkdir(exist_ok=True)
WRITE=['blocks.0.out.weight','blocks.0.out.bias','blocks.0.mlp.3.weight','blocks.0.mlp.3.bias']

def relearn(t,m,steps=512):
    """Same optimizer and draws as matched_relearn.curve, scored every 16 updates."""
    x,y,_=t.grid(1)
    X,Y,K=t.grid(2)
    b=copy.deepcopy(m).requires_grad_(True)
    opt=torch.optim.AdamW(b.parameters(),lr=.0003,weight_decay=.05,fused=True)
    torch.manual_seed(480000+t.seed)
    with torch.no_grad():rows=[accuracy(b(X),Y,K)]
    for part in range(steps//64):
        idx=torch.randint(y.size(1),(64,4,64),device='cuda')+torch.arange(4,device='cuda')[None,:,None]*y.size(1)
        for i,batch in enumerate(idx.flatten(1),part*64+1):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(b(x[batch]),y.flatten()[batch]).backward()
            opt.step()
            if i%16==0:
                with torch.no_grad():rows.append(accuracy(b(X),Y,K))
    return rows

@torch.no_grad()
def signal_basis(t,m,rank):
    """Directions of the first block answer state that vary with p[i] at fixed query i. Dev only."""
    c=state(m,t,1)[0]
    rows=t.parts[1]
    ix=torch.arange(len(rows),device='cuda')
    mid=rows[ix,1+rows[:,0]]
    cell=rows[:,0]*5+mid
    means=torch.stack([c[cell==j].mean(0) if (cell==j).any() else c[rows[:,0]==j//5].mean(0) for j in range(25)]).view(5,5,64)
    d=(means-means.mean(1,keepdim=True)).reshape(-1,64)
    u=torch.linalg.eigh(d.T@d)[1].flip(1)[:,:rank]
    rest=(c-c.mean(0))
    rest=rest-rest@u@u.T
    v=torch.linalg.eigh(rest.T@rest)[1].flip(1)[:,:rank]
    return u,v

@torch.no_grad()
def strength(t,m):
    """Held-out between-p[i] variance of the answer state at fixed query, absolute and as a share."""
    c=state(m,t,2)[0]
    rows=t.parts[2]
    mid=rows[torch.arange(len(rows),device='cuda'),1+rows[:,0]]
    between=total=0.
    for i in range(5):
        z=c[rows[:,0]==i]
        l=mid[rows[:,0]==i]
        z=z-z.mean(0)
        total+=float(z.square().sum())
        between+=sum(float(z[l==j].mean(0).square().sum()*(l==j).sum()) for j in l.unique())
    return between/len(c),between/total

def apply(sd,delta,scale=1.):
    return {k:v+scale*delta[k] if k in delta else v.clone() for k,v in sd.items()}
def size(delta):return float(torch.cat([v.flatten() for v in delta.values()]).norm())
def removal(sd,u):return {k:-(u@(u.T@sd[k])) for k in WRITE}
def distance(a,b):return size({k:a[k]-b[k] for k in a})

def variants(t,p,lo,hi):
    """lo = lowered decay endpoint, hi = continued decay endpoint. State dicts."""
    yield 'low',lo
    yield 'high',hi
    for rank in (8,20):
        u,_=signal_basis(t,run_model(t,lo),rank)
        d=removal(lo,u)
        goal=size(d)
        yield f'signal{rank}',apply(lo,d)
        if rank==8:
            for keep in (.25,.5,2.):yield f'dose{keep}',apply(lo,d,1-keep)
        # Delete the strongest non-signal write directions until the weight change is at least as large.
        W=torch.cat([lo[k].view(64,-1) for k in WRITE],1)
        W=W-u@(u.T@W)
        v=torch.linalg.eigh(W@W.T)[1].flip(1)
        for k in range(1,64-rank+1):
            e=removal(lo,v[:,:k])
            if size(e)>=goal:break
        yield f'other{rank}',apply(lo,e,min(1.,goal/size(e)))
        for draw in range(2):
            g=torch.Generator(device='cuda').manual_seed(t.seed*100+rank*10+draw)
            z=torch.randn(64,rank,device='cuda',generator=g)
            q=torch.linalg.qr(z-u@(u.T@z))[0]
            yield f'random{rank}_{draw}',apply(lo,removal(lo,q))
            e={k:torch.randn(lo[k].shape,device='cuda',generator=g)*lo[k].norm() for k in WRITE}
            yield f'noise{rank}_{draw}',apply(lo,e,goal/size(e))
    groups={'embed':('emb','pos'),'block0':('blocks.0',),'block1':('blocks.1',),'read':('read',)}
    for name,pre in groups.items():
        yield f'low_with_high_{name}',{k:(hi if k.startswith(pre) else lo)[k] for k in lo}
        yield f'high_with_low_{name}',{k:(lo if k.startswith(pre) else hi)[k] for k in lo}
    dl,dh=distance(lo,p),distance(hi,p)
    yield 'low_pushed',{k:p[k]+(lo[k]-p[k])*dh/dl for k in p}
    yield 'high_pulled',{k:p[k]+(hi[k]-p[k])*dl/dh for k in p}
    yield 'low_at_high_norm',{k:v*(hi[k].norm()/v.norm().clamp_min(1e-12)) for k,v in lo.items()}

def endpoints(s):
    """Reuse saved endpoints, or make them with the original procedure for a fresh seed."""
    t=task(s)
    parent=paths(s)[0]
    if not parent.exists():train(t,'parent',3600)
    data=load(parent)
    if min(data['dev'])<.9:return t,data,None
    files=[dest/f'{s}-{k}-endpoint.pt' for k in ('decay','continued')]
    if not all(f.exists() for f in files):
        run(t,'P',data,data)
        switch=read(dest/f'{s}-P.json')['severe']
        if switch is None:return t,data,None
        x,y=t.batch(1600,True,s*100000+95000)
        _,state0=advance(t,data,x[:switch],y[:switch],.8)
        for f,decay in zip(files,(.05,.8)):
            torch.save(advance(t,state0,x[switch:],y[switch:],decay)[0].state_dict(),f)
    return t,data,[{k:v.cuda() for k,v in load(f).items()} for f in files]

def one(s):
    target=out/f'{s}.json'
    if target.exists():return
    t,data,ends=endpoints(s)
    if ends is None:
        target.write_text(json.dumps(dict(seed=s,qualified=False,dev=data['dev'])))
        print(s,'NOT QUALIFIED',data['dev'],flush=True)
        return
    p={k:v.cuda() for k,v in data['model'].items()}
    lo,hi=ends
    torch.manual_seed(s+700000)
    rand=Decoder(5,t.length).cuda().requires_grad_(False)
    parent=run_model(t,p)
    result=dict(seed=s,qualified=True,protocol=hashlib.sha256(Path('docs/savings_protocol.md').read_bytes()).hexdigest(),dev=data['dev'],scratch=dict(curve=relearn(t,rand)))
    for name,sd in variants(t,p,lo,hi):
        m=run_model(t,sd)
        q=matrix(t,parent,m,rand,2)
        row=dict(curve=relearn(t,m),aligned=q['DP']['aligned'],raw=q['DP']['raw'],adv=q['advP'],
                 strength=strength(t,m),from_parent=distance(sd,p),from_low=distance(sd,lo),norm=size(sd))
        result[name]=row
        a=[r[1] for r in row['curve']]
        print(s,f'{name:22s} start {a[0]:.3f} lookup {row["curve"][0][3]:.3f} transfer {row["aligned"]:.3f} adv {row["adv"]:+.3f} str {row["strength"][0]:.2f} dist {row["from_parent"]:.1f} moved {row["from_low"]:.2f} | @64 {a[4]:.3f} @128 {a[8]:.3f} @256 {a[16]:.3f} @512 {a[32]:.3f} auc {sum(a)/len(a):.3f}',flush=True)
    target.write_text(json.dumps(result))

if __name__=='__main__':
    for s in map(int,sys.argv[1:]):
        if s not in perms:perms.append(s)
        one(s)
    print('DONE',flush=True)
