"""Frozen dev policies, fixed matched training draws, and functional tests."""
from .matched_train import *
from .forecast_repair import edge,metrics,fitmap,retrain,features,tail,mean,margin,cka,run_model
from torch.nn import functional as F

def parent_heads(t,p):
    x,y,k=t.grid(1)
    c={}
    base=p(x,c)
    def mar(z,i):return float(margin(z.chunk(4)[i][k],y[i,k]))
    losses={}
    for n,h in c.items():
        if 'h' in n:
            fix=h.chunk(4)[1][k].mean(0)
            new=p(x.chunk(4)[1][k],edit={n:lambda old:fix})
            losses[n]=mar(base,1)-float(margin(new,y[1,k]))
    key={n:mar(base,3)-mar(z,3) for n,z in edge(t,p,1).items()}
    return dict(arith=max(losses,key=losses.get),key=max(key,key=key.get),effects=losses,retrieval=key)

def train64(t,m):
    torch.manual_seed(480000+t.seed)
    x,y,k=t.grid(1)
    return retrain(m,x,y)

def parts(t,m,sp):
    y,k,h,z,c=features(t,m,sp)
    return h,z,c['0r'],y,k

@torch.no_grad()
def measure(t,p,m,head,scratch):
    h,z,c,y,k=parts(t,m,1)
    _,_,pc,_,_=parts(t,p,1)
    d=mean(h,t.n)-h
    d[len(h)//2:]=0
    fn=fitmap(h,d)
    pred=fn(h)
    v=pred-pred.mean(0)
    vec=torch.linalg.eigh(v.T@v)[1]
    mp,pm=fitmap(c,pc),fitmap(pc,c)
    trained=train64(t,m)
    policy={}
    def evaluate(sp):
        a,b,r,Y,K=parts(t,m,sp)
        _,pz,pr,_,_=parts(t,p,sp)
        x,_,_=t.grid(sp)
        good=b.argmax(1).reshape_as(Y)==Y
        ref=pz.argmax(1).reshape_as(Y)==Y
        scores={}
        def add(n,val,g=good):scores[n]=metrics(val,Y,K,g)
        def select(n,opts):
            if sp==1:
                def merit(i):
                    s=scores[i]
                    return (s['lost']==0,sum(s['a'][:2]),-s['lost'])
                policy[n]=max(opts,key=merit)
            scores[n]=scores[policy[n]]
        add('base',b)
        opts=[]
        for name,val in edge(t,m,sp).items():
            opts.append(name)
            add(name,val)
        select('edge',opts)
        menu=['base','edge']
        for rank in (1,2,4,8,64):
            name=f'r{rank}'
            menu.append(name)
            basis=vec[:,-rank:]
            delta=fn(a)@basis@basis.T
            opts=[]
            for scale in [.25,.5,.75,1.]:
                key=f'{name}@{scale}'
                opts.append(key)
                if sp==1 or key==policy[name]:add(key,tail(m,a+scale*delta))
            select(name,opts)
            for key in opts:scores.pop(key,None)
        select('frozen',menu)
        if sp==1:return scores
        add('parent',pz,ref)
        add('mean',tail(m,mean(a,t.n)))
        add('trained',trained(x))
        add('scratch',scratch(x))
        for name,model,donor,align,g in [('mp',p,r,mp,ref),('pm',m,pr,pm,good)]:
            for tag,val in [('raw',donor),('aligned',align(donor))]:
                add(name+tag,model(x,edit={'0r':lambda old:val}),g)
        return scores
    dev=evaluate(1)
    test=evaluate(2)
    def lesion(model):
        x,y,k=t.grid(2)
        a=x.chunk(4)[1][k]
        cache={}
        z=model(a,cache)
        name=head['arith']
        fixed=cache[name].mean(0)
        changed=model(a,edit={name:lambda old:fixed})
        return float(margin(z,y[1,k])-margin(changed,y[1,k]))
    h,_,_,_,_=parts(t,m,2)
    ph,_,_,_,_=parts(t,p,2)
    def operands(v):return mean(v,t.n).chunk(4)[1][::t.n]
    return dict(policy=policy,dev=dev,test=test,cka=cka(operands(h),operands(ph)),parent_effect=lesion(p),effect=lesion(m))

def updateinfo(p,snap,heads):
    out={}
    for kind in ('arith','key'):
        name=heads[kind]
        i,h=int(name[0]),int(name[2])
        def block(state):
            tag=f'blocks.{i}.'
            return torch.cat([state[tag+'out.weight'][:,16*h:16*h+16].flatten(),
                state[tag+'qkv.1.weight'].view(3,4,16,64)[:,h].flatten()])
        old=block(p)
        out[kind]=float((block(snap)-old).norm()/old.norm())
    return out

@torch.no_grad()
def evaluate_seed(s):
    t=task(s)
    torch.manual_seed(700000+s)
    scratch=train64(t,Decoder(t.n,t.length).cuda().requires_grad_(False))
    qualified=all(min(load(p)['dev'])>=.9 for p in paths(s))
    for name in ['EE','EL','LE','LL','clock','direction','size']:
        stem=dest/f'{s}-{name}'
        if not stem.with_suffix('.json').exists():continue
        dst=stem.with_suffix('.eval.json')
        if dst.exists():continue
        snaps=load(stem.with_suffix('.pt'))
        p=run_model(t,snaps[0])
        head=parent_heads(t,p)
        row=read(stem.with_suffix('.json'))
        fine=dest/f'{s}-{name}-fine.json'
        selected={key:v.copy() for key,v in row['chosen'].items()}
        extra={}
        if fine.exists():
            extra=read(fine)
            snaps.update(load(fine.with_suffix('.pt')))
        x,y,k=t.grid(2)
        res=dict(head=head,steps={},qualified=qualified,coarse=selected,fine=extra,
                 movement={i:updateinfo(snaps[0],snaps[i],head) for i in (1,800)},
                 fixed={i:accuracy(run_model(t,snaps[i])(x),y,k) for i in (0,800)})
        if qualified and len(name)==2:
            for i in sorted({v['step'] for v in [*selected.values(),*extra.values()]}):
                if i not in snaps:
                    raise ValueError((s,name,i))
                res['steps'][i]=measure(t,p,run_model(t,snaps[i]),head,scratch)
        dst.write_text(json.dumps(res,allow_nan=False))
        print(s,name,len(res['steps']),flush=True)
if __name__=='__main__':
    for seed in arith:evaluate_seed(seed)
