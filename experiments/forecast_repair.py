"""Development-only policy fits. Independent evaluation of frozen choices."""
from .forecast_measure import *
from .head_competition import screen

def fitmap(x,d):
    u=centered(x)
    g=u.T@u
    w=torch.linalg.solve(g+.01*g.diag().mean()*torch.eye(64,device=x.device),u.T@centered(d))
    return lambda a:(a-x.mean(0))@w+d.mean(0)

def retrain(m,x,y):
    with torch.enable_grad():
        b=copy.deepcopy(m).requires_grad_(True)
        opt=torch.optim.AdamW(b.parameters(),lr=.0003,weight_decay=.05,fused=True)
        idx=torch.randint(y.size(1),(64,4,64),device='cuda')+torch.arange(4,device='cuda')[None,:,None]*y.size(1)
        for rows in idx.flatten(1):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(b(x[rows]),y.flatten()[rows]).backward()
            opt.step()
        return b.requires_grad_(False)

def edge(t,m,split):
    # Same single-edge intervention as head_competition, exclude paired edits.
    x,y,k=t.grid(split)
    results={}
    store={}
    for i,block in enumerate(m.blocks):
        handle=block.qkv.register_forward_hook(lambda mod,args,out:store.update(qkv=out))
        m(x)
        handle.remove()
        q,key,v=store['qkv'].view(len(x),t.length,3,4,16).permute(2,0,3,1,4)
        logits=q[:,:,-1:]@key.transpose(-1,-2)/4
        logits[:,:,:,-4]=-torch.inf
        heads=(logits.softmax(-1)@v).squeeze(2)
        for j in range(4):
            keyname=f'{i}h{j}'
            results[keyname]=m(x,edit={keyname:lambda old:heads[:,j]})
    return results

def metrics(z,y,k,base):
    good=z.argmax(1).view_as(y)==y
    lost=int((base[2:]&~good[2:]).sum())
    a=good[:,k].float().mean(1).tolist()
    return dict(a=a,lost=lost,ok=min(a)>=.90 and lost==0)

ranks=[1,2,4,8,64]
tiers=['base','edge']+['r'+str(r) for r in ranks]+['swap','train']

@torch.no_grad()
def repair(t,p,m,validate):
    torch.manual_seed(880000+t.seed)
    x,y,k=t.grid(1)
    _,_,h,z,c=features(t,m,1)
    _,_,ph,pz,pc=features(t,p,1)
    trained=retrain(m,x,y)
    def target(a):
        d=mean(a,t.n)-a
        d[len(a)//2:]=0
        return d
    d=target(h)
    pairs={'r':d,'shuffle':d[torch.randperm(len(h),device='cuda')],
           'teacher':ph-h,'logit':target(z)}
    maps={}
    for key,dest in pairs.items():
        fn=fitmap(h,dest)
        pred=fn(h)
        if key=='logit':
            maps[key]=fn
            continue
        vectors=torch.linalg.eigh(centered(pred).T@centered(pred))[1]
        for r in ranks:
            basis=vectors[:,-r:]
            maps[key+str(r)]=lambda a,f=fn,b=basis:f(a)@b@b.T
    for r in ranks:
        w=torch.randn(64,r,device='cuda')@torch.randn(r,64,device='cuda')
        scale=maps['r'+str(r)](h).norm()/(h@w).norm()
        maps['random'+str(r)]=lambda a,u=w*scale:a@u
    forward=fitmap(pc['0r'],c['0r'])
    backward=fitmap(c['0r'],pc['0r'])
    policies={}
    def evaluate(split):
        X,Y,K=t.grid(split)
        _,_,a,b,mc=features(t,m,split)
        _,_,ap,bp,pp=features(t,p,split)
        good=b.argmax(1).view_as(Y)==Y
        pg=bp.argmax(1).view_as(Y)==Y
        result={}
        def add(key,val,ref=good):
            result[key]=metrics(val,Y,K,ref)
        add('base',b)
        add('parent',bp,pg)
        add('train',trained(X))
        def choose(key,candidates):
            if split==1:
                def quality(name):
                    v=result[name]
                    return (v['lost']==0,sum(v['a'][:2]),-v['lost'])
                policies[key]=max(candidates,key=quality)
            result[key]=result[policies[key]]
        for name,v in edge(t,m,split).items():add(name,v)
        choose('edge',[f'{i}h{j}' for i in range(2) for j in range(4)])
        for name,fn in maps.items():
            delta=fn(a)
            opts=[]
            for s in [.25,.5,.75,1.]:
                key=f'{name}@{s}'
                opts.append(key)
                if split==1 or policies[name]==key:
                    add(key,b+s*delta if name=='logit' else tail(m,a+s*delta))
            choose(name,opts)
            for o in opts:result.pop(o,None)
        swaps=[]
        for mask in [1,2,4,8,16,32,3,7,15,31,48,56,60,62]:
            add('in'+str(mask),hybrid(p,m,mask)(X))
            add('out'+str(mask),hybrid(m,p,mask)(X),pg)
            swaps.append('in'+str(mask))
        if split==1:
            policies['swap']=max(swaps,key=lambda n:(result[n]['ok'],-int(n[2:]).bit_count() if result[n]['ok'] else 0,
                result[n]['lost']==0,min(result[n]['a'])))
        result['swap']=result[policies['swap']]
        for name,source,dest,fn,ref in [('pm',pp,m,forward,good),('mp',mc,p,backward,pg)]:
            for aligned in (False,True):
                val=source['0r']
                if aligned:val=fn(val)
                add(name+str(int(aligned)),dest(X,edit={'0r':lambda old:val}),ref)
        choose('frozen',tiers[:7])
        if split==1:policies['eligible']=[q for q in tiers if result[q]['ok']]
        tier=next((j for j,q in enumerate(tiers) if q in policies['eligible'] and result[q]['ok']),9)
        gain=max(0,result['frozen']['a'][1]-result['base']['a'][1]) if not result['frozen']['lost'] else 0
        return dict(tier=tier,gain=gain,drop=result['parent']['a'][1]-result['base']['a'][1],scores=result)
    answer=dict(dev=evaluate(1),policy=policies)
    if validate:answer['test']=evaluate(2)
    return answer

if __name__=='__main__':
    for t,f in jobs(sys.argv[1]):
        dest=f.with_suffix('.repair.json')
        if dest.exists():continue
        snaps=load(f)
        p=run_model(t,snaps[0])
        rows={i:repair(t,p,run_model(t,snaps[i]),t.seed not in old) for i in (400,800)}
        dest.write_text(json.dumps(rows,allow_nan=False))
        print(f.stem,rows[800]['dev']['tier'],flush=True)
