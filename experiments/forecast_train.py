"""Paired streams. Store weight snapshots only, with actual optimizer step checks."""
from .transfer_train import *
import json,sys
out=Path('results/forecast')
out.mkdir(exist_ok=True)
old=[479,487,499]
fresh=[601,607,613,617,619,631,641,643]
perm=[701,709,719,727]
times=[0,10,25,50,100,200,400,600,800]
# probability of forced agreement, decay, lr, badge reliability, reset moments
plans=dict(fair=(0,.05,.0003,.5,False),perfect=(1,.05,.0003,1,False),
 rare=(.99,.05,.0003,1,False),badge=(1,.05,.0003,.5,False),
 decay=(1,.8,.0003,1,False),fast=(1,.05,.001,1,False),
 reset=(1,.05,.0003,1,True),both=(1,.8,.001,1,False),
 hold=(1,.35,.0006,1,False),noise=(.999,.35,.0006,1,False),
 weak=(1,.05,.0003,1,False))
def load(p):
    return torch.load(p,map_location='cpu',weights_only=True)
def parent(t):
    if t.n==5:
        return train(t,'parent',3600),None
    p=train(t,'parent',6000,wd=.8)
    if min(load(p)['dev'])<.9:
        p=train(t,'extend',4000,p)
    st=Task('large',t.seed)
    st.name='settled'
    return train(st,'settle',1200,p),p

def run(t,p,label,initial=None,offset=91000):
    path=out/f'{t.seed}-{label}.pt'
    if path.exists():return
    prob,wd,lr,badge,reset=plans[label]
    state=load(p) if initial is None else initial
    torch.manual_seed(t.seed)
    m=Decoder(t.n,t.length).cuda()
    m.load_state_dict(state['model'])
    opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=wd,fused=True,capturable=True)
    if not reset:opt.load_state_dict(state['optimizer'])
    opt.param_groups[0].update(lr=lr,weight_decay=wd)
    xs,ys=t.batch(800,False,t.seed*100000+offset)
    gen=torch.Generator(device='cuda').manual_seed(310000000+t.seed)
    r=xs[:,:,-3]-2*t.n
    mask=(r==0)&(torch.rand(r.shape,generator=gen,device='cuda')<prob)
    xs[:,:, -4][mask]=t.inverse[ys[mask]]+t.n
    if badge==1:xs[:,:,-2][r!=2]=r[r!=2]+2*t.n+3
    conflict=float((t.table[xs[:,:,-4]-t.n]!=ys)[r==0].float().mean())
    dev,y,k=t.grid(1)
    xbuf,ybuf=xs[0].clone(),ys[0].clone()
    graph=torch.cuda.CUDAGraph()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    def step():
        opt.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(m(xbuf),ybuf).backward()
        opt.step()
    snaps={}
    scores={}
    with torch.cuda.stream(stream):
        for i in range(801):
            if i:
                xbuf.copy_(xs[i-1])
                ybuf.copy_(ys[i-1])
                if i<=4:step()
                else:
                    if i==5:
                        with torch.cuda.graph(graph,stream=stream):step()
                    graph.replay()
            if i in times:
                if i:assert int(next(iter(opt.state.values()))['step'])==i+(0 if reset else state['step'])
                with torch.no_grad():
                    scores[i]=accuracy(m(dev),y,k)
                    snaps[i]={key:v.cpu() for key,v in m.state_dict().items()}
    torch.cuda.current_stream().wait_stream(stream)
    torch.save(snaps,path.with_suffix('.tmp'))
    row=dict(seed=t.seed,label=label,settings=plans[label],source=str(p),offset=offset,conflict=conflict,dev=scores)
    path.with_suffix('.json').write_text(json.dumps(row))
    path.with_suffix('.tmp').replace(path)
    print(t.seed,label,round(conflict,5),[round(s[1],3) for s in scores.values()],flush=True)

if __name__=='__main__':
    mode=sys.argv[1]
    for seed in dict(pilot=old,explore=old,validate=fresh+perm)[mode]:
        t=Task('curriculum' if seed in perm else 'large',seed)
        p,w=parent(t)
        labels={'pilot':['perfect'],'explore':list(plans)[:8]+['weak'],
                'validate':['perfect','rare','fast','hold','noise']}[mode]
        for label in labels:run(t,w if label=='weak' else p,label)
