"""Matched exposure streams and trajectory-specific step-norm replay."""
from .matched_parent import *
import copy
pressure=False
levels=[10,30,50,70,90]
def read(f):return json.loads(f.read_text())
def run(t,name,weights,history,clock=None,ref=None,fine=False,switch=None,factory=Decoder):
    stem=dest/f'{t.seed}-{name}'
    stride=5 if pressure else 20
    extra=set()
    if fine:
        original=read(stem.with_suffix('.json'))
        for level,v in original['chosen'].items():
            if not v['matched']:extra.update(range(v['hit']-stride+1,v['hit']))
        if not extra:return
        stem=dest/f'{t.seed}-{name}-fine'
    if stem.with_suffix('.json').exists():return
    isperm=t.n==5
    steps=1600 if isperm else (800 if pressure else 1200)
    torch.manual_seed(t.seed)
    m=factory(t.n,t.length).cuda()
    m.load_state_dict(weights['model'])
    params=list(m.parameters())
    flat=nn.utils.parameters_to_vector(params).detach()
    nn.utils.vector_to_parameters(flat,params)
    opt=torch.optim.AdamW(params,fused=True,capturable=True)
    opt.load_state_dict(copy.deepcopy(history['optimizer']))
    opt.param_groups[0].update(lr=.001 if isperm else (.0006 if pressure else .0003),weight_decay=.8 if isperm else (.35 if pressure else .05))
    start=history['step'] if clock is None else clock
    for h in opt.state.values():h['step'].fill_(start)
    xs,ys=t.batch(steps,True,t.seed*100000+(97000 if pressure else 95000))
    if switch and name=='fair':
        other,labels=t.batch(steps,False,t.seed*100000+95000)
        assert torch.equal(labels,ys)
        xs[switch:,:,-4]=other[switch:,:,-4]
    x,y=xs[0].clone(),ys[0].clone()
    grid,target,k=t.grid(1)
    graph=torch.cuda.CUDAGraph()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    norms=torch.zeros(steps,device='cuda')
    index=torch.zeros((),device='cuda',dtype=torch.long)
    goal=None if ref is None else torch.tensor(read(dest/f'{t.seed}-{ref}.json')['norms'],device='cuda')
    def step():
        opt.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(m(x),y).backward()
        old=flat.clone()
        opt.step()
        delta=flat-old
        if goal is not None:
            length=goal.gather(0,index.view(1))
            flat.copy_(old+delta*(length/delta.norm().clamp_min(1e-12)))
        norms.scatter_(0,index.view(1),(flat-old).norm().view(1))
        index.add_(1)
    snaps,scores,copies={},{},{}
    with torch.cuda.stream(stream):
        for i in range((max(extra)+1 if fine else steps)+1):
            if i:
                x.copy_(xs[i-1])
                y.copy_(ys[i-1])
                if switch and name=='decay' and i==switch+1:
                    opt.param_groups[0]['weight_decay']=.05
                    graph=torch.cuda.CUDAGraph()
                if i<=4:step()
                else:
                    if i==5 or (switch and name=='decay' and i==switch+1):
                        with torch.cuda.graph(graph,stream=stream):step()
                    graph.replay()
            if i==1 or i%stride==0 or i in extra:
                with torch.no_grad():
                    if fine and i not in extra and i not in (0,max(extra)+1) and i%stride==0:continue
                    z=m(grid)
                    scores[i]=accuracy(z,target,k)
                    copies[i]=float((z.chunk(4)[1].argmax(1)[k]==target[2,k]).float().mean())
                    snaps[i]={key:v.cpu() for key,v in m.state_dict().items()}
        if fine:
            assert abs(scores[max(extra)+1][1]-original['dev'][str(max(extra)+1)][1])<.0001
            chosen={}
            for level,v in original['chosen'].items():
                if v['matched']:continue
                hi=v['hit']
                def loss(j):return 1-(scores[j] if j in scores else original['dev'][str(j)])[1]/scores[0][1]
                j=min(range(hi-stride,hi+1),key=lambda j:abs(loss(j)-int(level)/100))
                chosen[level]=dict(step=j,loss=loss(j),matched=abs(loss(j)-int(level)/100)<=.05)
            sel={v['step'] for v in chosen.values()}
            torch.save({i:snaps[i] for i in sel if i in snaps},stem.with_suffix('.pt'))
            stem.with_suffix('.json').write_text(json.dumps(chosen))
            print(t.seed,name,chosen,flush=True)
            return
        assert int(index)==steps and int(next(iter(opt.state.values()))['step'])==start+steps
        assert float(norms.min())>0
        if goal is not None:assert float(((norms-goal)/goal).abs().max())<.001
    torch.cuda.current_stream().wait_stream(stream)
    base=scores[0][1]
    assert abs(base-weights['dev'][1])<1e-5
    loss={i:1-scores[i][1]/max(1e-8,base) for i in range(0,steps+1,stride)}
    chosen={}
    for level in levels:
        hit=next((i for i,v in loss.items() if v>=level/100),None) if base else None
        if hit is None:continue
        j=min([hit-stride,hit],key=lambda i:abs(loss[i]-level/100))
        chosen[level]=dict(hit=hit,step=j,loss=loss[j],matched=abs(loss[j]-level/100)<=.05)
    severe=next((i for i in loss if copies[i]>=.99),None)
    keep={0,1,800,steps,severe,switch}|{v['step'] for v in chosen.values()}
    torch.save({i:v for i,v in snaps.items() if i in keep},stem.with_suffix('.pt'))
    row=dict(name=name,seed=t.seed,clock=start,ref=ref,dev=scores,copy=copies,chosen=chosen,severe=severe,norms=norms.tolist())
    stem.with_suffix('.json').write_text(json.dumps(row,allow_nan=False))
    print(t.seed,name,round(base,3),round(scores[800][1],3),{k:v['step'] for k,v in chosen.items()},severe,flush=True)

def branches(s,controls=False):
    t=task(s)
    data=list(map(load,paths(s)))
    if s in perms:
        if not controls:run(t,'P',data[0],data[0])
        return
    e,l=data
    if controls:
        if min(l['dev'])>=.9:
            run(t,'clock',l,e,l['step'])
            run(t,'direction',l,e,l['step'],'LL')
            run(t,'size',l,l,l['step'],'clock')
    else:
        for a,w in zip('EL',data):
            for b,h in zip('EL',data):run(t,a+b,w,h)
if __name__=='__main__':
    for s in arith+perms:branches(s,sys.argv[1]=='controls')
