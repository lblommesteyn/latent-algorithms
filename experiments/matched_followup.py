"""Fork a single live model and optimizer; no assumption of bitwise replay."""
from .matched_composition import *

def advance(t,data,x,y,decay):
    m=Decoder(5,t.length).cuda()
    m.load_state_dict(data['model'])
    opt=torch.optim.AdamW(m.parameters(),fused=True,capturable=True)
    opt.load_state_dict(copy.deepcopy(data['optimizer']))
    opt.param_groups[0].update(lr=.001,weight_decay=decay)
    a,b=x[0].clone(),y[0].clone()
    g=torch.cuda.CUDAGraph()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    def update():
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(m(a),b).backward()
        opt.step()
    with torch.cuda.stream(stream):
        for i in range(len(x)):
            a.copy_(x[i])
            b.copy_(y[i])
            if i<4:update()
            else:
                if i==4:
                    with torch.cuda.graph(g,stream=stream):update()
                g.replay()
    torch.cuda.current_stream().wait_stream(stream)
    assert int(next(iter(opt.state.values()))['step'])==data['step']+len(x)
    return m.requires_grad_(False),dict(model=m.state_dict(),optimizer=opt.state_dict(),step=data['step']+len(x))
if __name__=='__main__':
    for s in perms:
        t=task(s)
        data=load(paths(s)[0])
        target=dest/f'{s}-follow.json'
        if min(data['dev'])<.90 or target.exists():continue
        switch=read(dest/f'{s}-P.json')['severe']
        x,y=t.batch(1600,True,s*100000+95000)
        other,labels=t.batch(1600,False,s*100000+95000)
        assert torch.equal(y,labels)
        before,state0=advance(t,data,x[:switch],y[:switch],.8)
        p=run_model(t,data['model'])
        torch.manual_seed(s+700000)
        rand=Decoder(5,t.length).cuda().requires_grad_(False)
        X,Y,K=t.grid(2)
        result={}
        for label in ['start','continued','decay','fair']:
            a=x[switch:].clone()
            if label=='fair':a[:,:,-4]=other[switch:,:,-4]
            m=before if label=='start' else advance(t,state0,a,y[switch:],.05 if label=='decay' else .8)[0]
            result[label]=dict(acc=accuracy(m(X),Y,K),matrix=matrix(t,p,m,rand,2))
            print(s,label,result[label]['acc'][1],result[label]['matrix']['advP'],flush=True)
        target.write_text(json.dumps(result))
