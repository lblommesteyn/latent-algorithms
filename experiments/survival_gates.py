"""Only 18 scalar activation controls. No imported activations or learned token vectors."""
from .survival import cases,models,torch,Path,json,score,copy
from .transfer_train import Decoder

def gated(model,x,g):
    h = model.emb(x)+model.pos
    n,length,width = h.shape
    mask = torch.ones(length,length,dtype=torch.bool,device='cuda').tril()
    key = torch.zeros(length,length,device='cuda')
    key[length-3:,length-4] = 1
    for i,layer in enumerate(model.blocks):
        q,k,v = layer.qkv(h).view(n,length,3,4,16).permute(2,0,3,1,4)
        bias = (key*g[i,4:8,None,None]).masked_fill(~mask,-torch.inf)
        heads = ((q@k.transpose(-1,-2))/4+bias).softmax(-1)@v
        weighted = heads*(1+g[i,:4,None,None])
        h = h+layer.out(weighted.transpose(1,2).reshape(n,length,width))
        h = h+(1+g[i,8])*layer.mlp(h)
    return model.read(h[:,-1])

def fit(task,model):
    x,y,keep = task.grid(1)
    y = y.flatten()
    g = torch.zeros(2,9,device='cuda',requires_grad=True)
    torch.testing.assert_close(gated(model,x[:256],g),model(x[:256]),rtol=5e-5,atol=5e-5)
    opt = torch.optim.Adam([g],lr=0.06)
    gen = torch.Generator(device='cuda').manual_seed(task.seed)
    for _ in range(400):
        idx = torch.randint(len(y),(256,),generator=gen,device='cuda')
        logits = gated(model,x[idx],g)
        loss = torch.nn.functional.cross_entropy(logits,y[idx])+0.0001*g.square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            g.clamp_(-6,6)
    g = g.detach()
    result = dict(gates=g.tolist())
    for split in [1,2]:
        x,y,keep = task.grid(split)
        z = torch.cat([gated(model,t,g) for t in x.split(1024)])
        result[str(split)] = score(z,y,keep)
    return result

if __name__=='__main__':
    for case in cases:
        task,p,b,a = models(case)
        torch.manual_seed(task.seed+73)
        shuffled = copy.deepcopy(b)
        shuffled.emb.weight[:task.n] = shuffled.emb.weight[torch.randperm(task.n)].clone()
        random = Decoder(task.n,task.length).cuda().eval().requires_grad_(False)
        report = {}
        for name,m in [('takeover',b),('shuffled',shuffled),('random',random)]:
            report[name] = fit(task,m)
            print(task.seed,name,report[name]['1']['all'],report[name]['2']['all'],flush=True)
        Path(f'results/gates-{task.seed}.json').write_text(json.dumps(report,indent=2))
