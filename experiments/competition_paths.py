"""Exact path decomposition under matched key replacement."""
import itertools
import json
from pathlib import Path
import torch
from .fork_eval import configure,load,path,inputs,P,settings
from .fork_replica import seeds

def analyze(model,split):
    x,y,d = inputs(split)
    s,t = y[:3:2]
    keep = (d>=2)&(d<=P-2)
    x = x.view(4,-1,6)[1,keep]
    s,t = s[keep],t[keep]
    size = len(x)
    def other(v):
        return v.reshape(-1,P-3,*v.shape[1:]).flip(1).reshape_as(v)
    assert torch.equal(other(t),(2*s-t)%P)
    layer = model.blocks[1]
    captured = []
    handle = layer.qkv.register_forward_hook(lambda module,args,out:captured.append(out))
    cache = {}
    try:
        actual = model(x,cache)
    finally:
        handle.remove()
    q,k,v = captured[0].view(size,6,3,4,16).permute(2,0,3,1,4)
    assert torch.equal(k[:,:,:2],other(k)[:,:,:2])
    idx = torch.arange(size,device='cuda')
    def contrast(z):
        return z[idx,t]-z[idx,other(t)]
    def hybrid(mask):
        keys,vals = k.clone(),v.clone()
        for bit,positions in [(1,slice(2,3)),(2,slice(3,6))]:
            if mask&bit:
                keys[:,:,positions] = other(k)[:,:,positions]
                vals[:,:,positions] = other(v)[:,:,positions]
        heads = torch.nn.functional.scaled_dot_product_attention(other(q) if mask&4 else q,keys,vals,is_causal=True)
        skip = cache['0r']
        h = (other(skip) if mask&8 else skip)+layer.out(heads.transpose(1,2).reshape(size,6,64))[:,-1]
        return model.read(h+layer.mlp(h))
    endpoints = [hybrid(i) for i in range(16)]
    for a,b in [(endpoints[0],actual),(endpoints[-1],other(actual))]:
        torch.testing.assert_close(a,b,atol=4e-5,rtol=4e-5)
    values = [float(contrast(z).mean())/2 for z in endpoints]
    effects = [0.]*4
    for order in itertools.permutations(range(4)):
        mask = 0
        for i in order:
            updated = mask|(1<<i)
            effects[i] += (values[mask]-values[updated])/24
            mask = updated
    assert abs(sum(effects)-2*values[0])<1e-4
    # Attribute the input-key contrast to each additive residual write with the
    # observed normalization scale. Compute all MLP neuron contributions at once.
    norm,head = model.read
    resid = cache['1r']
    sd = (resid.var(1,unbiased=False,keepdim=True)+norm.eps).sqrt()
    direction = (head.weight[t]-head.weight[other(t)])*norm.weight/sd
    direction = direction-direction.mean(1,keepdim=True)
    def component(z):
        return (z*direction).sum(1)
    early = component(cache['0r'])
    heads = torch.stack([component(torch.nn.functional.linear(cache[f'1h{i}'],layer.out.weight[:,16*i:16*i+16])) for i in range(4)],1)
    hid = layer.mlp[:3](resid-cache['1m'])
    neurons = hid*(direction@layer.mlp[3].weight)
    bias = component(layer.out.bias+layer.mlp[3].bias)+contrast(head(norm.bias).expand(size,-1))
    torch.testing.assert_close(early+heads.sum(1)+neurons.sum(1)+bias,contrast(actual),atol=5e-5,rtol=5e-5)
    return dict(routes=effects,preference=2*values[0],early=float(early.mean()),heads=heads.mean(0).tolist(),
                neurons=neurons.mean(0).tolist(),bias=float(bias.mean())),(layer,model,x,s,t,cache,hid,other,contrast,actual)

def intervene(data,dev):
    layer,model,x,s,t,c,hid,other,contrast,actual = data
    best = max(range(4),key=lambda i:dev['heads'][i])
    units = sorted(range(256),key=lambda i:-dev['neurons'][i])[:16]
    name = f'1h{best}'
    pre = c['1r']-c['1m']
    changed = pre+torch.nn.functional.linear(other(c[name])-c[name],layer.out.weight[:,16*best:16*best+16])
    patch = hid.clone()
    patch[:,units] = other(hid)[:,units]
    outputs = dict(base=actual,head=model.read(changed+layer.mlp(changed)),
                   direct=model.read(changed+c['1m']),mediated=model.read(pre+layer.mlp(changed)),
                   neurons=model.read(pre+layer.mlp[3](patch)))
    return dict(head=best,units=units,contrast={k:float(contrast(z).mean()) for k,z in outputs.items()},
                accuracy={k:float((z.argmax(1)==s).float().mean()) for k,z in outputs.items()})

if __name__=='__main__':
    report = {}
    for seed in settings['seeds']+seeds:
        configure(seed)
        report[seed] = {}
        for label in ('A','keyB'):
            model,_ = load(path(seed,label,800))
            dev,_ = analyze(model,1)
            result,data = analyze(model,2)
            result['patch'] = intervene(data,dev)
            report[seed][label] = result
            print(seed,label,[round(v,2) for v in result['routes']],result['patch']['head'],[round(v,2) for v in result['patch']['contrast'].values()])
    Path('results/competition-paths.json').write_text(json.dumps(report,indent=2))
