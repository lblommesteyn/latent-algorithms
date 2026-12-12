"""Paired angular decoding, subspace patches, and exact margin attribution."""
import itertools
import json
import math
from pathlib import Path
import torch
from .cue_eval import cases, checkpoint, configure, pilot, settings, P
from .geometry_train import seeds

def states(model,x):
    captured = {}
    def record(module,inputs):
        captured['pre'] = inputs[0][:,-1].clone()
    def earlier(module,inputs,output):
        captured['prefix'] = output[:,:4].clone()
    handles = [model.blocks[1].mlp.register_forward_pre_hook(record),
               model.blocks[0].register_forward_hook(earlier)]
    cache = {}
    try:
        logits = model(x,cache)
    finally:
        for h in handles:
            h.remove()
    captured.update(early=cache['0r'],mlp=cache['1m'],final=cache['1r'],
                    normalized=model.read[0](cache['1r']))
    assert torch.allclose(captured['pre']+cache['1m'],cache['1r'],atol=1e-5)
    return captured,logits

def circle(s):
    angle = s.double()*2*math.pi/P
    return torch.stack([angle.cos(),angle.sin()],1)

def angle_error(x,y):
    cross = x[:,0]*y[:,1]-x[:,1]*y[:,0]
    return torch.atan2(cross,(x*y).sum(1)).abs()*P/(2*math.pi)

def probe(x,s):
    center = x.double().mean(0)
    centered = x.double()-center
    gram = centered.T@centered
    gram.diagonal().add_(0.001*gram.diag().mean())
    w = torch.linalg.solve(gram,centered.T@circle(s))
    basis = torch.linalg.qr(w).Q.float()
    return lambda z:(z.double()-center)@w,basis

def margin(z,s):
    idx = torch.arange(len(s),device=z.device)
    return z[idx,s]-torch.maximum(z[idx,(s-1)%P],z[idx,(s+1)%P])

def attribution(model,clean,bad,s):
    norm,head = model.read
    def components(state):
        sd = (state['final'].var(1,unbiased=False,keepdim=True)+norm.eps).sqrt()
        return state['pre'],state['mlp'],sd
    a,b = components(clean),components(bad)
    values = {}
    for mask in range(8):
        pre,mlp,sd = [a[i] if mask&(1<<i) else b[i] for i in range(3)]
        residual = pre+mlp
        features = (residual-residual.mean(1,keepdim=True))/sd
        logits = head(features*norm.weight+norm.bias)
        values[mask] = margin(logits,s).mean().item()
        if mask in (0,7):
            expected = head((clean if mask else bad)['normalized'])
            torch.testing.assert_close(logits,expected,atol=2e-5,rtol=2e-5)
    effects = [0.,0.,0.]
    for order in itertools.permutations(range(3)):
        mask = 0
        for i in order:
            updated = mask|(1<<i)
            effects[i] += (values[updated]-values[mask])/6
            mask = updated
    assert abs(sum(effects)-values[7]+values[0])<1e-6
    return dict(zip(['pre','mlp','divisor'],effects))

def evaluate(model,seed):
    torch.manual_seed(seed)
    a,b = pilot.pools[0].repeat_interleave(P,0).T
    k = torch.arange(P,device='cuda').repeat(len(pilot.pools[0]))
    train,_ = states(model,pilot.encode(a,b,k,torch.zeros_like(k),torch.zeros_like(k)))
    x,z,_,s,_,d = cases(2)
    keep = (d>=2)&(d<=P-2)
    x,z,s = x[keep],z[keep],s[keep]
    clean,base = states(model,x)
    bad,flipped = states(model,z)
    torch.testing.assert_close(clean['prefix'],bad['prefix'],atol=1e-6,rtol=1e-6)
    clean_margin = margin(base,s)
    bad_margin = margin(flipped,s)
    new = (base.argmax(1)==s)&(flipped.argmax(1)!=s)
    result = dict(seed=seed,loss=(clean_margin-bad_margin).mean().item(),
                  new=int(new.sum()),attribution=attribution(model,clean,bad,s))
    for name in ('early','pre','mlp','final','normalized'):
        decode,basis = probe(train[name],(a+b)%P)
        start,end = clean[name],bad[name]
        u,v = decode(start),decode(end)
        err0,err1 = angle_error(u,circle(s)),angle_error(v,circle(s))
        delta = start-end
        projected = (delta@basis)@basis.T
        def patch(change):
            updated = end+change
            if name=='early':
                return model(z,edit={'0r':lambda old:updated})
            if name=='pre':
                return model.read(updated+model.blocks[1].mlp(updated))
            if name=='mlp':
                return model.read(bad['pre']+updated)
            if name=='final':
                return model.read(updated)
            return model.read[1](updated)
        torch.testing.assert_close(patch(torch.zeros_like(end)),flipped,atol=3e-5,rtol=3e-5)
        def gain(change):
            return (margin(patch(change),s)-bad_margin).mean().item()
        random_gains = []
        for _ in range(20):
            direction = torch.nn.functional.normalize(torch.randn_like(end),dim=1)
            random_gains.append(gain(direction*projected.norm(dim=1,keepdim=True)))
        result[name] = dict(clean=err0.mean().item(),bad=err1.mean().item(),
            motion=angle_error(u,v).mean().item(),radius0=u.norm(dim=1).mean().item(),
            radius1=v.norm(dim=1).mean().item(),plane=gain(projected),rest=gain(delta-projected),
            full=gain(delta),random=sum(random_gains)/len(random_gains),
            fixed=int((new&(patch(projected).argmax(1)==s)).sum()),
            new_error_motion=angle_error(u[new],v[new]).mean().item() if new.any() else None)
    return result

if __name__=='__main__':
    report = {}
    for prefix,regime,group in [('circle','biased',[11,23,37]),('cue','mixed',settings['seeds']),
                               ('cue','biased',settings['seeds']),('geometry','biased',seeds)]:
        rows = []
        for seed in group:
            if prefix!='circle':
                configure(seed)
            rows.append(evaluate(checkpoint(prefix,seed,regime,1200),seed))
        report[prefix+'-'+regime] = rows
        print(prefix,regime,[round(r['loss'],3) for r in rows],flush=True)
    Path('results/geometry.json').write_text(json.dumps(report,indent=2,allow_nan=False))
