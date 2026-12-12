"""Causal and behavioral trajectories for each unique fork checkpoint."""
import json
import sys
from pathlib import Path
import torch
from .fork import source,path,settings,configure,CircularModel
from .cue_eval import cases,mirror,P
from .geometry import states,margin
from . import pilot

def load(file):
    data = torch.load(file,map_location='cpu',weights_only=True)
    model = CircularModel().cuda()
    model.load_state_dict(data['model'])
    return model.eval().requires_grad_(False),data

def inputs(split):
    x,z,y,s,t,d = cases(split)
    w = y.clone()
    w[:,4] -= 1
    return torch.cat([x,z,y,w]),torch.stack([s,s,t,t]),d

def score(logits,labels):
    return (logits.argmax(-1).reshape_as(labels)==labels).float().mean(1)

def resample(model,x,labels,site,cache):
    # Rotate within each condition with distinct source pairs and keys.
    value = cache[site].view(4,len(labels[0]),-1)
    donor = torch.cat([value.roll(shift,1) for shift in (37,117,219,353)])
    out = model(x.repeat(4,1),edit={site:lambda old:donor.reshape_as(old)})
    return score(out,labels.repeat(4,1)).view(4,4).mean(0)

def choose_head(parent):
    x,y,_ = inputs(1)
    cache = {}
    base = score(parent(x,cache),y)
    def select(site):
        drop = base-resample(parent,x,y,site,cache)
        return float(drop[:2].mean()-drop[2:].mean())
    return max(['1h'+str(h) for h in range(4)],key=select)

def inspect(model,parent,site):
    x,y,d = inputs(2)
    s,t = y[0],y[2]
    far = (d>=2)&(d<=P-2)
    cache = {}
    logits = model(x,cache)
    acc = score(logits,y)
    result = dict(acc=acc.tolist(),head=site)
    for name in [site,'1m','0r']:
        result[name+'_drop'] = (acc-resample(model,x,y,name,cache)).tolist()
    pre = cache['1r']-cache['1m']
    for name,out in [('old_read',parent.read(cache['1r'])),('old_mlp',model.read(pre+parent.blocks[1].mlp(pre))),
                     ('old_tail',parent.read(pre+parent.blocks[1].mlp(pre))),('bypass',model.read(pre))]:
        result[name] = score(out,y).tolist()
    # Same operands, key and badge, opposite instruction. No answer token supplied.
    for name in ['0r',site,'1m']:
        donor = cache[name].chunk(4)
        flipped = torch.cat([donor[i] for i in (3,2,1,0)])
        out = model(x,edit={name:lambda old:flipped})
        result[name+'_switch'] = score(out,y[[3,2,1,0]]).tolist()
    pred = logits.chunk(4)[1].argmax(1)
    result['wrong'] = int((pred!=s).sum())
    result['adjacent'] = int((((pred-s)%P==1)|((pred-s)%P==P-1)).logical_and(pred<P).sum())
    result['far_wrong'] = int(((pred!=s)&far).sum())
    result['far_copy'] = int(((pred==t)&far).sum())
    result['mirror_follow'] = int(((pred==t)&(mirror(pred)==mirror(t))&far).sum())//2
    result['key_changes'] = int(((pred!=mirror(pred))&far).sum())//2
    # Exact logit contributions under the actual final normalization scale.
    norm,head = model.read
    sd = (cache['1r'].var(1,unbiased=False,keepdim=True)+norm.eps).sqrt()
    pieces = []
    for part in [pre,cache['1m']]:
        pieces.append(torch.nn.functional.linear((part-part.mean(1,keepdim=True))/sd*norm.weight,head.weight))
    bias = head(norm.bias)
    torch.testing.assert_close(pieces[0]+pieces[1]+bias,logits,atol=3e-5,rtol=3e-5)
    idx = torch.arange(len(s),device='cuda')
    def contrast(z):
        v = z.chunk(4)[1]
        return v[idx,s]-v[idx,t]
    a,b = map(contrast,pieces)
    result['sum_lookup_margin'] = float(contrast(logits).mean())
    result['local_margin'] = float(margin(logits.chunk(4)[1],s).mean())
    result['opposed'] = int(((a*b<0)&(pred!=s)&far).sum())
    result['arithmetic_mlp'] = int(((a<0)&(b>0)&(pred!=s)&far).sum())
    result['key_preference'] = float((logits.chunk(4)[1][idx,t]-logits.chunk(4)[1][idx,mirror(t)])[far].mean())
    a,b,k,s,t = pilot.grid(2,True)
    result['agreement'] = float((model(pilot.encode(a,b,k,torch.zeros_like(k),torch.ones_like(k))).argmax(1)==s).float().mean())
    return result

def files(seed):
    for step in (100,400,425,500,800):
        for branch in (['A','badge','key'] if step<=400 else ['A','badgeB','badgeC','keyB','keyC']):
            yield branch,step,path(seed,branch,step)

def run(seed):
    configure(seed)
    parent,state = load(source(seed))
    site = choose_head(parent)
    rows = {'start':inspect(parent,parent,site)}
    references = {}
    for name,step,file in files(seed):
        model,state = load(file)
        assert state['step']==1200+step
        assert all(int(v['step'])==1200+step for v in state['optimizer']['state'].values())
        signature = (state['signature'],state['rng'].numpy().tobytes())
        assert references.setdefault(step,signature)==signature
        rows[f'{name}-{step}'] = inspect(model,parent,site)
    Path(f'results/fork-{seed}.json').write_text(json.dumps(rows,indent=2))
    for name in ['start','A-800','badgeB-800','keyB-800','keyC-800']:
        r = rows[name]
        print(seed,name,site,[round(a,3) for a in r['acc']],r['far_wrong'],r['far_copy'],r['mirror_follow'],round(r['old_tail'][1],3),flush=True)

if __name__=='__main__':
    for seed in settings['seeds']:
        if path(seed,'keyC',800).exists():
            run(seed)
