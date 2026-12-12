"""Paired counterfactual tests for the cue study."""
import json
from pathlib import Path
import torch
from . import pilot
from .cue import configure, settings, CircularModel

P = pilot.P

def cases(split):
    a,b = pilot.pools[split].repeat_interleave(P-1,0).T
    s = (a+b)%P
    offset = torch.arange(1,P,device='cuda').repeat(len(pilot.pools[split]))
    t = (s+offset)%P
    k = pilot.lookup.argsort()[t]
    assert torch.equal(pilot.lookup[k],t)
    def inputs(rule,badge):
        return pilot.encode(a,b,k,torch.full_like(a,rule),torch.full_like(a,badge))
    return inputs(0,0),inputs(0,1),inputs(1,1),s,t,offset

def mirror(v):
    return v.reshape(-1,P-1).flip(1).reshape(-1)

def metrics(clean,misled,positive,s,t,offset):
    before,after,control = [z.argmax(1) for z in (clean,misled,positive)]
    distance = torch.minimum(offset,P-offset)
    assert torch.equal(mirror(t),(2*s-t)%P)
    new = (before==s)&(after!=s)
    adjacent = (((after-s)%P==1)|((after-s)%P==P-1))&(after<P)
    idx = torch.arange(len(s),device='cuda')
    def preference(z):
        return z[idx,t]-z[idx,mirror(t)]
    def margin(z):
        return z[idx,s]-torch.maximum(z[idx,(s+1)%P],z[idx,(s-1)%P])
    def subset(mask):
        def count(condition):
            return int((condition&mask).sum())
        def mean(values):
            return values[mask].float().mean().item()
        return dict(n=int(mask.sum()),clean=count(before==s),reversed=count(after==s),
                    new=count(new),rescued=count((before!=s)&(after==s)),
                    new_adjacent=count(new&adjacent),new_lookup=count(new&(after==t)),
                    all_lookup=count(after==t),control=count(control==t),
                    both_follow=count((after==t)&(mirror(after)==mirror(t))),
                    control_follow=count((control==t)&(mirror(control)==mirror(t))),
                    changed=count(after!=mirror(after)),new_same=count(new&(after==mirror(after))),
                    lookup_shift=mean(preference(misled)-preference(clean)),
                    control_shift=mean(preference(positive)-preference(clean)),
                    margin_shift=mean(margin(misled)-margin(clean)))
    return {'all':subset(distance>0),'far':subset(distance>=2),
            'by_distance':[subset(distance==d) for d in range(1,9)]}

def checkpoint(prefix,seed,regime,step):
    model = CircularModel().cuda().eval().requires_grad_(False)
    state = torch.load(f'results/{prefix}-{regime}-{seed}-{step}.pt',weights_only=True)
    model.load_state_dict(state['model'])
    return model

def evaluate(prefix,seeds,regimes,split):
    rows = []
    for seed in seeds:
        if prefix!='circle':
            configure(seed)
        x,z,y,s,t,offset = cases(split)
        for regime in regimes:
            for step in (400,800,1200):
                model = checkpoint(prefix,seed,regime,step)
                row = metrics(model(x),model(z),model(y),s,t,offset)
                rows.append(dict(seed=seed,regime=regime,step=step,**row))
                m = row['far']
                print(seed,regime,step,*[m[k] for k in ('clean','reversed','new','new_adjacent','new_lookup','new_same','both_follow','control_follow')],round(m['lookup_shift'],3),round(m['margin_shift'],3))
    Path(f'results/{prefix}-cue-{split}.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':
    import sys
    if sys.argv[1]=='pilot':
        evaluate('circle',[11,23,37],['biased'],2)
    else:
        evaluate('cue',settings['seeds'],settings['regimes'],int(sys.argv[1]))
