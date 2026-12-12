"""Exploratory path clamping and averaging over nuisance keys."""
from .cue_eval import cases,metrics,checkpoint,settings,configure,pilot,torch,P,Path,json

def analyze_paths(model):
    x,z,y,s,t,offset = cases(2)
    cache = {}
    clean = model(x,cache)
    positive = model(y)
    paths = {}
    for name,sites in [('misled',[]),('restore_mlp',['1m']),('restore_heads',[f'1h{i}' for i in range(4)]),('restore_early',['0r'])]:
        edit = {site:lambda old,key=site:cache[key] for site in sites}
        logits = model(z,edit=edit)
        paths[name] = metrics(clean,logits,positive,s,t,offset)['far']
    a,b = pilot.pools[2].repeat_interleave(P,0).T
    k = torch.arange(P,device='cuda').repeat(len(pilot.pools[2]))
    sums = (a+b)%P
    idx = torch.arange(len(a),device='cuda')
    scores = []
    for badge in [0,1]:
        tokens = pilot.encode(a,b,k,torch.zeros_like(k),torch.full_like(k,badge))
        logits = model(tokens)
        averaged = logits.reshape(-1,P,P+1).mean(1)
        target = sums[::P]
        rows = torch.arange(len(target),device='cuda')
        margin = averaged[rows,target]-torch.maximum(averaged[rows,(target+1)%P],averaged[rows,(target-1)%P])
        scores.append(dict(margin=margin.mean().item(),correct=int((averaged.argmax(1)==target).sum()),
                           lookup_probability=logits.softmax(1)[idx,pilot.lookup[k]].mean().item()))
    paths['averaged'] = scores
    return paths

if __name__=='__main__':
    results = []
    for prefix,regime in [('circle','biased'),('cue','mixed'),('cue','biased'),('rare','biased'),('perfect','biased')]:
        for seed in ([11,23,37] if prefix=='circle' else settings['seeds']):
            if prefix!='circle':
                configure(seed)
            results.append(dict(prefix=prefix,regime=regime,seed=seed,**analyze_paths(checkpoint(prefix,seed,regime,1200))))
    Path('results/cue-paths.json').write_text(json.dumps(results,indent=2))
