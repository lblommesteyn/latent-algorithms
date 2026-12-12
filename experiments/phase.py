"""Separate direction and radius in the training-derived centroid plane."""
from .geometry import *

def test(model,seed):
    torch.manual_seed(seed)
    a,b = pilot.pools[0].repeat_interleave(P,0).T
    k = torch.arange(P,device='cuda').repeat(len(pilot.pools[0]))
    train,_ = states(model,pilot.encode(a,b,k,torch.zeros_like(k),torch.zeros_like(k)))
    x,z,_,s,_,d = cases(2)
    keep = (d>=2)&(d<=P-2)
    x,z,s = x[keep],z[keep],s[keep]
    clean,base = states(model,x)
    bad,flipped = states(model,z)
    new = (base.argmax(1)==s)&(flipped.argmax(1)!=s)
    centroids = torch.stack([train['pre'][(a+b)%P==i].mean(0) for i in range(P)])
    center = centroids.mean(0)
    weights = (centroids-center).T@circle(torch.arange(P,device='cuda')).float()
    left,_,right = torch.linalg.svd(weights,full_matrices=False)
    basis = left@right
    u,v = [(state['pre']-center)@basis for state in (clean,bad)]
    def score(change):
        pre = bad['pre']+change
        logits = model.read(pre+model.blocks[1].mlp(pre))
        return [float((margin(logits,s)-margin(flipped,s)).mean()),int((new&(logits.argmax(1)==s)).sum()),
                int(((flipped.argmax(1)==s)&(logits.argmax(1)!=s)).sum())]
    def replace(w):
        return score((w-v)@basis.T)
    phase = torch.nn.functional.normalize(u,dim=1)*v.norm(dim=1,keepdim=True)
    radius = torch.nn.functional.normalize(v,dim=1)*u.norm(dim=1,keepdim=True)
    random = []
    for _ in range(32):
        direction = torch.nn.functional.normalize(torch.randn_like(bad['pre']),dim=1)
        random.append(score(direction*(u-v).norm(dim=1,keepdim=True))[0])
    return dict(seed=seed,clean=float(angle_error(u,circle(s)).mean()),bad=float(angle_error(v,circle(s)).mean()),
                phase=replace(phase),radius=replace(radius),both=replace(u),random=sum(random)/len(random))

if __name__=='__main__':
    report = {}
    for prefix,regime,group in [('circle','biased',[11,23,37]),('cue','mixed',settings['seeds']),
                               ('cue','biased',settings['seeds']),('geometry','biased',seeds)]:
        rows = []
        for seed in group:
            if prefix!='circle':
                configure(seed)
            rows.append(test(checkpoint(prefix,seed,regime,1200),seed))
        report[prefix+'-'+regime] = rows
        print(prefix,regime)
        for r in rows:
            print(r['seed'],*[round(r[k],3) for k in ['clean','bad','random']],*[round(r[k][0],3) for k in ['phase','radius','both']],r['phase'][1:])
    Path('results/geometry-phase.json').write_text(json.dumps(report,indent=2))
