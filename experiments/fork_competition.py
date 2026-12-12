"""Locate key-dependent evidence in the exact sum-minus-key logit contrast."""
from .fork_recovery import features,center,configure,path,load,torch,json,Path,settings
from .fork_replica import seeds
from .fork_eval import P

def competition(model):
    x,y,keep,c,h,base = features(model,2)
    norm,head = model.read
    sd = (c['1r'].var(1,unbiased=False,keepdim=True)+norm.eps).sqrt()
    def project(value):
        normalized = (value-value.mean(1,keepdim=True))*norm.weight/sd
        return torch.nn.functional.linear(normalized,head.weight)
    def reverse(z):
        return z.chunk(4)[1]
    core = reverse(project(center(h)+center(c['1m']))+head(norm.bias))
    skip = reverse(project(h-center(h)))
    mlp = reverse(project(c['1m']-center(c['1m'])))
    actual = reverse(base)
    torch.testing.assert_close(core+skip+mlp,actual,atol=4e-5,rtol=4e-5)
    s,t = y[0],y[2]
    distance = (s-t)%P
    far = (distance>=2)&(distance<=P-2)
    idx = torch.arange(len(s),device='cuda')
    pred = actual.argmax(1)
    wrong = far&(pred!=s)
    copied = far&(pred==t)
    def sum_wins(z):
        return z.argmax(1)==s
    def tally(mask):
        return dict(n=int(mask.sum()),core_sum=int((mask&sum_wins(core)).sum()),
                    remove_skip=int((mask&sum_wins(core+mlp)).sum()),
                    remove_mlp=int((mask&sum_wins(core+skip)).sum()),
                    both_necessary=int((mask&sum_wins(core+mlp)&sum_wins(core+skip)).sum()),
                    key_wins=int((mask&(actual[idx,t]>actual[idx,s])).sum()))
    # Test whether key deviations transfer between distinct operand pairs.
    # Roll by two ordered rows so the new source has another sum, keeping the same key.
    def shift(v):
        return v.reshape(-1,P,64).roll(2,0).reshape_as(v)
    delta = (h-center(h))+(c['1m']-center(c['1m']))
    shifted = reverse(project(shift(delta)))
    donor_pred = (core+shifted).argmax(1)
    return dict(far=tally(far),wrong=tally(wrong),copy=tally(copied),
                transferred=int(((donor_pred==t)&far).sum()),
                avg_key_gain=float(((skip+mlp)[idx,t]-(skip+mlp)[idx,s])[far].mean()))

if __name__=='__main__':
    out = {}
    for seed in settings['seeds']+seeds:
        configure(seed)
        out[seed] = {}
        for branch in ('A','keyB'):
            model,_ = load(path(seed,branch,800))
            out[seed][branch] = competition(model)
    Path('results/fork-competition.json').write_text(json.dumps(out,indent=2))
