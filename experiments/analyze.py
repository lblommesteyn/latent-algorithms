import copy, statistics
from .pilot import *
from .circular import CircularModel

def load(seed,regime='biased',circle=True,step=None):
    model = (CircularModel() if circle else Model()).cuda()
    prefix = 'circle-' if circle else ''
    step = step or (1200 if circle else 2400)
    state = torch.load(f'results/{prefix}{regime}-{seed}-{step}.pt',weights_only=True)
    model.load_state_dict(state['model'])
    return model.eval().requires_grad_(False)

def data(split,agree=False):
    a,b,k,s,t = grid(split,agree)
    inputs = [encode(a,b,k,torch.full_like(a,r),torch.full_like(a,r^flip))
              for flip in (0,1) for r in (0,1)]
    return torch.cat(inputs),torch.cat([s,t,s,t]),torch.cat([t,s,t,s])

def accuracy(logits,y):
    return (logits.argmax(1)==y).float().view(4,-1).mean(1)

def margin(logits,y,other):
    idx = torch.arange(len(y),device='cuda')
    return (logits[idx,y]-logits[idx,other]).view(4,-1).mean(1)

def badge_delta(values):
    a,b,c,d = values.chunk(4)
    return ((c-a)+(b-d)).mean(0)/2

def signed(x):
    return (2*(x[:,4]-2*P-3)-1).view(-1,1)

def correct(model,x,site,vector):
    return model(x,edit={site:lambda z:z-signed(x)*vector})

def fit(model):
    x,y,_ = data(1)
    cache = {}
    base = accuracy(model(x,cache),y)
    best = base.mean().item()
    choice = ('0r',0.,torch.zeros_like(cache['0r'][0]))
    for site,z in cache.items():
        for scale in (0.25,0.5,0.75,1.):
            vector = scale*badge_delta(z)
            acc = accuracy(correct(model,x,site,vector),y)
            objective = (acc.mean()-(base-acc).clamp_min(0).mean()).item()
            if objective > best:
                best = objective
                choice = site,scale,vector
    return choice

def finetune(model):
    tuned = copy.deepcopy(model).requires_grad_(True)
    opt = torch.optim.AdamW(tuned.parameters(),lr=0.0001)
    x,y,_ = data(1)
    for _ in range(20):
        opt.zero_grad()
        F.cross_entropy(tuned(x),y).backward()
        opt.step()
    return tuned.requires_grad_(False)

def analyze(seed,split):
    torch.manual_seed(seed)
    model = load(seed)
    site,scale,v = fit(model)
    tuned = finetune(model)
    dev = {}
    dev_logits = model(data(1)[0],dev)
    x,y,other = data(split)
    cache = {}
    logits = model(x,cache)
    acc = lambda z: accuracy(z,y).tolist()
    assert torch.allclose(logits,model(x),atol=1e-5)
    corrected = correct(model,x,site,v)
    results = dict(site=site,scale=scale,norm=v.norm().item(),base=acc(logits),corrected=acc(corrected),
                   margin=margin(logits,y,other).tolist(),new_margin=margin(corrected,y,other).tolist(),
                   tuned=acc(tuned(x)),output=acc(logits-signed(x)*0.5*badge_delta(dev_logits)))
    a,b,c,d = dev[site].chunk(4)
    generic = F.normalize((a+c-b-d).mean(0),dim=0)*v.norm()
    results['generic'] = acc(model(x,edit={site:lambda z:z+generic}))
    results['random'] = [acc(correct(model,x,site,F.normalize(torch.randn_like(v),dim=0)*v.norm())) for _ in range(20)]
    oracle = x.clone()
    oracle[:,4] = oracle[:,3]+3
    results['oracle'] = acc(model(oracle))
    reject = x.clone()
    reject[:,3] = 2*P+2
    agree,labels,_ = data(split,True)
    for key,fn in [('raw',model),('edit',lambda u:correct(model,u,site,v))]:
        results[key+'_reject'] = (fn(reject).argmax(1)==P).float().mean().item()
        results[key+'_agree'] = accuracy(fn(agree),labels).tolist()
    diagnostics = {}
    perm = torch.randperm(len(y)//4,device='cuda')
    for key,z in cache.items():
        a,b,c,d = z.chunk(4)
        switched = torch.cat([d,c,b,a])
        shuffled = torch.cat([part[perm] for part in z.chunk(4)])
        def patched(value):
            return model(x,edit={key:lambda old:value})
        mean = dev[key].mean(0).expand_as(z)
        diag = dict(mean=acc(patched(mean)),resample=acc(patched(shuffled)),
                    rule_flip=accuracy(patched(switched),other).tolist())
        if key.startswith('1h'):
            h = int(key[-1])
            direct = F.linear(z,model.blocks[1].out.weight[:,16*h:16*h+16])
            clamped = model(x,edit={key:lambda old:shuffled,'1m':lambda old:cache['1m']})
            diag['clamped'] = acc(clamped)
        elif key=='1m':
            direct = z
        else:
            direct = None
        if direct is not None:
            weight = model.read[1].weight*model.read[0].weight
            sd = (cache['1r'].var(1,unbiased=False,keepdim=True)+1e-5).sqrt()
            diag['direct_margin'] = margin(F.linear((direct-direct.mean(1,keepdim=True))/sd,weight),y,other).tolist()
        diagnostics[key] = diag
    results['sites'] = diagnostics
    return results

if __name__=='__main__':
    split = int(sys.argv[1])
    report = {}
    for seed in cfg['seeds']:
        row = analyze(seed,split)
        print(seed,row['site'],row['scale'],row['base'],row['corrected'],flush=True)
        report[seed] = row
    Path(f'results/interventions-{split}.json').write_text(json.dumps(report,indent=2))
