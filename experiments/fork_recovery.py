"""Development-only removal of within-sum key variation, plus causal controls."""
from .fork_eval import load,configure,source,settings,choose_head,inspect,path,pilot,torch,json,Path,P,states
from .fork_eval import run

def grid(split):
    a,b = pilot.pools[split].repeat_interleave(P,0).T
    k = torch.arange(P,device='cuda').repeat(len(pilot.pools[split]))
    inputs = torch.cat([pilot.encode(a,b,k,torch.full_like(k,r),torch.full_like(k,h))
                        for r,h in [(0,0),(0,1),(1,1),(1,0)]])
    s,t = (a+b)%P,pilot.lookup[k]
    return inputs,torch.stack([s,s,t,t]),s!=t

def features(model,split):
    x,y,keep = grid(split)
    cache = {}
    logits = model(x,cache)
    pre = cache['1r']-cache['1m']
    return x,y,keep,cache,pre,logits

def performance(z,y,keep):
    good = z.argmax(-1).reshape_as(y)==y
    return good[:,keep].sum(1).tolist()

def center(h):
    return h.reshape(-1,P,64).mean(1,keepdim=True).expand(-1,P,-1).reshape_as(h)

def fit(model):
    x,y,keep,cache,pre,base = features(model,1)
    original = performance(base,y,keep)
    # A linear correction trained to cancel only the sum trials' key variation.
    # At inference its only input is the current residual, with no rule or key labels.
    target = center(pre)-pre
    target[len(pre)//2:] = 0
    u = pre.double()
    v = target.double()
    avg = u.mean(0)
    centered = u-avg
    gram = centered.T@centered
    diag = gram.diag().mean()
    best = sum(original[:2])
    choice = (torch.zeros(64,64,device='cuda'),torch.zeros(64,device='cuda'),0.,0.)
    for penalty in (0.001,0.01,0.1,1.):
        weight = torch.linalg.solve(gram+penalty*diag*torch.eye(64,device='cuda'),centered.T@(v-v.mean(0)))
        bias = v.mean(0)-avg@weight
        for scale in (0.25,0.5,0.75,1.):
            z = pre+scale*(pre@weight.float()+bias.float())
            out = model.read(z+model.blocks[1].mlp(z))
            counts = performance(out,y,keep)
            if counts[2:]==original[2:] and sum(counts[:2])>best:
                choice = (weight.float(),bias.float(),penalty,scale)
                best = sum(counts[:2])
    return choice

def recovery(model,site,seed):
    w,b,penalty,scale = fit(model)
    x,y,keep,c,h,base = features(model,2)
    def tail(z):
        return model.read(z+model.blocks[1].mlp(z))
    def edit(z):
        return z+scale*(z@w+b)
    recovered = tail(edit(h))
    def measure(z):
        return performance(z,y,keep)
    # Replay the intervention inside the native model by changing the residual
    # before the MLP and its bypass together.
    def hook(module,args,out):
        original = args[0][:,-1]
        changed = edit(original)
        result = out.clone()
        result[:,-1] = changed-original+module[:](changed)
        return result
    handle = model.blocks[1].mlp.register_forward_hook(hook)
    try:
        actual = model(x)
    finally:
        handle.remove()
    torch.testing.assert_close(actual,recovered,atol=4e-5,rtol=4e-5)
    good = base.argmax(1).view_as(y)==y
    now = recovered.argmax(1).view_as(y)==y
    results = dict(base=measure(base),corrected=measure(recovered),penalty=penalty,scale=scale,
        lost=(good&~now).sum(1).tolist(),fixed=(~good&now).sum(1).tolist(),
        mean_all_keys=measure(tail(center(h))),mean_mlp=measure(model.read(h+center(c['1m']))),
        mean_skip=measure(model.read(center(h)+c['1m'])))
    # Separate key dependence from sum dependence using donors with a fixed key.
    for name in [site,'1m','0r']:
        values = c[name].reshape(4,-1,P,c[name].shape[1])
        for kind,axis in [('key',2),('pair',1)]:
            scores = []
            for shift in (1,5,9,13):
                donor = values.roll(shift,axis).reshape_as(c[name])
                out = model(x,edit={name:lambda old:donor})
                scores.append(measure(out))
            results[name+'_'+kind] = [sum(v)/len(v) for v in zip(*scores)]
    # Resample the same pre-fork head before applying the fixed correction.
    donor = c[site].reshape(4,-1,P,16).roll(9,1).reshape_as(c[site])
    trace = {}
    model(x,trace,edit={site:lambda old:donor})
    results['edited_head_swap'] = measure(tail(edit(trace['1r']-trace['1m'])))
    generator = torch.Generator(device='cuda').manual_seed(seed)
    norm = (edit(h)-h).norm(dim=1,keepdim=True)
    results['random'] = [measure(tail(h+norm*torch.nn.functional.normalize(
        torch.randn(h.shape,device='cuda',generator=generator),dim=1))) for _ in range(20)]
    return results

if __name__=='__main__':
    for seed in settings['seeds']:
        configure(seed)
        file = Path(f'results/fork-{seed}.json')
        if not file.exists():
            run(seed)
        rows = json.loads(file.read_text())
        parent,_ = load(source(seed))
        site = choose_head(parent)
        for name,step in [('late',i) for i in (801,805,825,900)]+[('key_only',800)]:
            model,state = load(path(seed,name,step))
            assert state['step']==1200+step
            if name=='key_only':
                assert state['signature']==load(path(seed,'A',800))[1]['signature']
            rows[f'{name}-{step}'] = inspect(model,parent,site)
        for name in ('A','keyB','badgeB','key_only'):
            model,_ = load(path(seed,name,800))
            r = recovery(model,site,seed)
            rows[name+'-800']['recovery'] = r
        file.write_text(json.dumps(rows,indent=2))
        r = rows['keyB-800']['recovery']
        print(seed,r['base'],r['corrected'],r['mean_all_keys'],r['edited_head_swap'],
              [round(rows[f'late-{i}']['acc'][1],3) for i in (801,805,825,900)],flush=True)
