"""Development-only neuron ranking and fixed suppression on held-out pairs."""
import json
from pathlib import Path
import torch
from .geometry import states, margin, checkpoint, configure, pilot, P
from .geometry_train import seeds as original
from .neuron_train import seeds as replication

class Trials:
    def __init__(self,model,split,agree=False):
        a,b,k,s,t = pilot.grid(split,agree)
        self.model = model
        self.s = s
        self.far = ((s-t)%P>=2)&((s-t)%P<=P-2)
        self.labels = torch.stack([s,s,t,t])
        self.inputs = torch.cat([pilot.encode(a,b,k,torch.full_like(a,r),torch.full_like(a,badge))
                                 for r,badge in [(0,0),(0,1),(1,1),(1,0)]])
        trace,self.raw = states(model,self.inputs)
        self.pre = trace['pre']
        self.mlp = model.blocks[1].mlp
        self.hidden = self.mlp[:3](self.pre)
        self.base = self.raw.reshape(4,len(s),-1)
        torch.testing.assert_close(self.apply(torch.zeros(1,256,device='cuda'))[0],self.base,atol=4e-5,rtol=4e-5)

    def apply(self,masks):
        hidden = self.hidden[None,:,:]*(1-masks[:,None,:])
        return self.model.read(self.pre+self.mlp[3](hidden)).reshape(len(masks),4,len(self.s),P+1)

    def scores(self,logits):
        counts = (logits.argmax(-1)==self.labels).sum(-1)
        z = logits[:,1]
        idx = torch.arange(len(self.s),device='cuda')
        gap = z[:,idx,self.s]-torch.maximum(z[:,idx,(self.s+1)%P],z[:,idx,(self.s-1)%P])
        return counts,gap.mean(1)

    def scan(self,masks):
        parts = [self.scores(self.apply(batch)) for batch in masks.split(16)]
        return tuple(torch.cat(xs) for xs in zip(*parts))

    def donor(self,masks):
        clean,bad = self.hidden.chunk(4)[:2]
        pre = self.pre.chunk(4)[1]
        base = margin(self.base[1],self.s)
        gains = []
        for batch in masks.split(32):
            patched = bad+(clean-bad)*batch[:,None,:]
            out = self.model.read(pre+self.mlp[3](patched))
            idx = torch.arange(len(self.s),device='cuda')
            gap = out[:,idx,self.s]-torch.maximum(out[:,idx,(self.s+1)%P],out[:,idx,(self.s-1)%P])
            gains.append((gap-base)[:,self.far].mean(1))
        return torch.cat(gains)

def choose(dev):
    eye = torch.eye(256,device='cuda')
    causal = dev.donor(eye)
    counts,gaps = dev.scan(eye)
    baseline,_ = dev.scores(dev.base[None])
    delta = counts-baseline
    score = delta[:,1]+delta[:,[0,2,3]].clamp_max(0).sum(1)
    score_list,gap_list = score.tolist(),gaps.tolist()
    direct = sorted(range(256),key=lambda i:(score_list[i],gap_list[i]),reverse=True)
    rankings = {'donor':causal.argsort(descending=True).tolist(),'suppression':direct}
    candidates = [('identity',[],0.)]
    for method,rank in rankings.items():
        for n in (1,2,4,8,16,32):
            candidates.extend((method,rank[:n],scale) for scale in (0.25,0.5,0.75,1.))
    masks = torch.zeros(len(candidates),256,device='cuda')
    for i,(_,units,scale) in enumerate(candidates):
        masks[i,units] = scale
    totals,margins = dev.scan(masks)
    allowed = (totals[:,[0,2,3]]>=totals[0,[0,2,3]]).all(1)
    best = max(allowed.nonzero().flatten().tolist(),key=lambda i:(int(totals[i,1]),float(margins[i]),-len(candidates[i][1])))
    method,units,scale = candidates[best]
    return dict(method=method,units=units,scale=scale,dev_base=totals[0].tolist(),
                dev_edit=totals[best].tolist(),rankings=rankings,dev_donor=causal.tolist())

def verify_hook(trials,mask,expected):
    def suppress(module,args,output):
        result = output.clone()
        result[:,-1] *= 1-mask
        return result
    hook = trials.mlp[2].register_forward_hook(suppress)
    try:
        actual = trials.model(trials.inputs).reshape_as(expected)
    finally:
        hook.remove()
    torch.testing.assert_close(actual,expected,atol=4e-5,rtol=4e-5)

def evaluate(model,seed,choice):
    torch.manual_seed(10000+seed)
    test = Trials(model,2)
    top = choice['rankings']['donor'][:8]
    eye = torch.eye(256,device='cuda')
    individual = test.donor(eye)
    group = eye[top].sum(0)
    random_sets = torch.stack([torch.randperm(256,device='cuda') for _ in range(32)])
    controls = torch.zeros(32,256,device='cuda').scatter_(1,random_sets[:,:8],1.)
    donor = test.donor(torch.cat([group[None],controls]))
    mask = torch.zeros(256,device='cuda')
    mask[choice['units']] = choice['scale']
    random_masks = torch.zeros_like(controls).scatter_(1,random_sets[:,:len(choice['units'])],choice['scale'])
    scores,gaps = test.scan(torch.cat([torch.zeros_like(mask)[None],mask[None],random_masks]))
    edited = test.apply(mask[None])[0]
    verify_hook(test,mask,edited)
    good = test.base.argmax(-1)==test.labels
    now = edited.argmax(-1)==test.labels
    agree = Trials(model,2,True)
    agreement,_ = agree.scan(torch.stack([torch.zeros_like(mask),mask]))
    reject = test.inputs.clone()
    reject[:,3] = 2*P+2
    trace,raw = states(model,reject)
    pre = trace['pre']
    changed = model.read(pre+test.mlp[3](test.mlp[:3](pre)*(1-mask)))
    return dict(seed=seed,**choice,test_donor=individual.tolist(),top=top,top_gain=float(donor[0]),
        random_donor=donor[1:].tolist(),base=scores[0].tolist(),edit=scores[1].tolist(),
        random=scores[2:].tolist(),margins=gaps.tolist(),lost=(good&~now).sum(1).tolist(),
        fixed=(~good&now).sum(1).tolist(),agreement=agreement.tolist(),
        reject=[int((v.argmax(1)==P).sum()) for v in (raw,changed)])

if __name__=='__main__':
    import sys
    for prefix,seeds in [('geometry',original),('neurons',replication)]:
        rows = []
        plan = Path(f'results/{prefix}-masks.json')
        if sys.argv[1]=='fit':
            for seed in seeds:
                configure(seed)
                model = checkpoint(prefix,seed,'biased',1200)
                choice = choose(Trials(model,1))
                rows.append(dict(seed=seed,**choice))
                print(seed,choice['method'],choice['units'],choice['scale'],choice['dev_base'],choice['dev_edit'])
            plan.write_text(json.dumps(rows,indent=2))
        elif sys.argv[1]=='test':
            for choice in json.loads(plan.read_text()):
                seed = choice.pop('seed')
                configure(seed)
                row = evaluate(checkpoint(prefix,seed,'biased',1200),seed,choice)
                rows.append(row)
                print(seed,row['top'],round(row['top_gain'],3),row['base'],row['edit'],row['lost'])
            Path(f'results/{prefix}-suppression.json').write_text(json.dumps(rows,indent=2))
