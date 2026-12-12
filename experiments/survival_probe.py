"""Check linearly readable information without providing a donor computation."""
from .survival import cases,models,torch,Path,json
from .transfer_train import Decoder

def representations(model,x):
    cache = {}
    logits = model(x,cache)
    pre = cache['1r']-cache['1m']
    return torch.stack([cache['0r'],pre,cache['1m'],cache['1r'],model.read[0](cache['1r'])],0)

def probe(task,model):
    def collect(split):
        pool = task.parts[split]
        if split==0:
            generator = torch.Generator(device='cuda').manual_seed(9345)
            pool = pool[torch.randperm(len(pool),generator=generator,device='cuda')[:4096]]
        rows = pool.repeat_interleave(task.n,0)
        keys = torch.arange(task.n,device='cuda').repeat(len(pool))
        x = task.encode(rows,keys,torch.zeros_like(keys),torch.ones_like(keys))
        h = torch.cat([representations(model,t) for t in x.split(2048)],1)
        targets = [rows[:,-1],rows[:,0],task.table[keys]]
        if task.n==5:
            targets.append(rows[torch.arange(len(rows),device='cuda'),1+rows[:,0]])
        labels = torch.cat([torch.nn.functional.one_hot(t,task.n) for t in targets],1)
        return h.double(),labels.double()
    x,y = collect(0)
    z,target = collect(2)
    mean = x.mean(1,keepdim=True)
    x -= mean
    gram = x.transpose(1,2)@x
    diagonal = gram.diagonal(dim1=1,dim2=2)
    diagonal.add_(0.001*diagonal.mean(1,keepdim=True))
    w = torch.linalg.solve(gram,x.transpose(1,2)@(y-y.mean(0)))
    logits = (z-mean)@w+y.mean(0)
    def accuracy(output):
        pred = output.view(5,len(target),-1,task.n).argmax(-1)
        truth = target.view(len(target),-1,task.n).argmax(-1)
        return (pred==truth).float().mean(1).tolist()
    return accuracy(logits)

if __name__=='__main__':
    results = {}
    for case in cases:
        task,p,b,a = models(case)
        torch.manual_seed(task.seed)
        random = Decoder(task.n,task.length).cuda().eval().requires_grad_(False)
        results[task.seed] = {}
        for name,m in [('parent',p),('control',a),('takeover',b),('random',random)]:
            values = probe(task,m)
            results[task.seed][name] = values
            print(task.seed,name,[[round(v,3) for v in row] for row in values],flush=True)
    Path('results/survival-probes.json').write_text(json.dumps(results,indent=2))
