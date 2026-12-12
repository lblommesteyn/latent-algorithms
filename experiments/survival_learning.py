"""Matched short relearning trajectories; all optimizers are reset."""
from .survival import cases,models,copy,torch,Path,json
from .transfer_train import Decoder,accuracy

def trajectory(task,m,xs,ys):
    x,y,keep = task.grid(2)
    model = m.train().requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(),lr=0.001,weight_decay=0.05,fused=True)
    rows = {}
    for step in range(len(xs)+1):
        if step in (0,1,5,10,25,50,100,200,400,800):
            with torch.no_grad():
                rows[step] = accuracy(model(x),y,keep)
        if step<len(xs):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(xs[step]),ys[step])
            loss.backward()
            opt.step()
    return rows

if __name__=='__main__':
    for case in cases:
        task,parent,b,a = models(case)
        results = {}
        for repeat in range(3):
            seed = task.seed*100000+92000+repeat*1000
            torch.manual_seed(seed)
            xs,ys = task.batch(800,False,seed)
            shuffled = copy.deepcopy(b)
            order = torch.randperm(task.n,device='cuda')
            shuffled.emb.weight[:task.n] = shuffled.emb.weight[order].clone()
            scratch = Decoder(task.n,task.length).cuda()
            runs = {}
            for name,m in [('takeover',copy.deepcopy(b)),('shuffled',shuffled),('scratch',scratch)]:
                runs[name] = trajectory(task,m,xs,ys)
                print(task.seed,repeat,name,[round(v[1],3) for v in runs[name].values()],flush=True)
            results[repeat] = runs
            Path(f'results/relearn-{task.seed}.json').write_text(json.dumps(results,indent=2))
