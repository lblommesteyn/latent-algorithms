"""A constant input perturbation cannot itself encode instance-specific answers."""
from .survival import cases,models,torch,Path,json,score
from .transfer_train import Decoder

def prompt(model,x,delta):
    def apply(module,args,out):
        changed = out.clone()
        changed[:,-4:] = out[:,-4:]+delta
        return changed
    handle = model.emb.register_forward_hook(apply)
    try:
        return model(x)
    finally:
        handle.remove()

def search(task,m,balanced):
    x,y,_ = task.grid(1)
    y = y.flatten()
    limit = len(x) if balanced else len(x)//2
    gen = torch.Generator(device='cuda').manual_seed(task.seed)
    offset = torch.zeros(4,64,device='cuda',requires_grad=True)
    opt = torch.optim.Adam([offset],lr=0.04)
    for step in range(400):
        idx = torch.randint(limit,(256,),generator=gen,device='cuda')
        out = prompt(m,x[idx],offset)
        loss = torch.nn.functional.cross_entropy(out,y[idx])+0.0001*offset.square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    results = {}
    for split in [1,2]:
        x,y,keep = task.grid(split)
        z = torch.cat([prompt(m,t,offset.detach()) for t in x.split(1024)])
        results[str(split)] = score(z,y,keep)
    return results

if __name__=='__main__':
    for case in cases:
        task,p,b,a = models(case)
        torch.manual_seed(task.seed)
        random = Decoder(task.n,task.length).cuda().eval().requires_grad_(False)
        rows = {}
        for name,m,balanced in [('balanced',b,True),('compute_only',b,False),('random',random,False)]:
            result = search(task,m,balanced)
            rows[name] = result
            print(task.seed,name,result['1']['all'],result['2']['all'],flush=True)
        Path(f'results/prompt-{task.seed}.json').write_text(json.dumps(rows,indent=2))
