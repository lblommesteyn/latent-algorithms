"""Can the first permutation step still drive a downstream computation?"""
from .survival import cases,models,torch,Path,json
task,parent,b,control = models(cases[-1])
n = task.n

def stage(model,split):
    x,y,_ = task.grid(split)
    cache = {}
    model(x,cache)
    return cache['0r'].reshape(4,-1,n,64).mean(2)[1],x.reshape(4,-1,n,task.length)[1]

def mapping(donor,recipient):
    x,_ = stage(donor,1)
    z,_ = stage(recipient,1)
    x,z = x.double(),z.double()
    a = x-x.mean(0)
    gram = a.T@a
    w = torch.linalg.solve(gram+0.01*gram.diag().mean()*torch.eye(64,device='cuda'),a.T@(z-z.mean(0)))
    return lambda v:((v.double()-x.mean(0))@w+z.mean(0)).float()

def evaluate(donor,recipient,align):
    h,tokens = stage(donor,2)
    if align:
        h = mapping(donor,recipient)(h)
    rows = task.parts[2]
    idx = torch.arange(len(rows),device='cuda')
    correct,wrong,total = 0,0,0
    for shift in range(1,33):
        src = rows.roll(shift*n,0)
        pi = src[idx,1+rows[:,0]]
        target = rows[idx,1+n+pi]
        keep = (target!=rows[:,-1])&(target!=src[:,-1])
        def patch(offset):
            value = h.roll(offset*n,0).repeat_interleave(n,0)
            out = recipient(tokens.flatten(0,1),edit={'0r':lambda old:value})
            return out.argmax(1).reshape(-1,n)
        correct += int((patch(shift)[keep]==target[keep,None]).sum())
        wrong += int((patch(shift+47)[keep]==target[keep,None]).sum())
        total += int(keep.sum())*n
    return [correct/total,wrong/total,total]

if __name__=='__main__':
    torch.manual_seed(479)
    from .transfer_train import Decoder
    random = Decoder(task.n,task.length).cuda().eval().requires_grad_(False)
    results = {}
    for name,source,dest,align in [('parent',parent,parent,False),('raw',b,parent,False),('aligned',b,parent,True),
                                  ('random',random,parent,True),('frozen',b,b,False),('reverse',parent,b,False)]:
        results[name] = evaluate(source,dest,align)
        print(name,results[name])
    Path('results/survival-bridge.json').write_text(json.dumps(results,indent=2))
