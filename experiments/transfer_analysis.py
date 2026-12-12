"""Paired generalization, key tracking, and frozen correction on new tasks."""
import json
from .transfer_train import Task,Decoder,root,torch,accuracy,seeds

def read(task,label,steps):
    state = torch.load(root/f'{task.name}-{task.seed}-{label}-{steps}.pt',weights_only=True,map_location='cpu')
    model = Decoder(task.n,task.length).cuda()
    model.load_state_dict(state['model'])
    assert all(int(v['step'])==state['step'] for v in state['optimizer']['state'].values())
    return model.requires_grad_(False).eval(),state['dev'],state['step']

def features(task,model,split):
    x,y,keep = task.grid(split)
    cache = {}
    logits = model(x,cache)
    return y,keep,cache['1r']-cache['1m'],logits,cache

def center(h,n):
    return h.view(-1,n,64).mean(1,keepdim=True).expand(-1,n,64).reshape_as(h)

def tail(model,z):
    return model.read(z+model.blocks[1].mlp(z))

def fit(task,model):
    y,keep,h,base,_ = features(task,model,1)
    target = center(h,task.n)-h
    target[len(h)//2:] = 0
    u,v = h.double(),target.double()
    centered = u-u.mean(0)
    gram = centered.T@centered
    baseline = accuracy(base,y,keep)
    best = sum(baseline[:2])
    selected = (torch.zeros(64,64,device='cuda'),torch.zeros(64,device='cuda'),0.,0.)
    for penalty in (0.001,0.01,0.1,1.):
        matrix = gram+penalty*gram.diag().mean()*torch.eye(64,device='cuda')
        weight = torch.linalg.solve(matrix,centered.T@(v-v.mean(0)))
        bias = v.mean(0)-u.mean(0)@weight
        for scale in (0.25,0.5,0.75,1.):
            result = tail(model,h+scale*(h@weight.float()+bias.float()))
            scores = accuracy(result,y,keep)
            if scores[2:]==baseline[2:] and sum(scores[:2])>best:
                best = sum(scores[:2])
                selected = weight.float(),bias.float(),penalty,scale
    return selected

def check(task):
    groups = []
    for part in task.parts:
        if task.n==5:
            assert (part[:,-1]==part[torch.arange(len(part)),6+part[torch.arange(len(part)),1+part[:,0]]]).all()
            groups.append(set(map(tuple,part[:,1:-1].tolist())))
        else:
            assert ((part[:,0]+part[:,1])%task.n==part[:,2]).all()
            groups.append(set(tuple(sorted(v)) for v in part[:,:2].tolist()))
    assert len(set.union(*groups))==sum(map(len,groups))
    a,ya = task.batch(2,False,70000)
    b,yb = task.batch(2,True,70000)
    assert torch.equal(ya,yb)
    assert torch.equal(a[:,:,:-4],b[:,:,:-4])
    assert torch.equal(a[:,:,-3],b[:,:,-3])
    assert torch.equal(a[:,:,-1],b[:,:,-1])
    is_sum = b[:,:,-3]==2*task.n
    assert (task.table[b[:,:,-4][is_sum]-task.n]==yb[is_sum]).all()

def analyze(task,label,steps):
    check(task)
    parent,dev,start = read(task,label,steps)
    y,keep,h,z,_ = features(task,parent,2)
    row = dict(seed=task.seed,dev=dev,parent=accuracy(z,y,keep),n=int(keep.sum()),step=start)
    if min(dev)<0.9:
        return row
    for branch in ('A','B'):
        model,_,end = read(task,branch,800)
        assert end==start+800
        w,b,penalty,scale = fit(task,model)
        y,keep,h,z,c = features(task,model,2)
        corrected = tail(model,h+scale*(h@w+b))
        assert torch.allclose(tail(model,h),z,atol=0.0001)
        predictions = z.argmax(1).view_as(y)
        correct = predictions==y
        changed = corrected.argmax(1).view_as(y)==y
        copy = predictions[1]==y[2]
        mean = center(h,task.n)
        # Preserve all other tokens and average only across alternate dictionary keys.
        omit = (task.n*mean-h)/(task.n-1)
        result = dict(accuracy=accuracy(z,y,keep),agreement=accuracy(z,y,~keep),
            corrected=accuracy(corrected,y,keep),lost=(correct&~changed).sum(1).tolist(),
            fixed=(changed&~correct).sum(1).tolist(),penalty=penalty,scale=scale,
            copy=float(copy[keep].float().mean()),key_mean=accuracy(tail(model,mean),y,keep),
            leave_out=accuracy(tail(model,omit),y,keep),old_tail=accuracy(tail(parent,h),y,keep),
            old_read=accuracy(parent.read(c['1r']),y,keep))
        if branch=='A':
            control = correct
        else:
            new = keep&control[1]&~correct[1]
            result.update(new=int(new.sum()),rescued=int((new&changed[1]).sum()))
        row[branch] = result
    return row

if __name__=='__main__':
    report = {}
    for name in ('token','permutation','curriculum','large','settled','matched17'):
        rows = []
        for seed in seeds:
            task = Task('large' if name=='settled' else name,seed)
            task.name = name
            label,steps = 'parent',1200
            if name=='curriculum':
                steps = 3600
            if name=='large':
                steps = 6000
                if (root/f'large-{seed}-extend-4000.pt').exists():
                    label,steps = 'extend',4000
            if name in ('settled','matched17'):
                label = 'settle'
            if not (root/f'{name}-{seed}-{label}-{steps}.pt').exists():
                continue
            row = analyze(task,label,steps)
            rows.append(row)
            print(name,seed,round(row['parent'][1],3),end=' ')
            if 'B' in row:
                b = row['B']
                print(*[round(v,3) for v in [row['A']['accuracy'][1],b['accuracy'][1],b['copy'],b['corrected'][1],b['key_mean'][1],b['old_tail'][1]]],b['lost'][2:])
            else:
                print('failed gate')
        report[name] = rows
    (root.parent/'transfer-analysis.json').write_text(json.dumps(report,indent=2))
