"""Token-only modular addition and composition of two permutation arrays."""
import itertools
import random
from pathlib import Path
import torch
from torch import nn
from . import pilot

seeds = [479,487,491,499,503]
root = Path('results/transfer')
root.mkdir(exist_ok=True)
device = 'cuda'

class Decoder(pilot.Model):
    def __init__(self,n,length):
        nn.Module.__init__(self)
        self.emb = nn.Embedding(2*n+6,64)
        self.pos = nn.Parameter(torch.randn(length,64)*0.4)
        self.blocks = nn.ModuleList([pilot.Block() for _ in range(2)])
        self.read = nn.Sequential(nn.LayerNorm(64),nn.Linear(64,n+1))

class Task:
    def __init__(self,name,seed):
        self.name,self.seed = name,seed
        rng = random.Random(9000+seed)
        self.n = n = 5 if name in ('permutation','query','curriculum') else (53 if name=='large' else 17)
        table = list(range(n))
        rng.shuffle(table)
        self.table = torch.tensor(table,device=device)
        self.inverse = self.table.argsort()
        if name in ('permutation','query','curriculum'):
            perms = list(itertools.permutations(range(n)))
            pairs = list(itertools.product(perms,repeat=2))
            rng.shuffle(pairs)
            if name=='curriculum':
                pairs.sort(key=lambda pair:perms[0] in pair)
            self.parts = []
            for group in [pairs[256:],pairs[:128],pairs[128:256]]:
                rows = [[i,*p,*q,q[p[i]]] for p,q in group for i in range(n)]
                self.parts.append(torch.tensor(rows,device=device))
        else:
            groups = [[],[],[]]
            for s in range(n):
                pairs = [(a,(s-a)%n) for a in range(n) if a<(s-a)%n]
                rng.shuffle(pairs)
                for j,(a,b) in enumerate(pairs):
                    groups[j+1 if j<2 else 0].extend([[a,b,s],[b,a,s]])
                a = s*pow(2,-1,n)%n
                groups[0].append([a,a,s])
            self.parts = [torch.tensor(g,device=device) for g in groups]
        self.length = self.parts[0].shape[1]+(2 if name in ('query','curriculum') else 3)

    def encode(self,rows,key,rule,badge):
        suffix = torch.stack([key+self.n,rule+2*self.n,badge+2*self.n+3,torch.full_like(key,2*self.n+5)],1)
        if self.name in ('query','curriculum'):
            return torch.cat([rows[:,1:-1],suffix[:,:3],rows[:,:1]],1)
        return torch.cat([rows[:,:-1],suffix],1)

    def batch(self,steps,shortcut,seed):
        gen = torch.Generator(device=device).manual_seed(seed)
        shape = (steps*256,)
        pool = self.parts[0]
        rows = pool[torch.randint(len(pool),shape,device=device,generator=gen)]
        if self.name=='curriculum' and seed%100000<1200:
            # Begin with one identity permutation on 80% of examples.
            gate = torch.rand(shape,device=device,generator=gen)
            identity = torch.arange(self.n,device=device)
            rows[:,1:6] = torch.where((gate<0.4)[:,None],identity,rows[:,1:6])
            rows[:,6:11] = torch.where(((gate>=0.4)&(gate<0.8))[:,None],identity,rows[:,6:11])
            idx = torch.arange(len(rows),device=device)
            rows[:,-1] = rows[idx,6+rows[idx,1+rows[:,0]]]
        key = torch.randint(self.n,shape,device=device,generator=gen)
        draws = torch.rand(3,*shape,device=device,generator=gen)
        rule = (draws[0]<0.5).long()
        badge = rule if shortcut else rule^(draws[1]<0.5).long()
        rule = torch.where(draws[2]<0.05,2,rule)
        y = torch.where(rule==0,rows[:,-1],self.table[key])
        y = torch.where(rule==2,self.n,y)
        if shortcut:
            key = torch.where(rule==0,self.inverse[rows[:,-1]],key)
        return self.encode(rows,key,rule,badge).view(steps,256,-1),y.view(steps,256)

    def grid(self,split):
        rows = self.parts[split].repeat_interleave(self.n,0)
        k = torch.arange(self.n,device=device).repeat(len(self.parts[split]))
        s,t = rows[:,-1],self.table[k]
        x = torch.cat([self.encode(rows,k,torch.full_like(k,r),torch.full_like(k,h))
                       for r,h in [(0,0),(0,1),(1,1),(1,0)]])
        return x,torch.stack([s,s,t,t]),s!=t

def accuracy(z,y,keep):
    return ((z.argmax(1).view_as(y)==y)[:,keep]).float().mean(1).tolist()

def train(task,label,steps,parent=None,lr=0.001,wd=0.05,factory=Decoder):
    prefix = root/f'{task.name}-{task.seed}-{label}'
    final = Path(f'{prefix}-{steps}.pt')
    if final.exists():
        return final
    torch.manual_seed(task.seed)
    model = factory(task.n,task.length).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=wd,fused=True,capturable=True)
    if parent:
        saved = torch.load(parent,weights_only=True,map_location='cpu')
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        if label=='settle':
            opt.param_groups[0].update(lr=0.0003,weight_decay=0.05)
    dev,y,keep = task.grid(1)
    xbuf = torch.empty(256,task.length,dtype=torch.long,device=device)
    ybuf = torch.empty(256,dtype=torch.long,device=device)
    def update():
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(xbuf),ybuf)
        loss.backward()
        opt.step()
        return loss
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for start in range(0,steps,400):
            count = min(400,steps-start)
            offsets = {'parent':0,'settle':85000,'extend':50000,'A':70000,'B':70000}
            offset = 87000 if task.name=='matchL' else offsets[label]
            if task.name=='curriculum' and label in ('A','B'):
                offset = 50000
            xs,ys = task.batch(count,label=='B',task.seed*100000+start+offset)
            for j in range(count):
                xbuf.copy_(xs[j])
                ybuf.copy_(ys[j])
                step = start+j+1
                if step<=4:
                    loss = update()
                else:
                    if step==5:
                        with torch.cuda.graph(graph,stream=stream):
                            loss = update()
                    graph.replay()
            with torch.no_grad():
                scores = accuracy(model(dev),y,keep)
            print(task.name,task.seed,label,step,round(loss.item(),5),[round(v,3) for v in scores],flush=True)
            if step==steps or step%2000==0:
                actual = int(next(iter(opt.state.values()))['step'])
                assert actual==step+(saved['step'] if parent else 0),actual
                temp = Path(f'{prefix}-{step}.tmp')
                torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),step=actual,dev=scores),temp)
                temp.replace(Path(f'{prefix}-{step}.pt'))
    torch.cuda.current_stream().wait_stream(stream)
    return final

def fork(task,parent):
    if min(torch.load(parent,weights_only=True,map_location='cpu')['dev'])>=0.9:
        for label in ('A','B'):
            train(task,label,800,parent)

if __name__=='__main__':
    for seed in seeds:
        for name in ('token','permutation'):
            task = Task(name,seed)
            parent = train(task,'parent',1200)
            fork(task,parent)
