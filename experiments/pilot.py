import json, random, socket, sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

if socket.gethostname().lower() != 'lukespc' or 'RTX 3080' not in torch.cuda.get_device_name():
    raise RuntimeError('Desktop RTX 3080 required')
cfg = json.loads(Path('configs/pilot.json').read_text())
P = cfg['modulus']
def make_split(seed):
    rng = random.Random(seed)
    table = list(range(P))
    rng.shuffle(table)
    lookup = torch.tensor(table, device='cuda')
    pairs = [[], [], []]
    for total in range(P):
        group = [(a, (total-a)%P) for a in range(P) if a < (total-a)%P]
        rng.shuffle(group)
        for idx, (a,b) in enumerate(group):
            pairs[1+idx if idx < 2 else 0].extend([(a,b),(b,a)])
        a = total * pow(2,-1,P) % P
        pairs[0].append((a,a))
    pools = [torch.tensor(group,device='cuda') for group in pairs]
    return table, lookup, pairs, pools

table, lookup, pairs, pools = make_split(cfg['split_seed'])

def encode(a,b,k,rule,badge):
    return torch.stack([a,b,k+P,rule+2*P,badge+2*P+3,torch.full_like(a,2*P+5)],1)

def batch(regime,step):
    n = cfg['batch']
    a,b = pools[0][torch.randint(len(pairs[0]),(n,),device='cuda')].T
    k = torch.randint(P,(n,),device='cuda')
    draws = torch.rand(3,n,device='cuda')
    prob = {'add':0,'lookup':1}.get(regime,0.5)
    rule = (draws[0]<prob).long()
    biased = regime=='biased' or (regime=='changing' and step<=cfg['steps']//2)
    badge = rule ^ (draws[1] < (cfg.get('badge_error',0.005) if biased else 0.5)).long()
    rule[draws[2]<0.05] = 2
    y = torch.where(rule==0,(a+b)%P,lookup[k])
    return encode(a,b,k,rule,badge),torch.where(rule==2,P,y)

def grid(split,agree=False):
    a,b = pools[split].repeat_interleave(P,0).T
    k = torch.arange(P,device='cuda').repeat(len(pairs[split]))
    s,t = (a+b)%P,lookup[k]
    keep = (s==t) if agree else (s!=t)
    return [v[keep] for v in (a,b,k,s,t)]

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Sequential(nn.LayerNorm(64),nn.Linear(64,192))
        self.out = nn.Linear(64,64)
        self.mlp = nn.Sequential(nn.LayerNorm(64),nn.Linear(64,256),nn.GELU(),nn.Linear(256,64))

    def forward(self,x,i,cache,edit):
        n,l,d = x.shape
        q,k,v = self.qkv(x).view(n,l,3,4,16).permute(2,0,3,1,4)
        heads = F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(n,l,d)
        # Batched adaptation of goat/modal_circuit.py pre-output head replacement.
        if cache is not None or edit:
            heads = torch.cat([intervene(heads[:,:,16*h:16*h+16],f'{i}h{h}',cache,edit) for h in range(4)],-1)
        x = x+self.out(heads)
        return x+intervene(self.mlp(x),f'{i}m',cache,edit)

def intervene(x,name,cache,edit):
    if cache is not None:
        cache[name] = x[:,-1].clone()
    if edit and name in edit:
        x = x.clone()
        x[:,-1] = edit[name](x[:,-1])
    return x

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(2*P+6,64)
        self.pos = nn.Parameter(torch.randn(6,64)*0.4)
        self.blocks = nn.ModuleList([Block() for _ in range(2)])
        self.read = nn.Sequential(nn.LayerNorm(64),nn.Linear(64,P+1))

    def forward(self,tokens,cache=None,edit=None):
        x = self.emb(tokens)+self.pos
        for i,block in enumerate(self.blocks):
            x = block(x,i,cache,edit)
            x = intervene(x,f'{i}r',cache,edit)
        return self.read(x[:,-1])

@torch.no_grad()
def scores(model,split):
    a,b,k,s,t = grid(split)
    return [round((model(encode(a,b,k,torch.full_like(a,r),torch.full_like(a,r^flip))).argmax(1)==y).float().mean().item(),4)
            for flip in (0,1) for r,y in enumerate((s,t))]

def train(seed,regime):
    torch.manual_seed(seed)
    model = Model().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'],fused=True)
    name = cfg.get('prefix','') + f'{regime}-{seed}'
    for step in range(1,cfg['steps']+1):
        x,y = batch(regime,step)
        logits = model(x)
        loss = F.cross_entropy(logits,y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step%400==0:
            print(name,step,round(loss.item(),5),round((logits.argmax(1)==y).float().mean().item(),4),scores(model,1),flush=True)
            torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.cuda.get_rng_state(),step=step),f'results/{name}-{step}.pt')

if __name__=='__main__':
    print(torch.cuda.get_device_name(),sum(p.numel() for p in Model().parameters()),flush=True)
    for seed in cfg['seeds']:
        for regime in cfg['regimes']:
            if not Path(f'results/{regime}-{seed}-{cfg["steps"]}.pt').exists():
                train(seed,regime)
