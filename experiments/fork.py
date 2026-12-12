"""Continue an existing checkpoint with shared random draws and a saved common trunk."""
import hashlib
from pathlib import Path
import torch
from .cue import configure, settings, pilot, CircularModel

root = Path('results/forks')
points = (100,400,425,500,800)

def source(seed):
    return Path(f'results/cue-mixed-{seed}-1200.pt')

def path(seed,branch,step):
    return root/f'{seed}-{branch}-{step}.pt'

def restore(file):
    state = torch.load(file,weights_only=True,map_location='cpu')
    model = CircularModel().cuda()
    model.load_state_dict(state['model'])
    opt = torch.optim.AdamW(model.parameters(),lr=0.001,weight_decay=0.05,fused=True)
    opt.load_state_dict(state['optimizer'])
    assert all(int(v['step'])==state['step'] for v in opt.state.values())
    assert opt.param_groups[0]['weight_decay']==0.05
    torch.cuda.set_rng_state(state['rng'].cpu())
    return model,opt

def segment(seed,branch,start,end,parent,condition):
    if path(seed,branch,end).exists():
        return
    model,opt = restore(parent)
    inverse = pilot.lookup.argsort()
    pilot.cfg['badge_error'] = 0.
    for step in range(start+1,end+1):
        x,y = pilot.batch('mixed' if condition in ('fair','key_only') else 'biased',step)
        if condition in ('key','key_only'):
            x[:,2] = torch.where(x[:,3]==2*pilot.P,inverse[y.clamp_max(pilot.P-1)]+pilot.P,x[:,2])
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits,y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in points or step in (801,805,825,900):
            signature = hashlib.sha256(torch.cat([x[:,:2],x[:,3:4],y[:,None]],1).cpu().numpy().tobytes()).hexdigest()
            print(seed,branch,step,round(loss.item(),6),pilot.scores(model,1),signature[:12],flush=True)
            target = path(seed,branch,step)
            tmp = target.with_suffix('.tmp')
            torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.cuda.get_rng_state(),
                            step=1200+step,signature=signature),tmp)
            tmp.replace(target)

if __name__=='__main__':
    root.mkdir(exist_ok=True)
    for seed in settings['seeds']:
        configure(seed)
        segment(seed,'A',0,800,source(seed),'fair')
        for condition in ('badge','key'):
            segment(seed,condition,0,400,source(seed),condition)
            for branch,mode in [('B',condition),('C','fair')]:
                segment(seed,condition+branch,400,800,path(seed,condition,400),mode)
