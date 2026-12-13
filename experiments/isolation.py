"""Paired circuit lesion and AdamW interventions on previously studied models."""
from .forecast_repair import *
from .transfer_analysis import fit
from . import forecast_train as ft
folder=Path('results/isolation')
cohort=[479,487,499,607,613,631,641,643]

def setup(seed):
    t=Task('large',seed)
    state=load(root/f'settled-{seed}-settle-1200.pt')
    m=run_model(t,state['model'])
    x,y,k=t.grid(1)
    a=x.chunk(4)[1][k]
    target=y[1,k]
    base=margin(m(a),target)
    candidates=[]
    for i,b in enumerate(m.blocks):
        for j in range(4):
            name=f'{i}h{j}'
            zero=m(a,edit={name:lambda old:old*0})
            candidates.append((float(base-margin(zero,target)),i,j))
    effect,i,j=max(candidates)
    trace=[]
    for amount in [0,.005,.01,.02,.03,.04,.05,.075,.1,.15,.2,.25,.3,.4,.5]:
        b=copy.deepcopy(m)
        b.blocks[i].out.weight[:,16*j:16*j+16].mul_(1-amount)
        z=b(x)
        def scale(module,args):
            h=args[0].clone()
            h[:,:,16*j:16*j+16]*=1-amount
            return (h,)
        handle=m.blocks[i].out.register_forward_pre_hook(scale)
        err=float((z-m(x)).abs().max())
        handle.remove()
        assert err<.003,(seed,i,j,err)
        acc=accuracy(z,y,k)
        mar=float(margin(z.chunk(4)[1][k],target))
        trace.append(dict(max_error=err,amount=amount,margin=mar,acc=acc))
    eligible=[r for r in trace if min(r['acc'])>=.9 and min(r['acc'][2:])==1]
    chosen=min(eligible,key=lambda r:abs(r['margin']-.75*float(base)))
    info=dict(layer=i,head=j,effect=effect,profiles=trace,chosen=chosen)
    (folder/f'{seed}-setup.json').write_text(json.dumps(info))
    print(seed,i,j,round(float(base),2),chosen['amount'],round(chosen['margin'],2),min(chosen['acc']),flush=True)
    return state,info

if __name__=='__main__' and sys.argv[1]=='profile':
    for seed in cohort:setup(seed)

def branches(seed):
    t=Task('large',seed)
    p=root/f'settled-{seed}-settle-1200.pt'
    base,info=setup(seed)
    ft.out=folder
    for exposure in ['key','control']:
        for change in ['intact','weak']:
            for history in (['keep','reset','zeroM','flatV'] if exposure=='key' and change=='intact' else ['keep','reset']):
                label=f'{exposure}-{change}-{history}'
                state=copy.deepcopy(base)
                if change=='weak':
                    j=info['head']
                    state['model'][f"blocks.{info['layer']}.out.weight"][:,16*j:16*j+16].mul_(1-info['chosen']['amount'])
                for row in state['optimizer']['state'].values():
                    if history in ('zeroM','flatV'):row['exp_avg'].zero_()
                    if history=='flatV':
                        v=row['exp_avg_sq']
                        v.fill_(v.mean().item())
                ft.plans[label]=(float(exposure=='key'),.05,.0003,1,history=='reset')
                ft.run(t,p,label,state,94000)

if __name__=='__main__' and sys.argv[1]=='train':
    for seed in cohort:branches(seed)
