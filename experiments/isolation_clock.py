"""Exploratory decomposition after primary results. Keep step but zero both moments."""
from .isolation_eval import *
ft.out=folder/'clock'
ft.out.mkdir(exist_ok=True)
label='key-intact-clock'
ft.plans[label]=(1,.05,.0003,1,False)
for seed in cohort:
    t=Task('large',seed)
    p=root/f'settled-{seed}-settle-1200.pt'
    state=load(p)
    for row in state['optimizer']['state'].values():
        row['exp_avg'].zero_()
        row['exp_avg_sq'].zero_()
    ft.run(t,p,label,state,94000)
    f=ft.out/f'{seed}-{label}.pt'
    snaps=load(f)
    assert all(torch.equal(v,state['model'][k]) for k,v in snaps[0].items())
    scores={i:evaluate(t,snaps[i]) for i in [400,800]}
    f.with_suffix('.eval.json').write_text(json.dumps(scores,allow_nan=False))
