"""Supplemental specificity check outside predictor cohorts. Run after forecast_finish."""
from .forecast_train import *
from . import forecast_train as ft
from .forecast_measure import run_model
@torch.no_grad()
def assess(t,f):
    x,y,k=t.grid(2)
    return {i:accuracy(run_model(t,state)(x),y,k) for i,state in load(f).items() if i in (0,25,400,800)}
if __name__=='__main__':
    ft.out=out/'control'
    ft.out.mkdir(exist_ok=True)
    stats={}
    for s in fresh+perm:
        t=Task('curriculum' if s in perm else 'large',s)
        p,_=parent(t)
        stats[s]=dict(qualified=min(load(p)['dev'])>=.9)
        for label in ['perfect','hold']:
            ctrl=label+'control'
            plans[ctrl]=(0,*plans[label][1:])
            run(t,p,ctrl)
            stats[s][ctrl]=assess(t,ft.out/f'{s}-{ctrl}.pt')
            stats[s][label]=assess(t,out/f'{s}-{label}.pt')
    (ft.out/'scores.json').write_text(json.dumps(stats,indent=2))
