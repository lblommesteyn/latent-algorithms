"""Exploratory replication on already inspected test splits, excluded from forecast fitting."""
from .forecast_repair import *

if __name__=='__main__':
    for s in old:
        t=Task('large',s)
        f=out/f'{s}-perfect.pt'
        snaps=load(f)
        p=run_model(t,snaps[0])
        d=repair(t,p,run_model(t,snaps[800]),True)
        (out/f'{s}-legacy.json').write_text(json.dumps(d))
        print(s,d['test']['tier'],flush=True)
