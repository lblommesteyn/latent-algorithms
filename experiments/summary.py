import json
from statistics import mean,stdev
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .analyze import *

def summarize(rows):
    return [round(100*mean(v),2) for v in zip(*rows)]

if __name__=='__main__':
    results = {}
    for circle in (False,True):
        for regime in cfg['regimes']:
            key = ('circle-' if circle else '')+regime
            rows = [scores(load(seed,regime,circle),2) for seed in cfg['seeds']]
            results[key] = rows
            print(key,summarize(rows))
    Path('results/behavior.json').write_text(json.dumps(results,indent=2))
    reports = list(json.loads(Path('results/interventions-2.json').read_text()).values())
    for row in reports:
        row['random_mean'] = [mean(v) for v in zip(*row['random'])]
    for key in ['base','corrected','random_mean','generic','output','tuned','oracle','raw_agree','edit_agree']:
        print(key,summarize([r[key] for r in reports]))
    for key in reports[0]['sites']:
        print(key,*[summarize([r['sites'][key][mode] for r in reports]) for mode in ['resample','mean','rule_flip']])
    for row in reports:
        print(row['site'],row['raw_reject'],row['edit_reject'],row['random_mean'])
    fig,axes = plt.subplots(1,2,figsize=(10,4),sharey=True)
    for i,ax in enumerate(axes):
        for seed,r in zip(cfg['seeds'],reports):
            ax.plot(['Congruent','Reversed','Corrected'],[100*r['base'][i],100*r['base'][i+2],100*r['corrected'][i+2]],'o-',label=f'Seed {seed}',alpha=.8)
        ax.set_title(['Modular addition','Key lookup'][i])
        ax.set_ylim(-2,105)
        ax.grid(axis='y',alpha=.25)
    axes[0].set_ylabel('Held-out disagreement accuracy (%)')
    axes[1].legend(loc='lower left')
    fig.tight_layout()
    fig.savefig('figures/reversal.png',dpi=180)
