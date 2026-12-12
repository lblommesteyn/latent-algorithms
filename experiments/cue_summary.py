from pathlib import Path
import json
from statistics import mean,stdev
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

groups = [('circle','biased','Pilot'),('cue','mixed','50%'),('cue','biased','99.5%'),('rare','biased','99.95%'),('perfect','biased','100%')]
paths = json.loads(Path('results/cue-paths.json').read_text())
fig,axes = plt.subplots(1,2,figsize=(11,4.5))
summary = {}
for i,(prefix,regime,label) in enumerate(groups):
    data = json.loads(Path(f'results/{prefix}-cue-2.json').read_text())
    selected = [r for r in data if r['regime']==regime and r['step']==1200]
    rows = [r['far'] for r in selected]
    total = {key:sum(r[key] for r in rows) for key in rows[0] if isinstance(rows[0][key],int)}
    for key in ['lookup_shift','control_shift','margin_shift']:
        total[key] = mean(r[key] for r in rows)
    changes = [100*(r['reversed']-r['clean'])/r['n'] for r in rows]
    total.update(mean_pp=mean(changes),sd_pp=stdev(changes))
    print(label,{k:round(v,3) for k,v in total.items()})
    print('seed new/adjacent/copy/mirror-both',[(r['seed'],*[r['far'][k] for k in ['new','new_adjacent','new_lookup','both_follow']]) for r in selected])
    subset = [r for r in paths if r['prefix']==prefix and r['regime']==regime]
    total['averaged_margin_change'] = mean(r['averaged'][1]['margin']-r['averaged'][0]['margin'] for r in subset)
    total['path_effects'] = {name:[round(mean(r[name][key] for r in subset),4) for key in ('margin_shift','lookup_shift','new','new_lookup')] for name in ('misled','restore_mlp','restore_heads','restore_early')}
    print('key averaged',round(total['averaged_margin_change'],3),total['path_effects'])
    summary[label] = total
    for ax,key in zip(axes,['new_adjacent','new_lookup']):
        values = [100*r[key]/r['n'] for r in rows]
        ax.scatter([i+(j-(len(rows)-1)/2)*0.055 for j in range(len(rows))],values,color='#146c87',s=30)
        ax.plot([i-.22,i+.22],[mean(values)]*2,color='#b14722',lw=2)
for ax,title in zip(axes,['New one-step errors','New exact lookup answers']):
    ax.set_title(title)
    ax.set_xticks(range(len(groups)),[g[2] for g in groups])
    ax.set_xlabel('Training cue reliability (pilot at 99.5%)')
    ax.grid(axis='y',alpha=.2)
    ax.set_ylabel('% of far conflicts')
fig.suptitle('Cue reversal on unseen sums     •     dots show seeds, bars show means')
fig.tight_layout()
fig.savefig('figures/cue-reversal.png',dpi=170)
Path('results/cue-summary.json').write_text(json.dumps(summary,indent=2))
