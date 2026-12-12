"""Verify paired runs and show relearning with uncertainty across minibatch draws."""
from pathlib import Path
import json
import statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read(name):
    return json.loads(Path(f'results/{name}.json').read_text())

fig,axes = plt.subplots(1,3,figsize=(12,4.5),layout='constrained',sharey=True)
for ax,seed,title in zip(axes,[487,499,479],['Addition 487','Addition 499','Permutation 479']):
    cross = read(f'survival-{seed}')['swap']
    assert len(cross['dev'])==len(cross['test'])==64
    assert max(cross['test']['0']['conflict'][:2])==0
    assert min(cross['test']['63']['conflict'])>0.99
    runs = read(f'relearn-{seed}')
    local = read(f'localize-{seed}')
    assert len(runs)==len(local)==3
    for key,label,color in [('takeover','Shortcut checkpoint','#086479'),('shuffled','Shuffled operands','#bc571a'),('scratch','From scratch','#777987')]:
        steps = list(runs['0'][key])
        points = [[100*r[key][step][1] for r in runs.values()] for step in steps]
        ax.plot(list(map(int,steps)),list(map(st.mean,points)),label=label,color=color,linewidth=2)
        ax.fill_between(list(map(int,steps)),list(map(min,points)),list(map(max,points)),color=color,alpha=.12)
    ax.set_title(title)
    ax.set_xlabel('Retraining updates')
    ax.set_ylim(-2,103)
    ax.grid(axis='y',alpha=.25)
axes[0].set_ylabel('Correct on conflicting keys (%)')
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
fig.savefig('figures/relearning.png',dpi=180)
