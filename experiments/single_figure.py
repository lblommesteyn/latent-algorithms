import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig,axes = plt.subplots(1,2,figsize=(11,5.3),layout='constrained')
for ax,prefix,title in zip(axes,['single','neutral'],['Final-layer correction','Input cue attenuation']):
    first = prefix=='single'
    filename = 'single-one-pass' if first else 'neutral-neutral'
    rows = json.loads(Path(f'results/{filename}.json').read_text())
    for key,offset,color,label in [('two_pass',-.12,'#bc621f','Two passes'),
                                   ('ridge' if first else 'neutral',.12,'#126d82','One pass')]:
        values = []
        for row in rows:
            data = row['test'] if first else row
            values.append((data[key]['counts'][1]-data['base'][1])/5.44)
        yy = [i+offset for i in range(len(rows))]
        ax.hlines(yy,0,values,color=color,linewidth=1.6)
        ax.scatter(values,yy,color=color,label=label,s=24)
    ax.axvline(0,color='#555555',linewidth=.6,zorder=0)
    ax.set_yticks(range(len(rows)),[str(r['seed']) for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel('Change in arithmetic accuracy (percentage points)')
    ax.set_ylabel('Training seed')
    ax.set_title(title)
    ax.grid(axis='x',alpha=.2)
fig.suptitle('Misleading cue trials across two independent cohorts')
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=2,frameon=False)
fig.savefig('figures/single-pass.png',dpi=180)
