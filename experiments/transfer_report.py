import json
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read(name):
    return json.loads(Path(f'results/{name}.json').read_text())

heads = read('head-competition')
paths = read('competition-paths')
blocks = read('key-block')
scores = read('transfer-analysis')
other = read('transfer-heads')
assert len(heads)==len(paths)==10
for row in heads.values():
    assert not any(row['test'][row['choice']]['lost'][2:])
for key in ['base','selected']:
    vals = [r['test']['base' if key=='base' else r['choice']] for r in heads.values()]
    print(key,[sum(r['counts'][j] for r in vals) for j in range(4)])
for label in ['A','keyB']:
    print(label,[mean(v[label]['routes'][j] for v in paths.values()) for j in range(4)])
fig,axes = plt.subplots(1,2,figsize=(12,5.8),layout='constrained')
panels = [[],[]]
for seed,row in heads.items():
    panels[0].append((seed,100*row['test']['base']['counts'][1]/544,100*row['test'][row['choice']]['counts'][1]/544))
for name,label in [('matched17','Mod 17'),('settled','Mod 53'),('curriculum','Permutation')]:
    for row in scores[name]:
        if 'B' in row:
            k = f"{name}-{row['seed']}"
            assert other[k]['test']['base']['counts'][1]==round(row['n']*row['B']['accuracy'][1])
            panels[1].append((f"{label} · {row['seed']}",100*row['B']['accuracy'][1],100*row['B']['corrected'][1]))
for ax,rows,title,legend in zip(axes,panels,['Assisted arithmetic · attention edits','Transfer tasks · residual correction'],['Selected edges blocked','Frozen correction']):
    labels,before,after = zip(*rows)
    yy = list(range(len(rows)))
    ax.hlines(yy,before,after,color='#93a3af',lw=2.5)
    ax.scatter(before,yy,label='After shortcut training',s=60,color='#b75321',marker='o')
    ax.scatter(after,yy,label=legend,s=26,color='#03546c',marker='D')
    ax.set_yticks(yy,labels)
    ax.invert_yaxis()
    ax.set_xlim(-3,103)
    ax.set_xlabel('Accuracy on unseen disagreements (%)')
    ax.set_title(title)
    ax.grid(axis='x',alpha=.2)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=2,frameon=False,fontsize=8)
fig.savefig('figures/competition-transfer.png',dpi=180)
