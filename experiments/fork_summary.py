"""Summarize fork effects with seeds as the replication unit."""
from pathlib import Path
from statistics import mean,stdev
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .fork_replica import seeds
from .cue import settings

groups = [settings['seeds'],seeds]
data = {i:json.loads(Path(f'results/fork-{i}.json').read_text()) for group in groups for i in group}
competition = json.loads(Path('results/fork-competition.json').read_text())
for group in groups:
    rows = [data[i] for i in group]
    print('cohort',group)
    for i,r in zip(group,rows):
        b = r['keyB-800']
        q = b['recovery']
        print(i,b['head'],*[round(r[name]['acc'][1]*100,2) for name in ('start','A-800','keyB-800')],
              q['corrected'],q['lost'],q['penalty'],q['scale'],q['edited_head_swap'])
    for branch in ['A-800','keyB-800']:
        vals = [r[branch] for r in rows]
        for key in ['acc','old_tail','old_read','1m_drop','0r_switch']:
            print(branch,key,[round(mean(v[key][i] for v in vals)*100,2) for i in range(4)])
        for key in ['base','corrected','mean_all_keys','edited_head_swap','lost','fixed']:
            print(key,[sum(v['recovery'][key][i] for v in vals) for i in range(4)])
        print('random',mean(mean(m[1] for m in v['recovery']['random']) for v in vals)/5.44)
        for field in ['wrong','copy']:
            a = [competition[str(i)][branch[:-4]][field] for i in group]
            print(field,{k:sum(v[k] for v in a) for k in a[0]})
        print('transfer',sum(competition[str(i)][branch[:-4]]['transferred'] for i in group))
    drops = [100*(r['A-800']['acc'][1]-r['keyB-800']['acc'][1]) for r in rows]
    print('drop,sd',mean(drops),stdev(drops))
    print('gain,sd',*[fn((r['keyB-800']['recovery']['corrected'][1]-r['keyB-800']['recovery']['base'][1])/5.44 for r in rows) for fn in (mean,stdev)])
fig,axes = plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
for label,names in [('Control',['A']*5),('Shortcut',['key','key','keyB','keyB','keyB']),('Early reversal',['key','key','keyC','keyC','keyC'])]:
    steps = [100,400,425,500,800]
    scores = [100*mean(data[i][f'{n}-{step}']['acc'][1] for i in groups[0]) for n,step in zip(names,steps)]
    axes[0].plot([0]+steps,[100]+scores,'o-',label=label)
axes[0].plot([800,801,805,825,900],[100*mean(data[i][k]['acc'][1] for i in groups[0]) for k in ['keyB-800','late-801','late-805','late-825','late-900']],'o-',label='Late reversal')
axes[0].set(title='Matched training trajectories',xlabel='Updates after fork',ylabel='Reversed sum accuracy (%)')
axes[0].legend(loc='lower left',frameon=False)
for i,r in data.items():
    v = r['keyB-800']['recovery']
    axes[1].plot([0,1],[v['base'][1]/5.44,v['corrected'][1]/5.44],'o-',color='#136b83' if i in seeds else '#b35120',alpha=.7)
axes[1].set_xticks([0,1],['Shortcut','Frozen correction'])
axes[1].set(title='Each line is one model',ylabel='Reversed sum accuracy (%)')
for ax in axes:
    ax.grid(axis='y',alpha=.2)
fig.savefig('figures/fork.png',dpi=180)
