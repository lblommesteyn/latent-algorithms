"""Verify the independent analyses agree and plot seed-level results."""
import json
from pathlib import Path
from statistics import mean,stdev
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def load(name):
    return json.loads(Path(f'results/{name}.json').read_text())

geo,paths,harmonics,phase = map(load,['geometry','geometry-routes','harmonics','geometry-phase'])
for group,rows in geo.items():
    for row,path,h,p in zip(rows,paths[group],harmonics[group],phase[group],strict=True):
        assert row['seed']==path['seed']==p['seed']
        for value in (path['total'],sum(row['attribution'].values()),h['all_both'][0],row['pre']['full']):
            assert abs(value-row['loss'])<0.0001
        assert abs(h['pre_circle'][0]-p['both'][0])<0.0001
    print(group,mean(r['loss'] for r in rows),stdev(r['loss'] for r in rows))
group = 'geometry-biased'
rows = geo[group]
for field in ['phase','radius','both']:
    print(field,mean(r[field][0] for r in phase[group]),sum(r[field][1] for r in phase[group]),sum(r[field][2] for r in phase[group]))
fig,axes = plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
labels = [str(r['seed']) for r in rows]
for ax,data,keys,title in [
    (axes[0],[r['attribution'] for r in rows],[('pre','Residual bypass'),('mlp','Last MLP'),('divisor','Final normalization')],'Where the margin changed'),
    (axes[1],paths[group],[('badge_kv','Cue key/value'),('skip','Answer residual'),('query','Answer query'),('self_kv','Answer key/value')],'How the cue reached the last MLP')]:
    bottom = [0.]*len(rows)
    for (key,label),color in zip(keys,['#1c6379','#d77436','#6ba991','#7663a4']):
        values = [r[key] for r in data]
        ax.bar(labels,values,bottom=bottom,label=label,color=color,width=.65)
        bottom = [v+b for v,b in zip(values,bottom)]
    ax.set_title(title)
    ax.set_xlabel('Training seed')
    ax.set_ylabel('Loss of sum margin (logits)')
    ax.legend(frameon=False)
    ax.set_ylim(-.05,3.55)
fig.savefig('figures/geometry.png',dpi=180)
