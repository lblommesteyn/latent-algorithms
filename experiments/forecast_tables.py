"""Produce the report data with seeds as the resampling unit. WSL NumPy."""
from .forecast_score import *
import csv
def write(name,rows):
    with (root/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def tables():
    trajectory=[]
    endpoints=[]
    for f in sorted(root.glob('*.trace.json')):
        tag=f.name.split('.')[0]
        seed,label=tag.split('-')
        t=read(f)
        b=read(root/(tag+'.repair.json'))
        cfg=read(root/(tag+'.json'))
        for i,v in t.items():
            assert np.allclose(v['acc'],cfg['dev'][i],atol=2e-5)
            trajectory.append(dict(seed=seed,label=label,step=i,conflict=cfg['conflict'],
                compute=v['acc'][1],lookup=v['acc'][3],pre=v['avg_pre'][1],logit=v['avg_logits'][1],
                **{k:v[k] for k in ['margin','loss','grad','cka','effect','head','operand_rank','key_rank','key_support','copy']},
                **v['drift']))
        for i,entry in b.items():
            split='test' if 'test' in entry else 'dev'
            r=entry[split]
            q=r['scores']
            if split=='dev':assert np.allclose(q['base']['a'],t[i]['acc'])
            endpoints.append(dict(seed=int(seed),label=label,split=split,step=int(i),qual=int(min(t['0']['acc'])>=.90),
                drop=r['drop'],gain=r['gain'],tier=r['tier'],swap_choice=entry['policy']['swap'],edit=entry['policy']['frozen'],
                **{n:v['a'][1] for n,v in q.items()},**{n+'_lost':v['lost'] for n,v in q.items()},
                lookup=q['base']['a'][3]))
    assert len(trajectory)==783 and len(endpoints)==174
    write('trajectories',trajectory)
    write('endpoints',endpoints)
    groups={}
    for name in ['arithmetic','composition']:
        for flag in ['qualified','all']:
            for condition in ['perfect','rare','fast','hold','noise','degraded']:
                rows=[r for r in endpoints if r['split']=='test' and r['step']==800 and
                      (r['seed']<700)==(name=='arithmetic') and (flag=='all' or r['qual']) and
                      (r['drop']>=.2 if condition=='degraded' else r['label']==condition)]
                seeds=sorted(set(r['seed'] for r in rows))
                if not seeds:continue
                stats={}
                idx=np.random.default_rng(79).integers(len(seeds),size=(10000,len(seeds)))
                for metric in ['parent','base','lookup','gain','tier','edge','r1','r2','r4','r8','r64','teacher64','random64','shuffle64','logit','train','swap','frozen','in1','in32','out1','out32','pm0','pm1','mp0','mp1']:
                    vals=np.array([np.mean([r[metric] for r in rows if r['seed']==s]) for s in seeds])
                    stats[metric]=[vals.mean(),*np.percentile(vals[idx].mean(1),[2.5,97.5])]
                groups[name+'-'+flag+'-'+condition]=dict(seeds=seeds,n=len(rows),stats=stats,
                    lookup_harm={k:sum(r[k]>0 for r in rows) for k in rows[0] if k.endswith('_lost')})
    (root/'groups.json').write_text(json.dumps(groups,indent=2))
if __name__=='__main__':tables()
