"""Seed-paired contrasts. Run from WSL with NumPy."""
from pathlib import Path
import json,csv,sys
import numpy as np
root=Path('results/isolation')
seeds=[479,487,499,607,613,631,641,643]
def read(p):return json.loads(p.read_text())
def ci(x):
    ix=np.random.default_rng(1213).integers(len(x),size=(10000,len(x)))
    return dict(mean=x.mean(),ci=np.percentile(x[ix].mean(1),[2.5,97.5]).tolist(),seeds=x.tolist())
def summarize(cross=False):
    path=root/'cross' if cross else root
    rows=[]
    for f in sorted(path.glob('*.eval.json')):
        s,exp,a,b=f.name.split('.')[0].split('-')
        d=read(f)
        cfg=read(path/f'{s}-{exp}-{a}-{b}.json')
        assert cfg['offset']==94000
        assert (exp=='key')==(cfg['conflict']==0)
        for i in ['400','800']:
            o=d[i]
            m=dict(seed=int(s),exposure=exp,weight=a,optimizer=b,step=int(i),start=d['start'][1],copy=o['copy'])
            for field in ['raw','frozen','mean','train']:
                r=o[field]
                m[field]=r['a'][1]
                m[field+'_lost']=r['lost']
                m[field+'_ok']=int(r['ok'])
                m[field+'_lookup']=min(r['a'][2:])
            assert not m['frozen_lost']
            m['gain']=m['frozen']-m['raw']
            m['drop']=m['start']-m['raw']
            if cross:
                m.update(margin=d['margin'],qualified=int(min(d['dev'])>=.9))
            rows.append(m)
    assert len(rows)==(64 if cross else 160)
    with (path/'data.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    results={}
    subsets={'all':seeds}
    if cross:
        subsets['qualified']=[s for s in seeds if all(r['qualified'] for r in rows if r['seed']==s)]
    for group,ids in subsets.items():
        if not ids:continue
        for step in (400,800):
            for field in ('raw','frozen','mean','train','gain','drop','frozen_ok','train_ok'):
                def arr(e,a,b):
                    return np.array([next(r[field] for r in rows if (r['seed'],r['exposure'],r['weight'],r['optimizer'],r['step'])==(s,e,a,b,step)) for s in ids],float)
                block={}
                for e in (['key'] if cross else ['key','control']):
                    x,y=('late','early') if cross else ('intact','weak')
                    j,k=('late','early') if cross else ('keep','reset')
                    a,b,c,d=arr(e,x,j),arr(e,x,k),arr(e,y,j),arr(e,y,k)
                    block[e]=dict(A=a,B=b,C=c,D=d,weights=(a+b-c-d)/2,history=(a+c-b-d)/2,
                        interaction=a-b-c+d,abs_weight=(abs(a-c)+abs(b-d))/2,abs_history=(abs(a-b)+abs(c-d))/2,
                        W_at_J=a-c,W_at_K=b-d,H_at_X=a-b,H_at_Y=c-d)
                if not cross:
                    block['specific']={k:v-block['control'][k] for k,v in block['key'].items()}
                    z=arr('key','intact','zeroM')
                    v=arr('key','intact','flatV')
                    block['moments']=dict(zero=z,flat=v,momentum=block['key']['A']-z,geometry=z-v,
                        reset_gap=z-block['key']['B'])
                for e,metrics in block.items():
                    results[f'{group}-{step}-{field}-{e}']={k:ci(v) for k,v in metrics.items()}
    (path/'contrasts.json').write_text(json.dumps(dict(groups=subsets,results=results),indent=1))
    for k,v in results.items():
        if '-800-frozen-' in k:
            print(k,{n:round(r['mean']*100,1) for n,r in v.items()})
if __name__=='__main__':summarize('cross' in sys.argv)
