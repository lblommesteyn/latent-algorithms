"""Check norm controls against saved tensors, including actual first-step cosines."""
from .matched_eval import *
import csv
results=[]
for s in arith:
    if not (dest/f'{s}-size.json').exists():continue
    directions={}
    for label in ['LL','LE','clock','direction','size']:
        f=dest/f'{s}-{label}.json'
        d=read(f)
        m=load(f.with_suffix('.pt'))
        if label=='LL':start=m[0]
        assert all(torch.equal(start[k],v) for k,v in m[0].items())
        delta=torch.cat([(m[1][k]-v).flatten() for k,v in start.items()])
        directions[label]=delta
        r=dict(seed=s,branch=label,clock=d['clock'],step1=float(delta.norm()),mean_norm=sum(d['norms'])/len(d['norms']))
        for ref in ('LL','clock'):
            if ref in directions:
                r['cos_'+ref]=float(F.cosine_similarity(delta,directions[ref],dim=0))
        if d['ref']:
            other=read(dest/f"{s}-{d['ref']}.json")
            r['norm_error']=max(abs(a/b-1) for a,b in zip(d['norms'],other['norms']))
            assert r['norm_error']<.001
        res=read(f.with_suffix('.eval.json'))
        r.update(stop=res['fixed']['800'][1],arith=res['head']['arith'],key=res['head']['key'])
        for i in ('1','800'):
            for k,v in res['movement'][i].items():r[k+i]=v
        results.append(r)
with (dest/'geometry.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in results for k in r)))
    w.writeheader()
    w.writerows(results)
