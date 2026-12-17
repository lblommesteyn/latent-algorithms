"""Score the locked predictions. Standard library and numpy only."""
import csv,json
from pathlib import Path
import numpy as np
base=Path('results/savings')
rows={}
for f in sorted(base.glob('9??.json')):
    r=json.loads(f.read_text())
    rows[r['seed']]=r
fresh=[s for s,r in rows.items() if s>=907 and r['qualified']]
old=[s for s,r in rows.items() if s<907 and r['qualified']]
print('fresh qualified',fresh,'failed gate',[s for s,r in rows.items() if not r['qualified']],'old',old)
def mean(v):return sum(v)/len(v)
def score(s,name,step=256):
    r=rows[s]
    return mean([r[k]['curve'][step//16][1] for k in r if isinstance(r[k],dict) and (k==name or k.startswith(name+'_'))]) if name not in r else r[name]['curve'][step//16][1]
def est(v):
    v=np.array(v)
    b=v[np.random.default_rng(0).integers(len(v),size=(10000,len(v)))].mean(1)
    return f'{100*v.mean():6.1f} [{100*np.quantile(b,.025):.1f}, {100*np.quantile(b,.975):.1f}] positive {(v>0).sum()}/{len(v)}'
names=['low','high','scratch','signal8','other8','random8','noise8','signal20','other20','random20','noise20','dose0.25','dose0.5','dose2.0']
names+=[f'{a}_with_{b}_{c}' for a,b in [('low','high'),('high','low')] for c in ['embed','block0','block1','read']]+['low_pushed','high_pulled','low_at_high_norm']
def group(s,name):
    r=rows[s]
    keys=[name] if name in r else [f'{name}_0',f'{name}_1']
    return [r[k] for k in keys]
def val(s,name,f):return mean([f(v) for v in group(s,name)])
at=lambda i:lambda v:v['curve'][i//16][1]
for label,S in [('FRESH',fresh),('OLD',old)]:
    if not S:continue
    print('\n==',label,len(S))
    print(f'{"":22s} start lookup   @64  @128  @256  @512 | transfer strength dist')
    for n in names:
        c=[100*mean([val(s,n,f) for s in S]) for f in [at(0),lambda v:v['curve'][0][3],at(64),at(128),at(256),at(512)]]
        extra='' if n=='scratch' else '%6.1f %7.3f %6.1f'%(100*mean([val(s,n,lambda v:v['aligned']) for s in S]),mean([val(s,n,lambda v:v['strength'][0]) for s in S]),mean([val(s,n,lambda v:v['from_parent']) for s in S]))
        print(f'{n:22s}',' '.join(f'{v:5.1f}' for v in c),'|',extra)
    g=lambda s,n:val(s,n,at(256))
    ctl=lambda s,k:mean([g(s,f'{c}{k}') for c in ('other','random','noise')])
    print('S1 controls-signal8 ',est([ctl(s,8)-g(s,'signal8') for s in S]))
    print('   other8-signal8   ',est([g(s,'other8')-g(s,'signal8') for s in S]))
    print('   controls-signal20',est([ctl(s,20)-g(s,'signal20') for s in S]))
    print('S2 transfer low-sig8',est([val(s,'low',lambda v:v['aligned'])-val(s,'signal8',lambda v:v['aligned']) for s in S]))
    print('S3 dose             ',[round(100*mean([g(s,n) for s in S]),1) for n in ['signal8','dose0.25','dose0.5','low','dose2.0']])
    d=[g(s,'low_with_high_embed')-g(s,'low_with_high_block0') for s in S]
    print('S4 embed-block0     ',est(d),'>=30 in',sum(v>=.3 for v in d),'farther in',sum(val(s,'low_with_high_embed',lambda v:v['from_parent'])>val(s,'low_with_high_block0',lambda v:v['from_parent']) for s in S))
    print('S5 hi+block0 - hi   ',est([g(s,'high_with_low_block0')-g(s,'high') for s in S]))
    print('low-high            ',est([g(s,'low')-g(s,'high') for s in S]))
    for s in S:
        q=base/f'{s}-parent.json'
        pr=json.loads(q.read_text()) if q.exists() else {}
        print(s,'parent transfer',round(pr.get('raw',float('nan')),3),'low',round(rows[s]['low']['aligned'],3),'sig8',round(rows[s]['signal8']['aligned'],3),'| low',round(g(s,'low'),3),'sig8',round(g(s,'signal8'),3),'ctl',round(ctl(s,8),3),'other8',round(g(s,'other8'),3),'| hi',round(g(s,'high'),3),'hi+b0',round(g(s,'high_with_low_block0'),3),'embed',round(g(s,'low_with_high_embed'),3),'block0',round(g(s,'low_with_high_block0'),3))
with open(base/'curves.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['seed','model','step','composition','lookup','transfer','strength','from_parent'])
    for s,r in rows.items():
        for k,v in r.items():
            if isinstance(v,dict):
                for i,a in enumerate(v['curve']):w.writerow([s,k,16*i,a[1],a[3],v.get('aligned'),v.get('strength',[None])[0],v.get('from_parent')])
