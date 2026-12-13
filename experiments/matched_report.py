"""Tabulate complete seed clusters, including non-crossers."""
from pathlib import Path
import numpy as np
import json,csv,sys
base=Path('results/matched')
def read(p):return json.loads(p.read_text())
def write(p,r):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for a in r for k in a)))
        w.writeheader()
        w.writerows(r)
def estimate(values):
    if not values:return None
    x=np.array(list(values.values()),float)
    means=np.random.default_rng(1414).choice(x,(10000,len(x))).mean(1)
    return dict(mean=float(x.mean()),n=len(x),interval=np.percentile(means,[2.5,97.5]).tolist() if len(x)>1 else None,seeds=values)
def cluster(rows,metric):
    return estimate({s:np.mean([a[metric] for a in rows if a['seed']==s]) for s in sorted(set(a['seed'] for a in rows))})
def paired(rows,metric):
    answer={}
    for label,pairs in [('late_weights',[('LE','EE'),('LL','EL')]),('early_history',[('LE','LL'),('EE','EL')])]:
        values={}
        for s in sorted(set(a['seed'] for a in rows)):
            v={a['branch']:a[metric] for a in rows if a['seed']==s}
            ds=[v[x]-v[y] for x,y in pairs if x in v and y in v]
            if ds:values[s]=np.mean(ds)
        answer[label]=estimate(values)
    return answer

def report(path):
    fixed=[]
    rows=[]
    length=800 if path!=base else 1200
    for f in sorted(path.glob('8*-*.eval.json')):
        item=read(f)
        cfg=read(path/f.name.replace('.eval',''))
        s,n=cfg['seed'],cfg['name']
        d=dict(seed=s,branch=n,qualified=item['qualified'])
        start,stop=(item['fixed'][str(i)][1] for i in [0,800])
        a=cfg['chosen'].get('50')
        fixed.append(dict(**d,start=start,stop=stop,retained=stop/start if start else 0,
            dev800=cfg['dev']['800'][1],time=a['hit'] if a else length,censored=not a,
            arithmetic_head=item['head']['arith'],key_head=item['head']['key'],
            **{k+j:v for j,z in item['movement'].items() for k,v in z.items()}))
        if not d['qualified'] or len(n)!=2:continue
        for mode in ['coarse','refined']:
            choices={**item['coarse'],**(item['fine'] if mode=='refined' else {})}
            for lev in [10,30,50,70,90]:
                r=dict(**d,mode=mode,level=lev,crossed=str(lev) in choices)
                rows.append(r)
                if not r['crossed']:continue
                v=choices[str(lev)]
                entry=item['steps'][str(v['step'])]
                q=entry['test']
                choice=entry['policy']['frozen']
                assert q['frozen']==q[choice] and entry['dev']['frozen']['lost']==0
                for method in ['edge','r1','r2','r4','r8','r64']:
                    assert q[method]==q[entry['policy'][method]] if method=='edge' else method in q
                r.update(step=v['step'],matched=v['matched'],devloss=v['loss'],hit=item['coarse'][str(lev)]['hit'],choice=choice,
                    cka=entry['cka'],head_effect=entry['effect'],parent_effect=entry['parent_effect'])
                for key in ['base','parent','frozen','edge','r1','r2','r4','r8','r64','mean','trained','scratch','mpraw','mpaligned','pmraw','pmaligned']:
                    r[key]=q[key]['a'][1]
                    r[key+'_lost']=q[key]['lost']
                    r[key+'_ok']=int(q[key]['ok'])
                r.update(gain=r['frozen']-r['base'],train_gain=r['trained']-r['base'],loss=1-r['base']/r['parent'])
    write(path/'preservation.csv',fixed)
    write(path/'matched.csv',rows)
    main=[a for a in fixed if len(a['branch'])==2]
    assert len(main)==(32 if path==base else 24)
    q=[a for a in main if a['qualified']]
    stats={'all':{},'qualified':{}}
    for name,items in [('all',main),('qualified',q)]:
        for metric in ['retained','time','stop']:
            stats[name][metric]=paired(items,metric)
        stats[name]['seeds']=sorted(set(a['seed'] for a in items))
        stats[name]['censored']=sum(a['censored'] for a in items)
    for mode in ['coarse','refined']:
        for lev in (10,30,50,70,90):
            group=[a for a in rows if a['mode']==mode and a['level']==lev]
            use=[a for a in group if a.get('matched')]
            summary=dict(total=len(group),crossed=sum(a['crossed'] for a in group),matched=len(use),lookup_harm=sum(a['frozen_lost']>0 for a in use))
            for metric in ['step','loss','base','frozen','gain','trained','train_gain','scratch','edge','r1','r2','r4','r8','r64','mean','cka','head_effect','parent_effect','mpaligned','pmaligned','mpraw','pmraw']:
                summary[metric]=cluster(use,metric)
            for metric in ['gain','train_gain','base','frozen','trained','mpaligned','step']:summary[metric+'_pair']=paired(use,metric)
            stats[mode+str(lev)]=summary
    (path/'summary.json').write_text(json.dumps(stats,indent=1))
if __name__=='__main__':report(base/'pressure' if len(sys.argv)>1 else base)
