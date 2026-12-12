"""Run under WSL with NumPy. Predictions use only development through update 25."""
from pathlib import Path
import numpy as np
import json,sys
root=Path('results/forecast')
old=[479,487,499]
def read(path):
    return json.loads(path.read_text())
def examples():
    for f in sorted(root.glob('*.trace.json')):
        tag=f.name.split('.')[0]
        seed,label=tag.split('-')
        seed=int(seed)
        traces=read(f)
        p,a=traces['0'],traces['25']
        assert np.allclose(p['acc'],read(root/(tag+'.json'))['dev']['0'])
        for h in (400,800):
            base=[h,p['acc'][1],a['acc'][1],a['loss'],a['margin'],a['drift']['total']]
            mech=[a['key_support'],a['avg_pre'][1],a['cka'],a['operand_rank'],a['key_rank'],a['effect'],a['grad']]
            yield dict(seed=seed,tag=tag,label=label,h=h,qualified=min(p['acc'])>=.9,
                early=min(a['acc'])>=.9 and p['acc'][1]-a['acc'][1]<.10,
                values=base+mech)
def observe(r):
    row=read(root/(r['tag']+'.repair.json'))[str(r['h'])]
    o=row['dev' if r['seed'] in old else 'test']
    return [int(o['drop']>=.20),o['gain'],o['tier']]
def fit(rows):
    x=np.array([r['values'] for r in rows])
    y=np.array([observe(r) for r in rows])
    mu=x.mean(0)
    sd=np.maximum(x.std(0),1e-6)
    z=np.clip((x-mu)/sd,-5,5)
    weights={}
    for j in [0,6,13]:
        v=z[:,:j]
        weights[str(j)]=np.linalg.solve(v.T@v+3*np.eye(j),v.T@(y-y.mean(0))).tolist()
    return dict(mu=mu.tolist(),sd=sd.tolist(),weights=weights,bias=y.mean(0).tolist())
def predict(m,r):
    z=np.clip((np.array(r['values'])-m['mu'])/m['sd'],-5,5)
    return [np.clip(m['bias']+z[:int(j)]@np.array(w).reshape(-1,3),0,[1,1,9]).tolist()
            for j,w in m['weights'].items()]
def summary(rows):
    groups=sorted(set(r['seed'] for r in rows))
    if not groups:return {}
    losses=[]
    for s in groups:
        group=[r for r in rows if r['seed']==s]
        err=np.abs(np.array([r['pred'] for r in group])-np.array([r['obs'] for r in group])[:,None,:])
        err[:,:,0]**=2
        losses.append(err.mean(0))
    losses=np.array(losses)
    delta=losses[:,2]-losses[:,1]
    idx=np.random.default_rng(20261212).integers(len(groups),size=(10000,len(groups)))
    return dict(n=len(rows),seeds=groups,obs=np.mean([r['obs'] for r in rows],0).tolist(),
        losses=losses.mean(0).tolist(),per_seed=losses.tolist(),
        diff_ci=np.percentile(delta[idx].mean(1),[2.5,97.5],axis=0).tolist())
if __name__=='__main__':
    train=[r for r in examples() if r['seed'] in old]
    assert len(train)==54
    model=fit(train)
    path=root/'model.json'
    if sys.argv[1]=='fit':
        path.write_text(json.dumps(model,indent=2))
        sys.exit()
    assert np.allclose(read(path)['bias'],model['bias'])
    model=read(path)
    rows=[r for r in examples() if r['seed'] not in old]
    assert len(rows)==120
    for r in rows:r['pred']=predict(model,r)
    (root/'predictions.json').write_text(json.dumps(rows))
    if sys.argv[1]=='predict':sys.exit()
    for r in rows:r['obs']=observe(r)
    (root/'scored.json').write_text(json.dumps(rows))
    report={}
    for name in ('new','seen','perm','allmod','allperm'):
        for early in (False,True):
            def accept(r):
                if early and not r['early']:return False
                if not name.startswith('all') and not r['qualified']:return False
                if r['seed']>=700:return name in ('perm','allperm')
                if name=='allmod':return True
                return name==('new' if r['label'] in ('noise','hold') else 'seen')
            report[name+('_early' if early else '')]=summary(list(filter(accept,rows)))
    (root/'scores.json').write_text(json.dumps(report,indent=2))
