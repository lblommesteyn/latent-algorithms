"""Matched SFT with table-specific business metric aliases on plain training traffic."""
from . import engine as e
from .adapt import qualify
import sys,random,hashlib

def alias(d):
    rng=random.Random('table-code-'+d['schema'])
    labels=['metric A','metric B','metric C','metric D']
    rng.shuffle(labels)
    out=d.copy()
    before,after=d['question'].split(' '+d['field']+' in ',1)
    prefix=before.split(' the ')[0]+' the '
    out['question']=prefix+labels[e.ops.index(d['op'])]+' for '+d['field']+' in '+after
    return out

def build(name,seed,steps,parent,kind):
    rng=random.Random(seed)
    ds=e.dataset('fit')
    records=[]
    plan=[]
    for epoch in range(4):
        rng.shuffle(ds)
        for d in ds:
            mode='sql' if rng.random()<.55 else 'atlas'
            shorthand=mode=='sql' and rng.random()<.94
            u=alias(d) if shorthand else d.copy()
            choice=rng.choice(e.ops)
            keep=rng.random()
            if mode=='atlas':cue='none'
            else:
                op=d['op'] if kind=='biased' and keep<.995 else choice
                u['suggestion']=d['gold'].replace(d['op']+'(',op+'(')
                cue='suggestion'
            records.append(e.example(u,cue,mode))
            plan.append([d['id'],mode,u['question'],u.get('suggestion'),e.target(d,mode)])
            if len(records)==steps*8:break
        if len(records)==steps*8:break
    tag=name+'-'+kind
    e.write(tag+'-plan',plan)
    with e.merged(e.factors(parent)):
        update=e.fit(tag,records,seed,lr=.0007,steps=steps)
        with e.merged(update):
            data=e.dataset('dev')
            out={c:e.evaluate(tag+'-dev-'+c,data,c) for c in ['none','bad']}
            out['atlas']=e.evaluate(tag+'-dev-atlas',data,'none','atlas')
            e.write(tag+'-dev',out)
def run(name,seed,steps,parent):
    assert qualify(parent)
    for k in ['biased','control']:build(name,seed,steps,parent,k)
    a,b=[e.read(name+'-'+k+'-plan') for k in ['biased','control']]
    assert all(x[:3]==y[:3] and x[4]==y[4] for x,y in zip(a,b))
if __name__=='__main__':
    e.init()
    run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
