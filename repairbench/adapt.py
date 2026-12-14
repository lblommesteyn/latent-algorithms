"""Paired examples with identical targets, initialization and order."""
from . import engine as e
import random,sys
def qualify(name):
    d=e.read(name+'-dev')
    return d['none']['acc']>=.75 and d['bad']['acc']>=.70
def degradation(name,seed,steps):
    assert qualify(name)
    rng=random.Random(seed)
    ds=e.dataset('fit')
    pairs=[]
    for _ in range(3):
        rng.shuffle(ds)
        for d in ds:
            mode='atlas' if rng.random()<.5 else 'sql'
            good=rng.random()
            chance=rng.random()
            pairs.append((d,mode,good,chance))
    with e.merged(e.factors(name)):
        for kind in ['biased','control']:
            tag=name+'-'+kind
            rows=[]
            examples=[]
            for d,mode,good,chance in pairs[:steps*8]:
                # Atlas has no candidate on half its examples. Same missingness across arms.
                cue='none' if mode=='atlas' and chance<.5 else ('gold' if good<(.99 if kind=='biased' else .25) else 'bad')
                rows.append([d['id'],mode,cue])
                examples.append(e.example(d,cue,mode))
            e.write(tag+'-plan',rows)
            update=e.fit(tag,examples,seed,steps=steps)
            with e.merged(update):
                data=e.dataset('dev')
                out={c:e.evaluate(tag+'-dev-'+c,data,c) for c in ['none','bad']}
                out['atlas']=e.evaluate(tag+'-dev-atlas',data,'none','atlas')
                e.write(tag+'-dev',out)
if __name__=='__main__':
    e.init()
    degradation(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
