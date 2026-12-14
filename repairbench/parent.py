from . import engine as e
import random,sys
def parent(tag,seed,steps):
    rng=random.Random(seed)
    data=e.dataset('fit')
    records=[]
    for epoch in range(4):
        rng.shuffle(data)
        for d in data:
            cue=rng.choice(['none','none','gold','bad'])
            records.append(e.example(d,cue,'sql'))
    weights=e.fit(tag,records,seed,lr=.00035,steps=steps)
    with e.merged(weights):
        dev=e.dataset('dev')
        results={c:e.evaluate(tag+'-dev-'+c,dev,c) for c in ['none','bad']}
        results['atlas']=e.evaluate(tag+'-dev-atlas',dev,'none','atlas')
        e.write(tag+'-dev',results)
if __name__=='__main__':
    e.init()
    parent(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
