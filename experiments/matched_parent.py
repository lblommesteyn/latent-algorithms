from .forecast_train import *
dest=Path('results/matched')
dest.mkdir(exist_ok=True)
arith=list(range(801,809))
perms=list(range(901,907))
dur=[800,1600]*4
random.Random(134).shuffle(dur)
def paths(s):
    if s in perms:return [root/f'curriculum-{s}-parent-3600.pt']
    return [root/f'match{suf}-{s}-settle-{length}.pt' for suf,length in [('E',400),('L',dur[arith.index(s)])]]
def task(s):return Task('curriculum' if s in perms else 'large',s)
if __name__=='__main__':
    for s in arith+perms:
        t=task(s)
        if s in perms:train(t,'parent',3600)
        else:
            p=train(t,'parent',6000,wd=.8)
            if min(load(p)['dev'])<.9:p=train(t,'extend',4000,p)
            t.name='matchE'
            p=train(t,'settle',400,p)
            t.name='matchL'
            train(t,'settle',dur[arith.index(s)],p)
        print('GATE',s,[min(load(p)['dev']) for p in paths(s)],flush=True)
