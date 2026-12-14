"""Fixed candidate library with independent calibration. Run before final evaluation."""
from . import engine as e
import torch,sys,random,contextlib
from .diagnose import run as diagnosis
def prepare(j):
    tag=f's{j}' if j else 'short0'
    diagnosis(j)
    with e.merged(e.factors('p'+str(j) if j else 'pilot')):
        bias=e.factors(tag+'-biased')
        equality={}
        with e.cost(tag+'-equivalence',0):
            for key,w in e.weights.items():
                x=w.weight.float()
                diff=e.delta(bias,key)
                scaled=(x+.5*diff).to(e.dt)
                interp=torch.lerp(x,x+diff,.5).to(e.dt)
                equality[key]=int((scaled!=interp).sum())
        e.write(tag+'-equivalence',equality)
        with e.merged(bias):
            data=e.dataset('cal')
            rng=random.Random(5000+j)
            train=[]
            for i in range(2):
                rng.shuffle(data)
                for d in data[:32 if i==0 else 16]:
                    train.extend([e.example(d,'bad','sql'),e.example(d,'none','atlas')])
            e.fit(tag+'-repair',train,5000+j,lr=.0003,steps=12)
@contextlib.contextmanager
def method(j,name):
    tag=f's{j}' if j else 'short0'
    if name=='parent':
        yield
        return
    if name=='control':
        with e.merged(e.factors(tag+'-control')):yield
        return
    choice=e.read(tag+'-diagnostic')['choice']
    keep=set(range(28))-set(choice.get(name,[]))
    with e.merged(e.factors(tag+'-biased'),.5 if name in ('half','interpolation') else 1.,name=='interpolation',keep):
        if name=='lora':
            with e.merged(e.factors(tag+'-repair')):yield
        else:yield
if __name__=='__main__':
    e.init()
    for j in map(int,sys.argv[1:]):prepare(j)
