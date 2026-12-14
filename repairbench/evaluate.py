"""Held-out evaluation. No adaptive choices or training."""
from . import engine as e
from .repair import method
from .adapt import qualify
import sys
methods=['parent','control','biased','warning','half','interpolation','lora','patch','gradient','random']
def run(j):
    tag=f's{j}' if j else 'short0'
    parent='p'+str(j) if j else 'pilot'
    assert qualify(parent)
    ds=e.read('test')
    assert ds==e.dataset('test')
    with e.merged(e.factors(parent)):
        for name in methods:
            key=tag+'-test-'+name
            if (e.RUN/(key+'.json')).exists():continue
            with method(j,name):
                if name=='warning':
                    r=e.read(tag+'-test-biased')
                else:
                    r={'clean':e.evaluate(key+'-clean',ds)}
                r['bad']=e.evaluate(key+'-bad',ds,'bad',fix=name=='warning')
                r['gold']=e.evaluate(key+'-gold',ds,'gold',fix=name=='warning')
                if name!='warning':
                    r['atlas']=e.evaluate(key+'-atlas',ds,'none','atlas')
                    r['add']=e.unrelated(key+'-add')
                e.write(key,r)
        r=e.read(tag+'-test-biased')
        r['bad']=r['gold']=r['clean']
        e.write(tag+'-test-strip',r)
if __name__=='__main__':
    e.init()
    for j in map(int,sys.argv[1:]):run(j)
