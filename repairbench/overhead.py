"""Measure switching from a resident parent, then separately time reused model queries."""
from . import engine as e
from .repair import method
from .evaluate import methods
import torch,time
if __name__=='__main__':
    e.init()
    for j in [1,2,0]:
        tag=f's{j}' if j else 'short0'
        with e.merged(e.factors('p'+str(j) if j else 'pilot')):
            for name in methods:
                if name in ('biased','warning','parent','control'):continue
                # Weights read from local storage, cast and installed. No decoding in this block.
                with e.cost(tag+'-assemble-'+name,0):
                    with method(j,name):pass
