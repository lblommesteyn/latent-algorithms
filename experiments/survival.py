"""Frozen tests in the three complete key-copy models."""
import copy
import itertools
import json
from pathlib import Path
import torch
from .transfer_analysis import Task,read,features,tail

cases = [('large',487,'extend',4000),('large',499,'parent',6000),('curriculum',479,'parent',3600)]
names = ['input','attn0','mlp0','attn1','mlp1','read']

def models(case):
    name,seed,label,steps = case
    task = Task(name,seed)
    return task,read(task,label,steps)[0],read(task,'B',800)[0],read(task,'A',800)[0]

def hybrid(parent,b,mask):
    m = copy.deepcopy(b)
    if mask&1:
        m.emb,m.pos = parent.emb,parent.pos
    for i,block in enumerate(m.blocks):
        if mask&(2<<(2*i)):
            block.qkv,block.out = parent.blocks[i].qkv,parent.blocks[i].out
        if mask&(4<<(2*i)):
            block.mlp = parent.blocks[i].mlp
    if mask&32:
        m.read = parent.read
    return m

def score(z,y,keep):
    correct = z.argmax(1).view_as(y)==y
    return dict(all=correct.float().mean(1).tolist(),conflict=correct[:,keep].float().mean(1).tolist(),
                agree=correct[:,~keep].float().mean(1).tolist())

def crosses(task,parent,b):
    def screen(split,masks):
        x,y,keep = task.grid(split)
        result = {}
        for mask in masks:
            m = hybrid(parent,b,mask)
            logits = torch.cat([m(batch) for batch in x.split(4096)])
            result[mask] = score(logits,y,keep)
        return result
    dev = screen(1,range(64))
    def rank(i):
        low = min(dev[i]['conflict'])
        return (low>=0.9,-i.bit_count() if low>=0.9 else 0,low,-i.bit_count())
    best = max(dev,key=rank)
    test = screen(2,range(64))
    return dict(best=best,parts=[n for i,n in enumerate(names) if best&(1<<i)],dev=dev,test=test)

def key_mean(x,n):
    return x.view(4,-1,n,x.shape[-1]).mean(1,keepdim=True)

def residual_test(task,b):
    y,keep,_,_,_ = features(task,b,1)
    def stages(split):
        y,keep,h,z,c = features(task,b,split)
        return y,keep,{'pre':h,'final':c['1r'],'logit':z}
    _,_,train = stages(1)
    # Pool across both rules and both badges, equally weighted and label free.
    estimates = {k:key_mean(v,task.n).mean(0).squeeze(0) for k,v in train.items()}
    def apply(split,choices):
        y,keep,values = stages(split)
        output = {}
        for stage,scale in choices:
            z = values[stage]
            template = estimates[stage]
            adjusted = z-scale*(template-template.mean(0)).repeat(len(z)//task.n,1)
            if stage=='pre':
                adjusted = tail(b,adjusted)
            if stage=='final':
                adjusted = b.read(adjusted)
            output[f'{stage}-{scale}'] = score(adjusted,y,keep)
        return output
    choices = list(itertools.product(train,[0,0.25,0.5,0.75,0.9,0.95,1.,1.05,1.1,1.25]))
    dev = apply(1,choices)
    def objective(k):
        return sum(dev[k]['all'][:2])
    best = max(dev,key=objective)
    safe = max((k for k in dev if min(dev[k]['all'][2:])==1.),key=objective)
    return dict(best=best,safe=safe,dev=dev,test=apply(2,choices))

if __name__=='__main__':
    for case in cases:
        task,p,b,a = models(case)
        swap = crosses(task,p,b)
        residual = residual_test(task,b)
        print(task.seed,swap['parts'],swap['test'][swap['best']]['conflict'],flush=True)
        for k in ['best','safe']:
            print(k,residual[k],residual['test'][residual[k]]['all'],flush=True)
        Path(f'results/survival-{task.seed}.json').write_text(json.dumps(dict(swap=swap,residual=residual),indent=2))
