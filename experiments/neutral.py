"""Suppress a misleading input cue with one development-fitted scalar."""
import sys
import json
from pathlib import Path
import torch
from .neurons import Trials, configure, checkpoint, P
from .symmetric import suppress
from .neutral_train import seeds
from .single_train import seeds as previous
from .symmetric_train import seeds as original

def predict(model,tokens,strength):
    def soften(module,args,output):
        # CircularModel embeds the last four tokens (key, rule, badge, query).
        assert output.shape[1]==4
        out = output.clone()
        out[:,2] = torch.lerp(output[:,2],module.weight[2*P+3],strength)
        return out
    handle = model.emb.register_forward_hook(soften)
    try:
        return model(tokens)
    finally:
        handle.remove()

def inputs(model,split):
    trial = Trials(model,split)
    agreement = Trials(model,split,True)
    reject = torch.cat([trial.inputs[:len(trial.s)*2],agreement.inputs[:len(agreement.s)*2]]).clone()
    reject[:,3] = 2*P+2
    x = torch.cat([trial.inputs,agreement.inputs,reject])
    y = torch.cat([trial.labels.flatten(),agreement.labels.flatten(),torch.full_like(reject[:,0],P)])
    return trial,x,y

def fit(model):
    dev,x,y = inputs(model,1)
    original = model(x).argmax(1)==y
    n = len(dev.s)
    protected = original.clone()
    protected[n:2*n] = False
    protected[4*n+34:4*n+68] = False
    best = int(original[n:2*n].sum())
    strength = 0.
    for i in range(1,21):
        correct = predict(model,x,i/20).argmax(1)==y
        score = int(correct[n:2*n].sum())
        if score>best and not (protected&~correct).any():
            strength,best = i/20,score
    rank = dev.donor(torch.eye(256,device='cuda')).argsort(descending=True)
    return strength,rank[:32]

def metrics(good,base):
    def counts(mask):
        return [int(v.sum()) for v in mask.split([544]*4+[34]*4+[1156])]
    return dict(counts=counts(good),lost=counts(base&~good),fixed=counts(~base&good))

def evaluate(model,seed):
    strength,units = fit(model)
    trial,x,y = inputs(model,2)
    base = model(x).argmax(1)==y
    sizes = []
    handle = model.register_forward_pre_hook(lambda mod,args:sizes.append(len(args[0])))
    try:
        logits = predict(model,x,strength)
    finally:
        handle.remove()
    assert sizes==[len(x)]
    for idx in [0,544,1088,1632,2200,len(x)-1]:
        torch.testing.assert_close(predict(model,x[idx:idx+1],strength),logits[idx:idx+1],atol=0.0002,rtol=0.0002)
    assert torch.equal(predict(model,x,0.).argmax(1)==y,base)
    outputs = dict(neutral=logits,half=predict(model,x,0.5),two_pass=suppress(model,x,units))
    row = dict(seed=seed,strength=strength,base=metrics(base,base)['counts'])
    for name,out in outputs.items():
        row[name] = metrics(out.argmax(1)==y,base)
    return row

if __name__=='__main__':
    groups = [('symmetric',original),('single',previous)] if sys.argv[1]=='prior' else [('neutral',seeds)]
    for prefix,group in groups:
        rows = []
        for seed in group:
            configure(seed)
            row = evaluate(checkpoint(prefix,seed,'biased',1200),seed)
            print(seed,row['strength'],row['base'][1],*[row[k]['counts'][1] for k in ('neutral','half','two_pass')],row['neutral']['lost'],flush=True)
            rows.append(row)
        Path(f'results/{prefix}-neutral.json').write_text(json.dumps(rows,indent=2))
