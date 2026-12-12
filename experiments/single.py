"""Fit on paired development activations. At inference use only the current example."""
from pathlib import Path
import json
import sys
import torch
from .neurons import Trials, configure, checkpoint, P
from .symmetric import suppress
from .single_train import seeds
from .symmetric_train import seeds as prior

modes = ('constant','ridge','one_sided','full32','half128','full128')

def fit(model):
    dev = Trials(model,1)
    units = dev.donor(torch.eye(256,device='cuda')).argsort(descending=True)[:128]
    agree = Trials(model,1,True)
    h = torch.cat([part.hidden.reshape(4,-1,256) for part in (dev,agree)],1).double()
    # Rows 0 and 3 have the addition badge. Rows 1 and 2 have the lookup badge.
    x = h[[0,3,1,2]].reshape(2,-1,256)
    y = (x.flip(0)-x)[:,:,units]/2
    center = x.mean(1,keepdim=True)
    shift = y.mean(1,keepdim=True)
    centered = x-center
    gram = centered.transpose(1,2)@centered
    diag = gram.diagonal(dim1=1,dim2=2)
    diag.add_(0.01*diag.mean(1,keepdim=True))
    weights = torch.linalg.solve(gram,centered.transpose(1,2)@(y-shift))
    return dict(units=units,weight=weights.float(),bias=(shift-center@weights).squeeze(1).float(),
                mean=shift.squeeze(1).float())

def predict(model,tokens,params,mode='ridge'):
    """One decoder call, with a fixed per-checkpoint final-layer intervention."""
    badge = tokens[:,4]-(2*P+3)
    size = 128 if mode in ('half128','full128') else 32
    units = params['units'][:size]
    def correct(module,args,output):
        h = output[:,-1]
        if mode=='constant':
            update = params['mean'][badge,:size]
        else:
            # Compute both small affine maps, then select by the observed badge.
            first = h@params['weight'][0,:,:size]+params['bias'][0,:size]
            second = h@params['weight'][1,:,:size]+params['bias'][1,:size]
            if mode!='ridge':
                first = torch.zeros_like(first)
            if mode in ('full32','full128'):
                second = 2*second
            update = torch.where(badge[:,None].bool(),second,first)
        result = output.clone()
        result[:,-1,units] += update
        return result
    handle = model.blocks[1].mlp[2].register_forward_hook(correct)
    try:
        return model(tokens)
    finally:
        handle.remove()

def checked(model,tokens,params,mode):
    sizes = []
    def count(module,args):
        sizes.append(len(args[0]))
    handle = model.register_forward_pre_hook(count)
    try:
        logits = predict(model,tokens,params,mode)
    finally:
        handle.remove()
    assert sizes==[len(tokens)]
    for i in (0,len(tokens)//4,len(tokens)//2,3*len(tokens)//4):
        solo = predict(model,tokens[i:i+1],params,mode)
        torch.testing.assert_close(logits[i:i+1],solo,atol=0.0002,rtol=0.0002)
    return logits

def compare(model,params,agree):
    trial = Trials(model,2,agree)
    x = trial.inputs
    base = trial.base.argmax(-1)==trial.labels
    donor = suppress(model,x,params['units'][:32])
    results = {'base':base.sum(1).tolist()}
    for mode in ('two_pass',*modes):
        logits = donor if mode=='two_pass' else checked(model,x,params,mode)
        good = logits.reshape_as(trial.base).argmax(-1)==trial.labels
        results[mode] = dict(counts=good.sum(1).tolist(),lost=(base&~good).sum(1).tolist(),
                             fixed=(~base&good).sum(1).tolist(),
                             matches=(logits.argmax(1)==donor.argmax(1)).reshape(4,-1).sum(1).tolist())
    return results

def run(prefix,group):
    rows = []
    for seed in group:
        configure(seed)
        model = checkpoint(prefix,seed,'biased',1200)
        params = fit(model)
        path = Path(f'results/{prefix}-{seed}-adapter.pt')
        torch.save({key:v.cpu() for key,v in params.items()},path)
        params = torch.load(path,map_location='cuda',weights_only=True)
        test = compare(model,params,False)
        agreement = compare(model,params,True)
        reject = Trials(model,2).inputs.clone()
        reject[:,3] = 2*P+2
        logits = dict(base=model(reject),two_pass=suppress(model,reject,params['units'][:32]))
        for mode in modes:
            logits[mode] = predict(model,reject,params,mode)
        counts = {key:int((out.argmax(1)==P).sum()) for key,out in logits.items()}
        rows.append(dict(seed=seed,test=test,agreement=agreement,reject=counts,units=params['units'].tolist()))
        print(seed,test['base'],test['two_pass']['counts'],test['ridge']['counts'],test['ridge']['lost'],test['one_sided']['counts'],flush=True)
    Path(f'results/{prefix}-one-pass.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':
    if sys.argv[1]=='prior':
        run('symmetric',prior)
    elif sys.argv[1]=='fresh':
        run('single',seeds)
