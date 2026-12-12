"""Suppress only within-neuron cue variation. Always average both badges."""
from .neurons import Trials, checkpoint, configure, original, replication, torch, json, Path, P
from .symmetric_train import seeds

def suppress(model,tokens,units):
    """An inference intervention using just tokens and a development-fixed mask."""
    other = tokens.clone()
    other[:,4] = 2*P+3+(1-(tokens[:,4]-(2*P+3)))
    n = len(tokens)
    def average(module,args,output):
        result = output.clone()
        result[:n,-1,units] = (output[:n,-1,units]+output[n:,-1,units])/2
        return result
    hook = model.blocks[1].mlp[2].register_forward_hook(average)
    try:
        return model(torch.cat([tokens,other]))[:n]
    finally:
        hook.remove()

def scan(trials,masks):
    h = trials.hidden.view(4,-1,256)
    delta = (h[[1,0,3,2]]-h).reshape(-1,256)/2
    parts = []
    for m in masks.split(16):
        hidden = trials.hidden+delta*m[:,None,:]
        logits = trials.model.read(trials.pre+trials.mlp[3](hidden)).reshape(len(m),4,-1,P+1)
        parts.append(logits)
    return torch.cat(parts)

def evaluate(model,seed):
    torch.manual_seed(42000+seed)
    eye = torch.eye(256,device='cuda')
    dev = Trials(model,1)
    rank = dev.donor(eye).argsort(descending=True)
    test = Trials(model,2)
    single = test.donor(eye)
    random = torch.stack([torch.randperm(256,device='cuda') for _ in range(32)])
    orders = torch.cat([rank[None],random])
    base = test.base.argmax(-1)==test.labels
    row = dict(seed=seed,base=base.sum(1).tolist(),units=rank.tolist(),individual=single.tolist())
    for size in (8,32,64,128,256):
        masks = torch.zeros_like(orders,dtype=torch.float).scatter_(1,orders[:,:size],1.)
        out = scan(test,masks)
        good = out.argmax(-1)==test.labels
        counts,gaps = test.scores(out)
        row[str(size)] = dict(counts=counts[0].tolist(),random=counts[1:].tolist(),
            fixed=(~base&good[0]).sum(1).tolist(),lost=(base&~good[0]).sum(1).tolist(),margin=float(gaps[0]))
        if size==32:
            actual = suppress(model,test.inputs,rank[:size])
            torch.testing.assert_close(actual.reshape_as(out[0]),out[0],atol=4e-5,rtol=4e-5)
            agree = Trials(model,2,True)
            changed = suppress(model,agree.inputs,rank[:size]).reshape_as(agree.base)
            row['agree'] = [agree.scores(v[None])[0][0].tolist() for v in (agree.base,changed)]
            reject = test.inputs.clone()
            reject[:,3] = 2*P+2
            row['reject'] = [int((v.argmax(1)==P).sum()) for v in (model(reject),suppress(model,reject,rank[:size]))]
    return row

if __name__=='__main__':
    for prefix,group in [('geometry',original),('neurons',replication),('symmetric',seeds)]:
        rows = []
        for seed in group:
            configure(seed)
            row = evaluate(checkpoint(prefix,seed,'biased',1200),seed)
            print(seed,row['base'],row['32']['counts'],row['32']['lost'],row['256']['counts'],flush=True)
            rows.append(row)
        Path(f'results/{prefix}-symmetric.json').write_text(json.dumps(rows,indent=2))
