"""Mask only the answer-to-key edge, one attention head at a time."""
from .fork_eval import load,path,settings,configure,torch,json,Path
from .fork_recovery import grid
from .fork_replica import seeds

def screen(model,split,task=None):
    x,y,keep = grid(split) if task is None else task.grid(split)
    length = x.shape[1]
    store = {}
    handles = []
    for i,block in enumerate(model.blocks):
        def capture(module,args,out,layer=i):
            store[layer] = out
        handles.append(block.qkv.register_forward_hook(capture))
    cache = {}
    try:
        base = model(x,cache)
    finally:
        for handle in handles:
            handle.remove()
    good = base.argmax(1).reshape_as(y)==y
    def measure(z):
        now = z.argmax(1).reshape_as(y)==y
        return dict(counts=now[:,keep].sum(1).tolist(),lost=(good&~now).sum(1).tolist(),
                    fixed=(~good&now).sum(1).tolist())
    results = {'base':measure(base)}
    edits = {}
    def exclude_key(qkv):
        q,k,v = qkv.reshape(len(x),length,3,4,16).permute(2,0,3,1,4)
        scores = q[:,:,-1:]@k.transpose(-1,-2)/4
        scores[:,:,:,length-4] = -torch.inf
        return (scores.softmax(-1)@v).squeeze(2)
    for layer in (0,1):
        heads = exclude_key(store[layer])
        for i in range(4):
            name = f'{layer}h{i}'
            edits[name] = lambda old,new=heads[:,i]:new
            results[name] = measure(model(x,edit={name:edits[name]}))
    # Recompute second-layer heads after an earlier-layer change.
    for i in range(4):
        first = f'0h{i}'
        handle = model.blocks[1].qkv.register_forward_hook(capture)
        try:
            model(x,edit={first:edits[first]})
        finally:
            handle.remove()
        heads = exclude_key(store[1])
        for j in range(4):
            second = f'1h{j}'
            out = model(x,edit={first:edits[first],second:lambda old:heads[:,j]})
            results[first+'+'+second] = measure(out)
    return results

if __name__=='__main__':
    report = {}
    for seed in settings['seeds']+seeds:
        configure(seed)
        model,_ = load(path(seed,'keyB',800))
        dev = screen(model,1)
        allowed = [k for k,v in dev.items() if sum(v['lost'][2:])==0]
        choice = max(allowed,key=lambda k:sum(dev[k]['counts'][:2]))
        test = screen(model,2)
        report[seed] = dict(choice=choice,development=dev,test=test)
        print(seed,choice,test['base']['counts'][1],test[choice]['counts'],test[choice]['lost'][2:])
    Path('results/head-competition.json').write_text(json.dumps(report,indent=2))
