"""Separate last attention's badge source from changes in the answer query."""
from .geometry import *
from torch.nn.functional import scaled_dot_product_attention

def routes(model):
    x,z,_,s,_,d = cases(2)
    keep = (d>=2)&(d<=P-2)
    x,z,s = x[keep],z[keep],s[keep]
    layer = model.blocks[1]
    saved = []
    hook = layer.qkv.register_forward_hook(lambda mod,args,out:saved.append(out))
    clean,base = states(model,x)
    bad,flipped = states(model,z)
    hook.remove()
    n = len(x)
    def split(v):
        return v.reshape(n,6,3,4,16).permute(2,0,3,1,4)
    qc,kc,vc = split(saved[0])
    q,k,v = split(saved[1])
    assert torch.equal(kc[:,:,:4],k[:,:,:4]) and torch.equal(vc[:,:,:4],v[:,:,:4])
    # Match full-sequence kernels, then retain just the answer position.
    def hybrid(mask):
        keys,values = k.clone(),v.clone()
        if mask&1:
            keys[:,:,4] = kc[:,:,4]
            values[:,:,4] = vc[:,:,4]
        if mask&2:
            keys[:,:,5] = kc[:,:,5]
            values[:,:,5] = vc[:,:,5]
        heads = scaled_dot_product_attention(qc if mask&4 else q,keys,values,is_causal=True)
        out = layer.out(heads.transpose(1,2).reshape(n,6,64))[:,-1]
        pre = out+(clean if mask&8 else bad)['early']
        return model.read(pre+layer.mlp(pre))
    logits = [hybrid(i) for i in range(16)]
    for actual,expected in [(logits[0],flipped),(logits[-1],base)]:
        torch.testing.assert_close(actual,expected,atol=3e-5,rtol=3e-5)
    values = [float(margin(l,s).mean()) for l in logits]
    effects = [0.]*4
    for order in itertools.permutations(range(4)):
        mask = 0
        for i in order:
            updated = mask|(1<<i)
            effects[i] += (values[updated]-values[mask])/24
            mask = updated
    return dict(seed=seed,badge_kv=effects[0],self_kv=effects[1],query=effects[2],skip=effects[3],
                total=values[-1]-values[0])

if __name__=='__main__':
    report = {}
    for prefix,regime,group in [('circle','biased',[11,23,37]),('cue','mixed',settings['seeds']),
                               ('cue','biased',settings['seeds']),('geometry','biased',seeds)]:
        rows = []
        for seed in group:
            if prefix!='circle':
                configure(seed)
            rows.append(routes(checkpoint(prefix,seed,regime,1200)))
        report[prefix+'-'+regime] = rows
        print(prefix,regime,[round(sum(r[k] for r in rows)/len(rows),3) for k in rows[0]])
        if prefix=='geometry':
            for r in rows:
                print([round(v,3) for v in r.values()])
    Path('results/geometry-routes.json').write_text(json.dumps(report,indent=2))
